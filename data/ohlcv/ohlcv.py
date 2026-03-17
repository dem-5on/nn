import time
import numpy as np
import pandas as pd
import pandas_ta as ta
from xchange import bybit_future


def get_ohlcv(symbol: str, interval: str, days_back: int) -> pd.DataFrame:
    """
    Fetch historical OHLCV data from Bybit for a given symbol and interval.
    Paginates automatically — Bybit caps each response at 1000 candles.

    Args:
        symbol (str):    Trading pair, e.g. "BTC/USDT:USDT"
        interval (str):  Candle timeframe, e.g. "1h"
        days_back (int): Number of days of history to fetch

    Returns:
        pd.DataFrame: DatetimeIndex (UTC), columns: open, high, low, close, volume
    """
    since_ms    = int((time.time() - days_back * 24 * 60 * 60) * 1000)
    all_candles = []

    try:
        while True:
            candles = bybit_future.fetch_ohlcv(
                symbol, interval, since=since_ms, limit=1000
            )

            if not candles:
                break

            all_candles.extend(candles)
            last_ts = candles[-1][0]

            # Stop if we got a partial page (end of data) or didn't advance
            if len(candles) < 1000 or last_ts <= since_ms:
                break

            since_ms = last_ts + 1
            time.sleep(bybit_future.rateLimit / 1000)

        if not all_candles:
            print(f"⚠️  No OHLCV data returned for {symbol}")
            return pd.DataFrame()

        df = pd.DataFrame(
            all_candles,
            columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df.set_index("timestamp", inplace=True)
        df.sort_index(inplace=True)
        df.drop_duplicates(inplace=True)

        return df

    except Exception as e:
        print(f"❌ Error fetching OHLCV for {symbol}: {e}")
        return pd.DataFrame()


def derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates all Section 1 (derived) and Section 2 (technical indicators)
    features from the guide.

    Args:
        df (pd.DataFrame): OHLCV DataFrame with DatetimeIndex.

    Returns:
        pd.DataFrame: Original df with all features appended.
    """
    if df.empty:
        return df

    df = df.copy()

    # ── Section 1: Derived Market Features ───────────────────────────────────

    # VWAP — resets daily, requires DatetimeIndex
    df.ta.vwap(anchor="D", append=True)
    df.rename(columns={"VWAP_D": "vwap"}, inplace=True)

    # Log returns
    df["log_return"]     = np.log(df["close"] / df["close"].shift(1))
    df["log_return_4h"]  = np.log(df["close"] / df["close"].shift(4))
    df["log_return_24h"] = np.log(df["close"] / df["close"].shift(24))

    # Rolling volatility
    df["rolling_vol_24"] = df["log_return"].rolling(24).std()
    df["rolling_vol_72"] = df["log_return"].rolling(72).std()

    # Rolling mean
    df["rolling_mean_24"] = df["close"].rolling(24).mean()

    # Price momentum
    df["price_momentum"] = df["close"] / df["close"].shift(12) - 1

    # ── Section 2: Technical Indicators ──────────────────────────────────────

    # Trend
    df.ta.ema(length=9,   append=True)                               # EMA_9
    df.ta.ema(length=21,  append=True)                               # EMA_21
    df.ta.ema(length=50,  append=True)                               # EMA_50
    df.ta.ema(length=200, append=True)                               # EMA_200
    df.ta.sma(length=20,  append=True)                               # SMA_20
    df.ta.sma(length=50,  append=True)                               # SMA_50
    df.ta.sma(length=200, append=True)                               # SMA_200
    df.ta.macd(append=True)                                          # MACD_12_26_9, MACDh, MACDs
    df.ta.bbands(append=True)                                        # BBL, BBM, BBU, BBB, BBP

    # Momentum
    df.ta.rsi(append=True)                                           # RSI_14
    df.ta.stoch(append=True)                                         # STOCHk_14_3_3, STOCHd_14_3_3
    df.ta.roc(append=True)                                           # ROC_10
    df.ta.willr(append=True)                                         # WILLR_14

    # Volume
    df.ta.obv(append=True)                                           # OBV
    df.ta.cmf(append=True)                                           # CMF_20
    df.ta.ema(length=20, close="volume", prefix="VOL", append=True)  # VOL_EMA_20

    # Volatility
    df.ta.atr(append=True)                                           # ATRr_14

    # ── Regime Features (Section 16) ─────────────────────────────────────────────

    # SMA200 regime — 1 = price above 200-period SMA (bull structure)
    #                 0 = price below (bear structure)
    # Uses raw close before it gets dropped by correlation filter
    df['sma200_regime'] = (df['close'] > df['close'].rolling(200).mean()).astype(float)

    # Volatility regime — 1 = current volatility above 30-day median (high vol)
    #                     0 = below median (low vol / accumulation)
    df['vol_regime'] = (
        df['rolling_vol_24'] > df['rolling_vol_24'].rolling(720).median()
    ).astype(float)

    return df


# if __name__ == "__main__":
#     df = get_ohlcv("BTC/USDT:USDT", "1h", 60)
#     print(f"Fetched {len(df)} candles | {df.index[0]} → {df.index[-1]}")
#     df = derived_features(df)
#     print(f"After features: {df.shape}")
#     print(df.tail(3))