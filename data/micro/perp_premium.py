import time
import pandas as pd
from xchange import bybit_future, bybit_spot


def get_perp_premium(symbol_perp: str = "BTC/USDT:USDT",
                     symbol_spot: str = "BTC/USDT",
                     interval: str = "1h",
                     days_back: int = 7) -> pd.DataFrame:
    """
    Calculate perpetual futures premium over time.
    Premium = (perp_price - spot_price) / spot_price * 100

    Args:
        symbol_perp (str): Perpetual futures symbol, e.g. "BTC/USDT:USDT"
        symbol_spot (str): Spot symbol, e.g. "BTC/USDT"
        interval (str): Candle timeframe, e.g. "1h"
        days_back (int): Number of days of history to fetch

    Returns:
        pd.DataFrame: Columns → perp_close, spot_close, perp_premium_pct
    """
    since_ms = int((time.time() - days_back * 24 * 60 * 60) * 1000)

    try:
        # Fetch OHLCV for both perp and spot
        perp_ohlcv = bybit_future.fetch_ohlcv(symbol_perp, interval, since=since_ms)
        spot_ohlcv = bybit_spot.fetch_ohlcv(symbol_spot, interval, since=since_ms)

        # Build DataFrames using close price only
        df_perp = pd.DataFrame(perp_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df_perp = df_perp[["timestamp", "close"]].rename(columns={"close": "perp_close"})
        df_perp["timestamp"] = pd.to_datetime(df_perp["timestamp"], unit="ms")
        df_perp.set_index("timestamp", inplace=True)

        df_spot = pd.DataFrame(spot_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df_spot = df_spot[["timestamp", "close"]].rename(columns={"close": "spot_close"})
        df_spot["timestamp"] = pd.to_datetime(df_spot["timestamp"], unit="ms")
        df_spot.set_index("timestamp", inplace=True)

        # Align on timestamp and calculate premium
        df = df_perp.join(df_spot, how="inner")
        df["perp_premium_pct"] = (df["perp_close"] - df["spot_close"]) / df["spot_close"] * 100

        return df

    except Exception as e:
        print(f"❌ Error fetching perp premium for {symbol_perp}: {e}")
        return pd.DataFrame()


if __name__ == "__main__":
    df = get_perp_premium()
    print(df.tail(10))