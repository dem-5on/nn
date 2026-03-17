import pandas as pd
from ohlcv.ohlcv import get_ohlcv


def compute_volume_ratio_20h(symbol: str, timeframe: str, days_back: int, lookback: int) -> pd.DataFrame:
    """
    Fetch historical OHLCV data and compute 20-hour volume ratio.

    Formula:
        vol_ratio = Volume[t] / mean(Volume[t-lookback : t-1])

    Args:
        symbol (str): Trading symbol, e.g. "BTCUSDT".
        interval (str): Candle timeframe (default "1h").
        days_back (int): How many days of data to fetch.
        lookback (int): Rolling window for average volume (default 20).
        show_tail (int): Number of latest rows to display (None to disable).

    Returns:
        pd.DataFrame: Columns ['timestamp', 'volume', 'vol_ratio'] or df.
    """
    # Step 1: Fetch OHLCV data
    df = get_ohlcv(symbol=symbol, interval=timeframe, days_back=days_back)
    if df.empty:
        print("❌ No volume data found or API error.")
        return pd.DataFrame()

    # Step 2: Prepare DataFrame
    df = df.reset_index()
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.iloc[:-1].copy()

    # Step 3: Compute rolling mean and volume ratio
    df["volume_ma"] = df["volume"].rolling(window=lookback).mean()
    df["vol_ratio"] = df["volume"] / df["volume_ma"]

    # Optional classification — whether current bar shows a significant volume spike
    df["volume_state"] = df["vol_ratio"].apply(
        lambda x: "High Volume Spike" if x >= 1.5 else ("Normal" if 0.8 <= x < 1.5 else "Low Volume")
    )

    
    # print("Passed symbol:", symbol)

    # print(df.tail(30))

    return df

# compute_volume_ratio_20h("BTC/USDT:USDT", "1h", 3, 20)