import pandas as pd
import yfinance as yf

TICKERS = {
    "sp500_return": "^GSPC",
    "qqq_return":   "QQQ",
    "dxy_change":   "DX=F",
    "gold_return":  "GC=F",
    "us10y_yield":  "^TNX",
    "vix":          "^VIX",
}


def get_macro_indicators(days_back: int = 30) -> pd.DataFrame:
    """
    Fetch cross-asset macro indicators via yfinance.

    All signals are converted to daily returns (pct_change) except:
    - us10y_yield : raw yield level (already a rate, not a price)
    - vix         : raw index level (used as a regime signal, not a return)

    Args:
        days_back (int): Number of calendar days of history to fetch.
                         Use at least 30 to avoid NaN on the first row from pct_change.

    Returns:
        pd.DataFrame: DatetimeIndex (UTC), one column per indicator.
                      Daily resolution — forward-fill into hourly in align_features().
    """
    period = f"{days_back}d"

    frames = {}
    for col, ticker in TICKERS.items():
        try:
            raw = yf.download(ticker, period=period, interval="1d",
                              progress=False, auto_adjust=True)["Close"]

            # yfinance 1.2+ returns MultiIndex columns — flatten to plain Series
            if isinstance(raw, pd.DataFrame):
                raw = raw.iloc[:, 0]

            if raw.empty:
                print(f"⚠️  No data returned for {ticker} ({col})")
                continue

            # Raw level features where rate/regime matters more than change
            if col in ("us10y_yield", "vix"):
                frames[col] = raw
            else:
                frames[col] = raw.pct_change()

        except Exception as e:
            print(f"❌ Error fetching {ticker} ({col}): {e}")

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, axis=1)

    # Flatten any remaining MultiIndex columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = pd.to_datetime(df.index, utc=True)
    df.sort_index(inplace=True)
    df.dropna(how="all", inplace=True)

    # Drop the first row — always NaN from pct_change
    df = df.iloc[1:]

    return df


# if __name__ == "__main__":
#     df = get_macro_indicators(days_back=30)
#     print(df.tail(10))
#     print(f"\nShape  : {df.shape}")
#     print(f"Columns: {df.columns.tolist()}")