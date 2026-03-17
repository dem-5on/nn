import time
import requests
import pandas as pd
from datetime import datetime, timezone
from typing import Union


BYBIT_FUNDING_URL = "https://api.bybit.com/v5/market/funding/history"
MAX_RECORDS_PER_REQUEST = 200


def get_funding_rate(
    symbol: str = "BTCUSDT",
    days_back: int = 7,
) -> pd.DataFrame:
    """
    Fetch historical funding rates from Bybit and return a pipeline-ready DataFrame.

    Handles pagination automatically — Bybit caps each response at 200 records,
    so for long date ranges this will make multiple requests.

    Args:
        symbol (str):    Bybit linear symbol, e.g. "BTCUSDT"
        days_back (int): Number of days of history to fetch

    Returns:
        pd.DataFrame: DatetimeIndex (UTC), columns:
                        - funding_rate       (raw float, e.g. 0.0001)
                        - funding_rate_ma8   (rolling mean over 8 periods ~3 days)
                        - funding_rate_ma24  (rolling mean over 24 periods ~8 days)
                      Returns empty DataFrame on error.
    """
    now_ms   = int(time.time() * 1000)
    start_ms = int((time.time() - days_back * 86400) * 1000)

    records = _fetch_all_pages(symbol, start_ms, now_ms)

    if not records:
        print(f"⚠️  No funding rate data returned for {symbol}")
        return pd.DataFrame()

    df = pd.DataFrame(records, columns=["timestamp", "funding_rate"])
    df["timestamp"]    = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["funding_rate"] = df["funding_rate"].astype(float)
    df.set_index("timestamp", inplace=True)
    df.sort_index(inplace=True)
    df.drop_duplicates(inplace=True)

    # Rolling means — let the model learn thresholds, not us
    df["funding_rate_ma8"]  = df["funding_rate"].rolling(8).mean()
    df["funding_rate_ma24"] = df["funding_rate"].rolling(24).mean()

    return df


def _fetch_all_pages(symbol: str, start_ms: int, end_ms: int) -> list:
    """
    Paginate through Bybit funding history.
    Bybit returns records newest-first, so we walk backwards using
    the oldest timestamp in each page as the next endTime.
    """
    all_records = []
    current_end = end_ms

    session = requests.Session()  # reuse TCP connection across pages

    while True:
        params = {
            "category":  "linear",
            "symbol":    symbol,
            "startTime": start_ms,
            "endTime":   current_end,
            "limit":     MAX_RECORDS_PER_REQUEST,
        }

        try:
            resp = session.get(BYBIT_FUNDING_URL, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as e:
            print(f"❌ Request failed: {e}")
            break

        if data.get("retCode") != 0:
            print(f"❌ Bybit API error: {data.get('retMsg')}")
            break

        page = data.get("result", {}).get("list", [])

        if not page:
            break

        for item in page:
            all_records.append((
                int(item["fundingRateTimestamp"]),
                float(item["fundingRate"]),
            ))

        # If we got fewer than the limit, we've reached the start of history
        if len(page) < MAX_RECORDS_PER_REQUEST:
            break

        # Walk backwards — set next endTime to just before the oldest record in this page
        oldest_ts = min(int(item["fundingRateTimestamp"]) for item in page)
        if oldest_ts <= start_ms:
            break

        current_end = oldest_ts - 1

    return all_records


# if __name__ == "__main__":
#     df = get_funding_rate("BTCUSDT", days_back=30)
#     if not df.empty:
#         print(df.tail(10))
#         print(f"\nRecords fetched : {len(df)}")
#         print(f"Date range      : {df.index[0]} → {df.index[-1]}")
#         print(f"Mean rate       : {df['funding_rate'].mean():.6f}")