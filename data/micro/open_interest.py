import time
import requests
import pandas as pd


BYBIT_OI_URL    = "https://api.bybit.com/v5/market/open-interest"
MAX_PER_REQUEST = 200   # Bybit hard cap per response


def get_open_interest(symbol: str = "BTCUSDT",
                      interval: str = "1h",
                      days_back: int = 60) -> pd.DataFrame:
    """
    Fetch historical Open Interest from Bybit with pagination.
    Always fetches at 1h resolution regardless of days_back.

    Bybit OI endpoint caps at 200 records per request, so this
    paginates backwards using endTime to cover the full range.

    Args:
        symbol (str):    Bybit linear symbol, e.g. "BTCUSDT"
        interval (str):  OI interval — "5min","15min","30min","1h","4h","1d"
                         Use "1h" to match the OHLCV timeframe.
        days_back (int): Number of days of history to fetch

    Returns:
        pd.DataFrame: DatetimeIndex (UTC), columns:
                        - open_interest      (raw float, contracts)
                        - oi_change_4h       (absolute change over 4 periods)
                        - oi_change_4h_pct   (percentage change over 4 periods)
                      Returns empty DataFrame on error.
    """
    now_ms   = int(time.time() * 1000)
    start_ms = int((time.time() - days_back * 86400) * 1000)

    records = _fetch_all_pages(symbol, interval, start_ms, now_ms)

    if not records:
        print(f"⚠️  No open interest data returned for {symbol}")
        return pd.DataFrame()

    df = pd.DataFrame(records, columns=["timestamp", "open_interest"])
    df["timestamp"]      = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["open_interest"]  = df["open_interest"].astype(float)
    df.set_index("timestamp", inplace=True)
    df.sort_index(inplace=True)
    df.drop_duplicates(inplace=True)

    # 4-period change (4h at 1h resolution) — let model learn thresholds
    df["oi_change_4h"]     = df["open_interest"].diff(4)
    df["oi_change_4h_pct"] = df["open_interest"].pct_change(4) * 100

    return df


def _fetch_all_pages(symbol: str, interval: str,
                     start_ms: int, end_ms: int) -> list:
    """
    Paginate through Bybit OI history walking backwards.
    Bybit returns records newest-first; we advance end_ms backwards
    using the oldest timestamp in each page.
    """
    all_records = []
    current_end = end_ms
    session     = requests.Session()

    while True:
        params = {
            "category":    "linear",
            "symbol":      symbol,
            "intervalTime": interval,
            "startTime":   start_ms,
            "endTime":     current_end,
            "limit":       MAX_PER_REQUEST,
        }

        try:
            resp = session.get(BYBIT_OI_URL, params=params, timeout=10)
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
                int(item["timestamp"]),
                float(item["openInterest"]),
            ))

        if len(page) < MAX_PER_REQUEST:
            break

        oldest_ts = min(int(item["timestamp"]) for item in page)
        if oldest_ts <= start_ms:
            break

        current_end = oldest_ts - 1

    return all_records


def compute_oi_change_4h(symbol: str = "BTCUSDT",
                         days_back: int = 60) -> pd.DataFrame:
    """
    Convenience wrapper — keeps the same interface the aligner expects.
    """
    return get_open_interest(symbol, interval="1h", days_back=days_back)


# if __name__ == "__main__":
#     df = get_open_interest("BTCUSDT", interval="1h", days_back=60)
#     if not df.empty:
#         print(df.tail(10))
#         print(f"\nRecords : {len(df)}")
#         print(f"Range   : {df.index[0]} → {df.index[-1]}")