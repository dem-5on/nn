import time
import pandas as pd
from xchange import bybit_future


# Bybit period mapping (ccxt unified interval -> Bybit API period string)
_PERIOD_MAP = {
    "5m": "5min", "15m": "15min", "30m": "30min",
    "1h": "1h", "4h": "4h", "1d": "1d",
}


def get_long_short_ratio(symbol: str = "BTC/USDT:USDT",
                         interval: str = "1h",
                         days_back: int = 7,
                         limit: int = 500) -> pd.DataFrame:
    """
    Fetch long/short account-ratio from Bybit.

    Ratio > 1 → more long accounts than short accounts
    Ratio < 1 → more short accounts than long accounts

    Uses Bybit v5 /market/account-ratio via ccxt's implicit API.
    """
    period = _PERIOD_MAP.get(interval, interval)

    try:
        response = bybit_future.publicGetV5MarketAccountRatio({
            "category": "linear",
            "symbol": "BTCUSDT",
            "period": period,
            "limit": min(limit, 500),
        })

        rows = response.get("result", {}).get("list", [])
        if not rows:
            print(f"⚠️  No long/short ratio data returned for {symbol}")
            return pd.DataFrame()

        records = []
        for r in rows:
            records.append({
                "timestamp":        int(r["timestamp"]),
                "buy_ratio":        float(r["buyRatio"]),
                "sell_ratio":       float(r["sellRatio"]),
                "long_short_ratio": float(r["buyRatio"]) / max(float(r["sellRatio"]), 1e-8),
            })

        df = pd.DataFrame(records)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df["timestamp"] = df["timestamp"].dt.tz_localize(None)
        df.set_index("timestamp", inplace=True)
        df.sort_index(inplace=True)

        # Filter to requested time range
        cutoff = pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(days=days_back)
        df = df[df.index >= cutoff]

        return df

    except Exception as e:
        print(f"❌ Error fetching long/short ratio for {symbol}: {e}")
        return pd.DataFrame()


# if __name__ == "__main__":
#     print("── Long/Short Ratio ──")
#     print(get_long_short_ratio().tail(10))
