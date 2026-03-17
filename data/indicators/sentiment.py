import requests
import pandas as pd

FEAR_GREED_URL = "https://api.alternative.me/fng/"


def get_fear_greed(days_back: int = 30) -> pd.DataFrame:
    """
    Fetch the Crypto Fear & Greed Index from alternative.me.

    Fear & Greed aggregates: volatility, market momentum, social media volume,
    dominance, and Google Trends — so it already covers several sentiment
    signals in one feature.

    Args:
        days_back (int): Number of days of history to fetch (max 500).
                         Use at least 30 for rolling warmup.

    Returns:
        pd.DataFrame: DatetimeIndex (UTC), columns:
                        - fear_greed_index  (int 0–100)
                      Daily resolution — forward-fill into hourly in align_features().
                      Returns empty DataFrame on error.
    """
    try:
        resp = requests.get(
            FEAR_GREED_URL,
            params={"limit": days_back},
            timeout=10
        )
        resp.raise_for_status()
        data = resp.json().get("data", [])

        if not data:
            print("⚠️  No Fear & Greed data returned")
            return pd.DataFrame()

        df = pd.DataFrame(data)[["timestamp", "value"]]
        df["timestamp"]        = pd.to_datetime(df["timestamp"].astype(int), unit="s", utc=True)
        df["fear_greed_index"] = df["value"].astype(int)
        df.drop(columns=["value"], inplace=True)
        df.set_index("timestamp", inplace=True)
        df.sort_index(inplace=True)

        return df

    except Exception as e:
        print(f"❌ Error fetching Fear & Greed Index: {e}")
        return pd.DataFrame()


# if __name__ == "__main__":
#     df = get_fear_greed(days_back=30)
#     print(df.tail(10))
#     print(f"\nRecords : {len(df)}")
#     print(f"Range   : {df.index[0]} → {df.index[-1]}")
#     print(f"Min/Max : {df['fear_greed_index'].min()} / {df['fear_greed_index'].max()}")