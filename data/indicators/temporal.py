import numpy as np
import pandas as pd


# Bitcoin halving dates — add future halvings as they are confirmed
HALVING_DATES = [
    pd.Timestamp("2012-11-28", tz="UTC"),
    pd.Timestamp("2016-07-09", tz="UTC"),
    pd.Timestamp("2020-05-11", tz="UTC"),
    pd.Timestamp("2024-04-20", tz="UTC"),
    pd.Timestamp("2028-03-01", tz="UTC"),  # approximate
]


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add cyclical time encodings and halving-cycle features to a DataFrame.

    Expects a DatetimeIndex (UTC). Adds these columns in-place:
        - hour_sin, hour_cos   : sin/cos encoding of hour-of-day  (0–23)
        - dow_sin, dow_cos     : sin/cos encoding of day-of-week  (0–6)
        - weekend_flag         : 1 if Saturday/Sunday, else 0
        - days_since_halving   : calendar days since the most recent halving
        - days_to_next_halving : calendar days until the next estimated halving

    Why sin/cos?  hour=23 and hour=0 are adjacent in time but 23 and 0
    are far apart as plain integers.  Sin/cos encoding preserves the
    circular relationship so the model sees them as neighbours.

    Args:
        df (pd.DataFrame): Must have a DatetimeIndex (UTC).

    Returns:
        pd.DataFrame: Same DataFrame with temporal columns appended.
    """
    idx = df.index

    # ── Intraday / Weekly cyclical encoding ──────────────────────────
    hours = idx.hour
    df["hour_sin"] = np.sin(2 * np.pi * hours / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hours / 24)

    dow = idx.dayofweek
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    df["weekend_flag"] = (dow >= 5).astype(int)

    # ── Halving cycle awareness ──────────────────────────────────────
    df["days_since_halving"]  = idx.map(lambda ts: _days_since_halving(ts))
    df["days_to_next_halving"] = idx.map(lambda ts: _days_to_next_halving(ts))

    return df


def _days_since_halving(ts: pd.Timestamp) -> int:
    """Days since the most recent halving before `ts`."""
    past = [h for h in HALVING_DATES if h <= ts]
    if not past:
        return 0
    return (ts - past[-1]).days


def _days_to_next_halving(ts: pd.Timestamp) -> int:
    """Days until the next halving after `ts`."""
    future = [h for h in HALVING_DATES if h > ts]
    if not future:
        return 0  # no future halving date defined yet
    return (future[0] - ts).days


# if __name__ == "__main__":
#     # Quick smoke test with a tiny date range
#     idx = pd.date_range("2026-03-10", periods=48, freq="1h", tz="UTC")
#     df = pd.DataFrame({"close": np.random.randn(48)}, index=idx)
#     df = add_temporal_features(df)
#     print(df[["hour_sin", "hour_cos", "dow_sin", "dow_cos",
#               "weekend_flag", "days_since_halving", "days_to_next_halving"]].head(30))
#     print(f"\nColumns: {df.columns.tolist()}")
