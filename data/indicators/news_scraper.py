"""
Master Data Pipeline — Aligner
===============================
Merges ALL data sources into a single, model-ready DataFrame.

Pipeline steps (from project.md Section 13):
  1. Ingest   — call every fetcher, collect raw DataFrames
  2. Align    — join everything onto a unified 1h DatetimeIndex (UTC)
  3. Engineer — add temporal/cycle features
  4. Lag      — shift(1) all features to prevent lookahead bias
  5. Filter   — drop highly correlated columns (threshold 0.90)
  6. Normalize — rolling-window z-score (window=200)
  7. Export   — return clean (X, y) + save feature_cols.json
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path

# ── Data Fetchers ────────────────────────────────────────────────────
from ohlcv.ohlcv import get_ohlcv, derived_features

from micro.funding_rate    import get_funding_rate
from micro.perp_premium    import get_perp_premium
from micro.long_short_ratio import get_long_short_ratio
from micro.open_interest   import compute_oi_change_4h

from indicators.macro_indicator    import get_macro_indicators
from indicators.sentiment          import get_fear_greed
from indicators.stablecoin_history import get_stablecoin_history
from indicators.temporal           import add_temporal_features


# =====================================================================
#  1. INGEST — fetch all raw data
# =====================================================================

def _ensure_utc_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure index is a UTC-aware DatetimeIndex."""
    if df.empty:
        return df
    if not isinstance(df.index, pd.DatetimeIndex):
        if "timestamp" in df.columns:
            df = df.set_index("timestamp")
        else:
            return df
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df.index.name = "timestamp"
    return df


def ingest_all(symbol: str = "BTC/USDT:USDT",
               symbol_plain: str = "BTCUSDT",
               symbol_spot: str = "BTC/USDT",
               days_back: int = 30) -> dict[str, pd.DataFrame]:
    """
    Call every data fetcher and return a dict of raw DataFrames.
    Each DataFrame is normalized to a UTC DatetimeIndex.
    Failed fetchers return empty DataFrames (the pipeline continues).
    """
    sources = {}

    # ── Hourly: Core OHLCV + Technical Indicators ────────────────
    print("📊 Fetching OHLCV + derived features...")
    try:
        ohlcv = get_ohlcv(symbol, "1h", days_back)
        if not ohlcv.empty:
            ohlcv = derived_features(ohlcv)
        sources["ohlcv"] = _ensure_utc_index(ohlcv)
    except Exception as e:
        print(f"  ❌ OHLCV failed: {e}")
        sources["ohlcv"] = pd.DataFrame()

    # ── Hourly: Perp Premium ─────────────────────────────────────
    print("📊 Fetching perp premium...")
    try:
        pp = get_perp_premium(symbol, symbol_spot, "1h", days_back)
        sources["perp_premium"] = _ensure_utc_index(pp)
    except Exception as e:
        print(f"  ❌ Perp premium failed: {e}")
        sources["perp_premium"] = pd.DataFrame()

    # ── Hourly: Long/Short Ratio ─────────────────────────────────
    print("📊 Fetching long/short ratio...")
    try:
        lsr = get_long_short_ratio(symbol, "1h", days_back)
        sources["long_short"] = _ensure_utc_index(lsr)
    except Exception as e:
        print(f"  ❌ Long/short ratio failed: {e}")
        sources["long_short"] = pd.DataFrame()

    # ── Sub-hourly: Open Interest → resample to 1h ───────────────
    print("📊 Fetching open interest...")
    try:
        oi = compute_oi_change_4h(symbol_plain, days_back)
        oi = _ensure_utc_index(oi)
        # Keep only numeric pipeline columns
        oi_cols = ["open_interest", "oi_change_4h", "oi_change_4h_pct"]
        oi = oi[[c for c in oi_cols if c in oi.columns]]
        sources["open_interest"] = oi
    except Exception as e:
        print(f"  ❌ Open interest failed: {e}")
        sources["open_interest"] = pd.DataFrame()

    # ── 8-hourly: Funding Rate → forward-fill to 1h ──────────────
    print("📊 Fetching funding rates...")
    try:
        fr = get_funding_rate(symbol_plain, days_back)
        sources["funding_rate"] = _ensure_utc_index(fr)
    except Exception as e:
        print(f"  ❌ Funding rate failed: {e}")
        sources["funding_rate"] = pd.DataFrame()

    # ── Daily: Macro indicators ──────────────────────────────────
    print("📊 Fetching macro indicators...")
    try:
        macro = get_macro_indicators(days_back)
        sources["macro"] = _ensure_utc_index(macro)
    except Exception as e:
        print(f"  ❌ Macro indicators failed: {e}")
        sources["macro"] = pd.DataFrame()

    # ── Daily: Fear & Greed Index ────────────────────────────────
    print("📊 Fetching Fear & Greed Index...")
    try:
        fng = get_fear_greed(days_back)
        sources["fear_greed"] = _ensure_utc_index(fng)
    except Exception as e:
        print(f"  ❌ Fear & Greed failed: {e}")
        sources["fear_greed"] = pd.DataFrame()

    # ── Daily: Stablecoin supply ─────────────────────────────────
    print("📊 Fetching stablecoin history...")
    try:
        sc = get_stablecoin_history(days_back)
        sources["stablecoin"] = _ensure_utc_index(sc)
    except Exception as e:
        print(f"  ❌ Stablecoin history failed: {e}")
        sources["stablecoin"] = pd.DataFrame()

    return sources


# =====================================================================
#  2. ALIGN — merge onto a unified 1h index, forward-fill slower data
# =====================================================================

def align_to_hourly(sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Join all source DataFrames onto the OHLCV hourly index.

    - Hourly sources  → merge_asof (nearest match within 1h)
    - Sub-daily sources (funding 8h, OI) → resample to 1h, forward-fill
    - Daily sources   → resample to 1h, forward-fill
    """
    base = sources.get("ohlcv")
    if base is None or base.empty:
        raise ValueError("Cannot align: OHLCV (base) data is empty.")

    base = base.sort_index()

    # Merge each non-base source
    for name, df in sources.items():
        if name == "ohlcv" or df.empty:
            continue

        df = df.sort_index()

        # Drop non-numeric / duplicate columns that would conflict
        overlap = set(df.columns) & set(base.columns)
        if overlap:
            df = df.drop(columns=list(overlap))
            if df.empty:
                continue

        # Resample slower data to hourly, forward-fill
        # Figure out median spacing of the source
        if len(df) >= 2:
            median_gap = df.index.to_series().diff().median()
            if median_gap > pd.Timedelta(hours=1):
                df = df.resample("1h").ffill()

        # Left-join onto base index
        base = base.join(df, how="left")

    # Forward-fill any remaining NaN from slower signals
    base.ffill(inplace=True)

    return base


# =====================================================================
#  3. TEMPORAL — add time/cycle features
# =====================================================================

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Wraps indicators.temporal.add_temporal_features."""
    return add_temporal_features(df)


# =====================================================================
#  4. LAG — shift features to prevent lookahead bias
# =====================================================================

def lag_features(df: pd.DataFrame, target_col: str = "log_return") -> pd.DataFrame:
    """
    Shift ALL feature columns by 1 period so that features at time t
    are used to predict the target at time t.

    The target column itself is NOT shifted — it represents the value
    we are trying to predict.

    CRITICAL: Without this step, the model sees the answer in the input.
    """
    feature_cols = [c for c in df.columns if c != target_col]
    df[feature_cols] = df[feature_cols].shift(1)
    df.dropna(subset=[target_col], inplace=True)  # drop the first row (NaN target)
    return df


# =====================================================================
#  5. CORRELATION FILTER — drop redundant features
# =====================================================================

def drop_correlated(df: pd.DataFrame, threshold: float = 0.90) -> pd.DataFrame:
    """
    Drop one of every pair of features whose absolute Pearson correlation
    exceeds `threshold`.  Keeps the first column alphabetically.
    """
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]

    if to_drop:
        print(f"🗑️  Dropping {len(to_drop)} correlated features (r > {threshold}):")
        for c in to_drop:
            print(f"    - {c}")
        df = df.drop(columns=to_drop)

    return df


# =====================================================================
#  6. ROLLING NORMALIZATION — z-score using past data only
# =====================================================================

def rolling_normalize(df: pd.DataFrame, window: int = 200,
                      exclude: list[str] | None = None) -> pd.DataFrame:
    """
    Normalize each numeric column using only the past `window` observations.
    This prevents future statistics from leaking into training data.

    If the dataset is smaller than `window`, the window is automatically
    reduced to half the dataset length (minimum 20) so we don't lose
    all rows.

    Args:
        df: Feature DataFrame
        window: Lookback window for mean/std calculation
        exclude: Columns to skip (e.g. the target, binary flags)
    """
    # Adaptive window — avoid dropping everything on small datasets
    if len(df) <= window:
        window = max(len(df) // 2, 20)
        print(f"  ⚠️  Dataset too small for requested window, using window={window}")

    exclude = set(exclude or [])
    cols_to_norm = [c for c in df.select_dtypes(include=[np.number]).columns
                    if c not in exclude]

    min_p = max(window // 2, 10)
    rolling_mean = df[cols_to_norm].rolling(window=window, min_periods=min_p).mean()
    rolling_std  = df[cols_to_norm].rolling(window=window, min_periods=min_p).std()

    df[cols_to_norm] = (df[cols_to_norm] - rolling_mean) / (rolling_std + 1e-8)

    # Step 1: drop columns that are entirely NaN after normalization
    # (e.g. a feature source that returned no data but left an empty column)
    all_nan_cols = [c for c in df.columns if df[c].isna().all()]
    if all_nan_cols:
        print(f"  ⚠️  Dropping {len(all_nan_cols)} all-NaN columns: {all_nan_cols}")
        df.drop(columns=all_nan_cols, inplace=True)

    # Step 2: drop rows where ANY normalized feature is still NaN
    # (warmup period at the start of the rolling window)
    before = len(df)
    df.dropna(inplace=True)
    dropped = before - len(df)
    if dropped:
        print(f"  ℹ️  Dropped {dropped} warmup rows after normalization")

    return df


# =====================================================================
#  7. FULL PIPELINE — run everything end to end
# =====================================================================

def build_dataset(
    symbol: str = "BTC/USDT:USDT",
    symbol_plain: str = "BTCUSDT",
    symbol_spot: str = "BTC/USDT",
    days_back: int = 60,   # norm_window=200 needs 200+ hourly rows AFTER all joins.
                           # 60 days = ~1440 raw candles, safely covers the 200-row warmup.
                           # For training use 365+ days. 30 days is never enough.
    target_col: str = "log_return",
    corr_threshold: float = 0.90,
    norm_window: int = 200,
    output_dir: str = "pipeline_output",
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """
    End-to-end dataset construction.

    Returns:
        X  : normalized feature DataFrame  (n_samples, n_features)
        y  : target Series                 (n_samples,)
        feature_cols : ordered list of feature column names
    """
    print("=" * 60)
    print("  BTC Neural Network — Data Pipeline")
    print("=" * 60)

    # Sanity check — norm_window needs at least that many hourly rows AFTER joins.
    # 1 day = 24 hourly candles. Add 20% buffer for rows lost to joins/dropna.
    min_days = int((norm_window / 24) * 1.2)
    if days_back < min_days:
        print(f"\n  ⚠️  WARNING: days_back={days_back} may be too small for "
              f"norm_window={norm_window}.")
        print(f"     Recommended minimum: days_back={min_days}. "
              f"For training use days_back=365+.\n")

    # Step 1: Ingest
    print("\n[1/7] Ingesting data sources...")
    sources = ingest_all(symbol, symbol_plain, symbol_spot, days_back)
    live_count = sum(1 for v in sources.values() if not v.empty)
    print(f"  ✅ {live_count}/{len(sources)} sources returned data\n")

    # Step 2: Align
    print("[2/7] Aligning to 1h timeframe...")
    df = align_to_hourly(sources)
    print(f"  ✅ Aligned shape: {df.shape}\n")

    # Step 3: Temporal features
    print("[3/7] Adding temporal & cycle features...")
    df = add_time_features(df)
    print(f"  ✅ Shape after temporal: {df.shape}\n")

    # Step 4: Lag features
    print(f"[4/7] Lagging features by 1 period (target = '{target_col}')...")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found. Available: {df.columns.tolist()}")
    df = lag_features(df, target_col)
    print(f"  ✅ Shape after lag: {df.shape}\n")

    # Step 5: Drop correlated
    print(f"[5/7] Dropping features with correlation > {corr_threshold}...")
    # Exclude non-numeric / target from correlation check
    df = drop_correlated(df, corr_threshold)
    print(f"  ✅ Shape after filter: {df.shape}\n")

    # Step 6: Rolling normalization
    print(f"[6/7] Rolling z-score normalization (window={norm_window})...")
    # Don't normalize binary flags or the target
    skip_cols = [target_col, "weekend_flag"]
    df = rolling_normalize(df, window=norm_window, exclude=skip_cols)
    print(f"  ✅ Shape after normalization: {df.shape}\n")

    # Step 7: Export
    print("[7/7] Exporting dataset...")
    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols]
    y = df[target_col]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    X.to_csv(out / "X.csv")
    y.to_frame().to_csv(out / "y.csv")
    with open(out / "feature_cols.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    print(f"  ✅ Saved to {out}/")
    print(f"     X.csv              : {X.shape}")
    print(f"     y.csv              : {y.shape}")
    print(f"     feature_cols.json  : {len(feature_cols)} features")

    print("\n" + "=" * 60)
    print(f"  Pipeline complete — {X.shape[0]} samples, {X.shape[1]} features")
    print("=" * 60)

    return X, y, feature_cols


# =====================================================================
#  CLI entry point
# =====================================================================

if __name__ == "__main__":
    X, y, cols = build_dataset(days_back=30)
    print(f"\nFeature columns:\n{cols}")
    print(f"\nX sample:\n{X.tail(5)}")
    print(f"\ny sample:\n{y.tail(5)}")