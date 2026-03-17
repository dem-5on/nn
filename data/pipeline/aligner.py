import json
import numpy as np
import pandas as pd
from pathlib import Path
from ohlcv.ohlcv import get_ohlcv, derived_features
from micro.funding_rate     import get_funding_rate
from micro.perp_premium     import get_perp_premium
from micro.long_short_ratio import get_long_short_ratio
from micro.open_interest    import get_open_interest
from indicators.macro_indicator    import get_macro_indicators
from indicators.sentiment          import get_fear_greed
from indicators.stablecoin_history import get_stablecoin_history
from indicators.temporal           import add_temporal_features

RAW_DIR = Path("data/raw")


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


def _from_disk(filename: str, days_back: int | None = None) -> pd.DataFrame | None:
    """
    Load a parquet from data/raw/ if it exists.
    Trims to last `days_back` days if specified.
    Returns None if not found — caller falls back to live API.
    """
    path = RAW_DIR / filename
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df = _ensure_utc_index(df)
    if days_back is not None and not df.empty:
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days_back)
        df = df[df.index >= cutoff]
    print(f"  📂 {filename}  ({len(df)} rows from disk)")
    return df


def ingest_all(symbol: str = "BTC/USDT:USDT",
               symbol_plain: str = "BTCUSDT",
               symbol_spot: str = "BTC/USDT",
               days_back: int = 365) -> dict[str, pd.DataFrame]:
    """
    Load each source — disk first (data/raw/), live API as fallback.
    Each DataFrame is normalized to a UTC DatetimeIndex.
    Failed sources return empty DataFrames (pipeline continues).
    """
    sources = {}

    # ── Hourly: Core OHLCV + Technical Indicators ────────────────
    print("📊 OHLCV + derived features")
    try:
        ohlcv = _from_disk("btc_1h_ohlcv.parquet")
        if ohlcv is None:
            print("  🌐 Not on disk — fetching from API...")
            ohlcv = get_ohlcv(symbol, "1h", days_back)
            if not ohlcv.empty:
                ohlcv = derived_features(ohlcv)
        sources["ohlcv"] = _ensure_utc_index(ohlcv)
    except Exception as e:
        print(f"  ❌ OHLCV failed: {e}")
        sources["ohlcv"] = pd.DataFrame()

    # ── Hourly: Perp Premium ─────────────────────────────────────
    print("📊 Perp premium")
    try:
        pp = _from_disk("perp_premium.parquet")
        if pp is None:
            print("  🌐 Not on disk — fetching from API...")
            pp = get_perp_premium(symbol, symbol_spot, "1h", days_back)
        sources["perp_premium"] = _ensure_utc_index(pp)
    except Exception as e:
        print(f"  ❌ Perp premium failed: {e}")
        sources["perp_premium"] = pd.DataFrame()

    # ── Hourly: Long/Short Ratio ─────────────────────────────────
    print("📊 Long/short ratio")
    try:
        lsr = _from_disk("long_short_ratio.parquet")
        if lsr is None:
            print("  🌐 Not on disk — fetching from API (capped at 89 days)...")
            lsr = get_long_short_ratio(symbol, "1h", min(days_back, 89))
        sources["long_short"] = _ensure_utc_index(lsr)
    except Exception as e:
        print(f"  ❌ Long/short ratio failed: {e}")
        sources["long_short"] = pd.DataFrame()

    # ── Hourly: Open Interest ─────────────────────────────────────
    print("📊 Open interest")
    try:
        oi = _from_disk("open_interest.parquet")
        if oi is None:
            print("  🌐 Not on disk — fetching from API...")
            oi = get_open_interest(symbol_plain, interval="1h", days_back=days_back)
        oi = _ensure_utc_index(oi)
        oi_cols = ["open_interest", "oi_change_4h", "oi_change_4h_pct"]
        oi = oi[[c for c in oi_cols if c in oi.columns]]
        sources["open_interest"] = oi
    except Exception as e:
        print(f"  ❌ Open interest failed: {e}")
        sources["open_interest"] = pd.DataFrame()

    # ── 8-hourly: Funding Rate → forward-fill to 1h ──────────────
    print("📊 Funding rate")
    try:
        fr = _from_disk("funding_rate.parquet")
        if fr is None:
            print("  🌐 Not on disk — fetching from API...")
            fr = get_funding_rate(symbol_plain, days_back)
        sources["funding_rate"] = _ensure_utc_index(fr)
    except Exception as e:
        print(f"  ❌ Funding rate failed: {e}")
        sources["funding_rate"] = pd.DataFrame()

    # ── Daily: Macro indicators ──────────────────────────────────
    print("📊 Macro indicators")
    try:
        macro = _from_disk("macro_indicators.parquet")
        if macro is None:
            print("  🌐 Not on disk — fetching from API...")
            macro = get_macro_indicators(days_back)
        sources["macro"] = _ensure_utc_index(macro)
    except Exception as e:
        print(f"  ❌ Macro indicators failed: {e}")
        sources["macro"] = pd.DataFrame()

    # ── Daily: Fear & Greed Index ────────────────────────────────
    print("📊 Fear & Greed Index")
    try:
        fng = _from_disk("fear_greed.parquet")
        if fng is None:
            print("  🌐 Not on disk — fetching from API...")
            fng = get_fear_greed(days_back)
        sources["fear_greed"] = _ensure_utc_index(fng)
    except Exception as e:
        print(f"  ❌ Fear & Greed failed: {e}")
        sources["fear_greed"] = pd.DataFrame()

    # ── Daily: Stablecoin supply ─────────────────────────────────
    print("📊 Stablecoin history")
    try:
        sc = _from_disk("stablecoin_history.parquet")
        if sc is None:
            print("  🌐 Not on disk — fetching from API...")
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

    # Fill remaining NaN with 0 (= "average" in z-score space).
    # This happens for features with shorter history (funding, perp premium, etc.)
    # — they appear as neutral until their data begins, so the model trains
    # on the full OHLCV + technicals history without losing rows.
    nan_before = df.isna().sum().sum()
    df.fillna(0, inplace=True)
    if nan_before:
        print(f"  ℹ️  Filled {nan_before} NaN values with 0 (neutral z-score)")

    return df


# =====================================================================
#  7. FULL PIPELINE — run everything end to end
# =====================================================================

def build_dataset(
    symbol: str = "BTC/USDT:USDT",
    symbol_plain: str = "BTCUSDT",
    symbol_spot: str = "BTC/USDT",
    days_back: int = 365,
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

    # Step 1: Ingest
    print("\n[1/7] Ingesting data sources...")
    sources = ingest_all(symbol, symbol_plain, symbol_spot, days_back)
    live_count = sum(1 for v in sources.values() if not v.empty)
    print(f"  ✅ {live_count}/{len(sources)} sources returned data\n")

    # Step 2: Align
    print("[2/7] Aligning to 1h timeframe...")
    df = align_to_hourly(sources)
    print(f"  ✅ Aligned shape: {df.shape}\n")

    # Step 2b: Truncate to date range where all sources have data
    RICH_DATA_START = "2025-01-01"  # adjust if your derivatives data starts earlier
    df = df[df.index >= RICH_DATA_START]
    print(f"[2b/7] Truncated to {RICH_DATA_START} → now: {df.shape}\n")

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
    # Step 5b: Drop sparse features

    # SPARSE_FEATURES = [
    #     'funding_rate', 'funding_rate_ma8', 'funding_rate_ma24',
    #     'open_interest', 'oi_change_4h', 'oi_change_4h_pct',
    #     'perp_close', 'perp_premium_pct',
    #     'sp500_return', 'dxy_change', 'gold_return',
    #     'us10y_yield', 'vix',
    #     'fear_greed_index',
    #     'usdt_supply', 'usdc_supply', 'stablecoin_marketcap',
    #     'buy_ratio', 'sell_ratio', 'long_short_ratio',
    # ]
    # cols_to_drop = [c for c in SPARSE_FEATURES if c in df.columns]
    # if cols_to_drop:
    #     print(f"[5b/7] Dropping {len(cols_to_drop)} sparse features:")
    #     for c in cols_to_drop:
    #         print(f"    - {c}")
    #     df = df.drop(columns=cols_to_drop)
    #     print(f"  ✅ Shape after sparse drop: {df.shape}\n")

    # Step 6: Rolling normalization
    print(f"[6/7] Rolling z-score normalization (window={norm_window})...")

    
    # Don't normalize binary flags or the target
    skip_cols = [target_col, "weekend_flag", "sma200_regime", "vol_regime"]
    nan_pct = df.isna().mean().sort_values(ascending=False)
    print(nan_pct[nan_pct > 0.1])  # show columns with >10% NaN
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
#  8. BACKTEST DATASET — use saved parquet files from disk
# =====================================================================

def build_backtest_dataset(
    start_date: str = "2024-01-01",
    end_date: str | None = None,
    norm_window: int = 200,
    target_col: str = "log_return",
    corr_threshold: float = 0.90,
    feature_cols_path: str | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """
    Build the full feature matrix for backtesting from saved parquet files.
    Runs the exact same pipeline as build_dataset but filters to date range.

    If feature_cols_path is provided, only those columns are kept (ensuring
    the model sees the same features it was trained on).

    Returns:
        X  : normalized feature DataFrame
        y  : target Series
        feature_cols : list of feature column names
    """
    print(f"[Backtest] Building dataset from disk: {start_date} → {end_date or 'now'}")

    # Use the full pipeline
    X, y, feature_cols = build_dataset(
        days_back=365 * 5,  # fetch everything on disk
        target_col=target_col,
        corr_threshold=corr_threshold,
        norm_window=norm_window,
        output_dir="/tmp/backtest_pipeline_output",
    )

    # Filter to requested date range
    if start_date:
        mask = X.index >= pd.Timestamp(start_date, tz="UTC")
        X = X[mask]
        y = y[mask]
    if end_date:
        mask = X.index <= pd.Timestamp(end_date, tz="UTC")
        X = X[mask]
        y = y[mask]

    # If saved feature columns exist, reorder/filter to match training
    if feature_cols_path:
        saved_cols = json.load(open(feature_cols_path))
        available = [c for c in saved_cols if c in X.columns]
        X = X[available]
        feature_cols = available

    print(f"[Backtest] Final shape: X={X.shape}, y={y.shape}")
    return X, y, feature_cols


# =====================================================================
#  9. LIVE STATE — fetch latest data for paper/live trading
# =====================================================================

def build_live_state(
    window: int = 50,
    norm_window: int = 200,
    target_col: str = "log_return",
    corr_threshold: float = 0.90,
    feature_cols_path: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Fetch the latest data from all sources via live API, run the full
    pipeline, and return the most recent `window` rows as a state array
    for model.predict().

    This is called every time a new 1h candle closes during paper trading.

    Args:
        window: Number of recent rows to include in the state array
        norm_window: Rolling z-score normalization lookback
        target_col: Target column name (excluded from features)
        corr_threshold: Correlation filter threshold
        feature_cols_path: Path to saved feature_cols.json from training

    Returns:
        state: np.ndarray of shape (window, n_features)
        feature_cols: list of column names
    """
    # We need enough history for normalization + the window
    days_needed = max((norm_window + window) // 24 + 5, 30)

    print(f"[Live] Fetching latest {days_needed} days of data from all sources...")

    # Step 1: Ingest all sources (live API)
    sources = ingest_all(days_back=days_needed)
    live_count = sum(1 for v in sources.values() if not v.empty)
    print(f"[Live] {live_count}/{len(sources)} sources returned data")

    if sources.get("ohlcv") is None or sources["ohlcv"].empty:
        raise ValueError("OHLCV data fetch failed — cannot build live state")

    # Step 2: Align
    df = align_to_hourly(sources)

    # Step 3: Temporal features
    df = add_time_features(df)

    # Step 4: Lag
    if target_col not in df.columns:
        # For live trading, we still need log_return for the pipeline
        # but we won't use it as a prediction target
        if "close" in df.columns:
            df[target_col] = np.log(df["close"] / df["close"].shift(1))
    df = lag_features(df, target_col)

    # Step 5: Correlation filter
    if feature_cols_path:
        # Use saved columns from training — don't re-run correlation filter
        saved_cols = json.load(open(feature_cols_path))
        available = [c for c in saved_cols if c in df.columns]
        missing = [c for c in saved_cols if c not in df.columns]
        if missing:
            print(f"[Live] ⚠️ Missing {len(missing)} training features: {missing[:5]}...")
            # Fill missing columns with 0 (neutral z-score)
            for col in missing:
                df[col] = 0.0
            available = saved_cols
        feature_cols = available
    else:
        df = drop_correlated(df, corr_threshold)
        feature_cols = [c for c in df.columns if c != target_col]

    # Step 6: Rolling normalization
    skip_cols = [target_col, "weekend_flag", "sma200_regime", "vol_regime"]
    df = rolling_normalize(df, window=norm_window, exclude=skip_cols)

    # Extract the last `window` rows as the state array
    X = df[feature_cols]

    if len(X) < window:
        print(f"[Live] ⚠️ Only {len(X)} rows available, need {window}. Padding with zeros.")
        pad_rows = window - len(X)
        padding = pd.DataFrame(
            np.zeros((pad_rows, len(feature_cols))),
            columns=feature_cols,
        )
        X = pd.concat([padding, X], ignore_index=True)
        state = X.values[-window:]
    else:
        state = X.values[-window:]

    print(f"[Live] State shape: {state.shape}, Features: {len(feature_cols)}")
    return state, feature_cols


# =====================================================================
#  CLI entry point
# =====================================================================

if __name__ == "__main__":
    X, y, cols = build_dataset(days_back=365)
    print(f"\nFeature columns:\n{cols}")
    print(f"\nX sample:\n{X.tail(5)}")
    print(f"\ny sample:\n{y.tail(5)}")