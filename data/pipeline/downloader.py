"""
BTC NN — Data Downloader
========================
Downloads all data sources to disk once.
The aligner then reads from disk instead of hitting APIs on every run.

Usage:
    # Download everything (recommended first run)
    python3 -m pipeline.downloader

    # Download specific sources only
    python3 -m pipeline.downloader --sources ohlcv funding_rate macro

    # Force re-download even if files exist
    python3 -m pipeline.downloader --force

Output directory structure:
    data/raw/
        btc_1h_ohlcv.parquet
        btc_1h_ohlcv_binance.parquet   ← pre-2018 history from Binance
        funding_rate.parquet
        open_interest.parquet
        perp_premium.parquet
        long_short_ratio.parquet
        macro_indicators.parquet
        fear_greed.parquet
        stablecoin_history.parquet

Notes:
    - OHLCV: Bybit goes back to ~2018. Binance spot goes back to 2017.
      This script fetches both and merges them.
    - Long/short ratio: Bybit only keeps ~90 days. Hard limit, cannot download more.
    - Liquidations: No REST history available. WebSocket only. Not downloaded here.
    - On-chain (Glassnode): Requires paid API key. Not included.
"""

import time
import argparse
from pathlib import Path

import pandas as pd

# ── Exchange ──────────────────────────────────────────────────────────────────
from xchange import bybit_future, bybit_spot

try:
    from xchange import binance_spot
    BINANCE_AVAILABLE = True
except ImportError:
    BINANCE_AVAILABLE = False

# ── Fetchers ──────────────────────────────────────────────────────────────────
from ohlcv.ohlcv           import derived_features
from micro.funding_rate    import get_funding_rate
from micro.open_interest   import get_open_interest
from micro.perp_premium    import get_perp_premium
from micro.long_short_ratio import get_long_short_ratio
from indicators.macro_indicator    import get_macro_indicators
from indicators.sentiment          import get_fear_greed
from indicators.stablecoin_history import get_stablecoin_history


# ── Config ────────────────────────────────────────────────────────────────────
RAW_DIR         = Path("data/raw")
SYMBOL_FUTURE   = "BTC/USDT:USDT"
SYMBOL_SPOT     = "BTC/USDT"
SYMBOL_PLAIN    = "BTCUSDT"
TIMEFRAME       = "1h"

# Date range for training data
# Bybit futures: ~2018-01-01 onwards
# Binance spot:  ~2017-08-01 onwards
BYBIT_START     = "2020-01-01"
BINANCE_START   = "2017-08-01"
END_DATE        = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")

# API history limits (hard caps, not configurable)
FUNDING_DAYS        = 365    # Bybit keeps ~1 year of funding history
OI_DAYS             = 365    # Bybit OI goes back ~1 year at 1h resolution
PERP_PREMIUM_DAYS   = 365
LONG_SHORT_DAYS     = 89     # Bybit hard cap ~90 days
MACRO_DAYS          = 365    # yfinance goes back years but daily res — 365 is enough
FEAR_GREED_DAYS     = 500    # alternative.me max is 500 records (500 days)
STABLECOIN_DAYS     = 730    # DeFiLlama has years of history


# ── Helpers ───────────────────────────────────────────────────────────────────

def _save(df: pd.DataFrame, filename: str) -> None:
    """Save DataFrame to parquet in RAW_DIR."""
    path = RAW_DIR / filename
    df.to_parquet(path)
    size_kb = path.stat().st_size / 1024
    print(f"  ✅ Saved {filename}  ({len(df)} rows, {size_kb:.1f} KB)")


def _load_if_exists(filename: str) -> pd.DataFrame | None:
    """Return existing parquet or None if not found."""
    path = RAW_DIR / filename
    if path.exists():
        df = pd.read_parquet(path)
        print(f"  📂 {filename} already exists ({len(df)} rows) — skipping")
        return df
    return None


def _ohlcv_range_bybit(start_date: str, end_date: str,
                        symbol: str = SYMBOL_FUTURE,
                        timeframe: str = TIMEFRAME) -> pd.DataFrame:
    """
    Fetch OHLCV via Bybit in 60-day chunks to bypass the ~2000 candle cap.
    Paginates forward from start_date to end_date.
    """
    chunks   = []
    current  = pd.Timestamp(start_date, tz="UTC")
    end      = pd.Timestamp(end_date,   tz="UTC")
    chunk_size = pd.Timedelta(days=60)

    while current < end:
        chunk_end = min(current + chunk_size, end)
        since_ms  = int(current.timestamp() * 1000)
        end_ms    = int(chunk_end.timestamp() * 1000)
        page_candles = []

        print(f"    {current.date()} → {chunk_end.date()}", end="", flush=True)

        while True:
            candles = bybit_future.fetch_ohlcv(
                symbol, timeframe, since=since_ms, limit=1000
            )
            if not candles:
                break

            page_candles.extend(candles)
            last_ts = candles[-1][0]

            if len(candles) < 1000 or last_ts >= end_ms:
                break

            since_ms = last_ts + 1
            time.sleep(bybit_future.rateLimit / 1000)

        if page_candles:
            df_chunk = pd.DataFrame(
                page_candles,
                columns=["timestamp", "open", "high", "low", "close", "volume"]
            )
            df_chunk["timestamp"] = pd.to_datetime(df_chunk["timestamp"], unit="ms", utc=True)
            df_chunk.set_index("timestamp", inplace=True)
            df_chunk = df_chunk[df_chunk.index <= chunk_end]
            chunks.append(df_chunk)
            print(f"  → {len(df_chunk)} candles")
        else:
            print("  → no data")

        current = chunk_end + pd.Timedelta(hours=1)
        time.sleep(0.5)

    if not chunks:
        return pd.DataFrame()

    df = pd.concat(chunks)
    df.sort_index(inplace=True)
    df.drop_duplicates(inplace=True)
    return df


def _ohlcv_range_binance(start_date: str, end_date: str,
                          symbol: str = SYMBOL_SPOT,
                          timeframe: str = TIMEFRAME) -> pd.DataFrame:
    """
    Fetch OHLCV from Binance spot for pre-Bybit history (2017–2018).
    """
    if not BINANCE_AVAILABLE:
        print("  ⚠️  binance_spot not in xchange.py — skipping Binance fetch")
        return pd.DataFrame()

    chunks   = []
    current  = pd.Timestamp(start_date, tz="UTC")
    end      = pd.Timestamp(end_date,   tz="UTC")
    chunk_size = pd.Timedelta(days=60)

    while current < end:
        chunk_end  = min(current + chunk_size, end)
        since_ms   = int(current.timestamp() * 1000)
        end_ms     = int(chunk_end.timestamp() * 1000)
        page_candles = []

        print(f"    {current.date()} → {chunk_end.date()}", end="", flush=True)

        while True:
            candles = binance_spot.fetch_ohlcv(
                symbol, timeframe, since=since_ms, limit=1000
            )
            if not candles:
                break

            page_candles.extend(candles)
            last_ts = candles[-1][0]

            if len(candles) < 1000 or last_ts >= end_ms:
                break

            since_ms = last_ts + 1
            time.sleep(binance_spot.rateLimit / 1000)

        if page_candles:
            df_chunk = pd.DataFrame(
                page_candles,
                columns=["timestamp", "open", "high", "low", "close", "volume"]
            )
            df_chunk["timestamp"] = pd.to_datetime(df_chunk["timestamp"], unit="ms", utc=True)
            df_chunk.set_index("timestamp", inplace=True)
            df_chunk = df_chunk[df_chunk.index <= chunk_end]
            chunks.append(df_chunk)
            print(f"  → {len(df_chunk)} candles")
        else:
            print("  → no data")

        current = chunk_end + pd.Timedelta(hours=1)
        time.sleep(0.5)

    if not chunks:
        return pd.DataFrame()

    df = pd.concat(chunks)
    df.sort_index(inplace=True)
    df.drop_duplicates(inplace=True)
    return df


# ── Download Functions ────────────────────────────────────────────────────────

def download_ohlcv(force: bool = False) -> None:
    """
    Download OHLCV from Bybit (2018 → now).
    If Binance is available, also fetch 2017-08 → 2018-01 and prepend.
    Engineers derived features after download.
    """
    print("\n📊 OHLCV")

    filename = "btc_1h_ohlcv.parquet"
    if not force and _load_if_exists(filename) is not None:
        return

    # Bybit: 2018 → now
    print(f"  Fetching Bybit futures {BYBIT_START} → {END_DATE}...")
    df_bybit = _ohlcv_range_bybit(BYBIT_START, END_DATE)

    if df_bybit.empty:
        print("  ❌ Bybit OHLCV fetch failed")
        return

    # Binance: 2017-08 → 2018-01 (fills the pre-Bybit gap)
    if BINANCE_AVAILABLE:
        print(f"  Fetching Binance spot {BINANCE_START} → {BYBIT_START} (pre-Bybit gap)...")
        df_binance = _ohlcv_range_binance(BINANCE_START, BYBIT_START)

        if not df_binance.empty:
            # Remove any overlap then prepend
            df_binance = df_binance[df_binance.index < df_bybit.index.min()]
            df_bybit   = pd.concat([df_binance, df_bybit])
            df_bybit.sort_index(inplace=True)
            print(f"  ✅ Merged Binance + Bybit: {len(df_bybit)} total candles")

    # Engineer features now — saves time during training
    print("  Engineering derived features...")
    df_bybit = derived_features(df_bybit)

    _save(df_bybit, filename)


def download_funding_rate(force: bool = False) -> None:
    print("\n📊 Funding Rate")
    filename = "funding_rate.parquet"
    if not force and _load_if_exists(filename) is not None:
        return

    df = get_funding_rate(SYMBOL_PLAIN, days_back=FUNDING_DAYS)
    if not df.empty:
        _save(df, filename)
    else:
        print("  ❌ Funding rate fetch failed")


def download_open_interest(force: bool = False) -> None:
    print("\n📊 Open Interest")
    filename = "open_interest.parquet"
    if not force and _load_if_exists(filename) is not None:
        return

    df = get_open_interest(SYMBOL_PLAIN, interval="1h", days_back=OI_DAYS)
    if not df.empty:
        _save(df, filename)
    else:
        print("  ❌ Open interest fetch failed")


def download_perp_premium(force: bool = False) -> None:
    print("\n📊 Perp Premium")
    filename = "perp_premium.parquet"
    if not force and _load_if_exists(filename) is not None:
        return

    df = get_perp_premium(SYMBOL_FUTURE, SYMBOL_SPOT, "1h", PERP_PREMIUM_DAYS)
    if not df.empty:
        _save(df, filename)
    else:
        print("  ❌ Perp premium fetch failed")


def download_long_short(force: bool = False) -> None:
    print("\n📊 Long/Short Ratio")
    print(f"  ⚠️  Bybit only keeps ~90 days of history — fetching {LONG_SHORT_DAYS} days")
    filename = "long_short_ratio.parquet"
    if not force and _load_if_exists(filename) is not None:
        return

    df = get_long_short_ratio(SYMBOL_FUTURE, "1h", LONG_SHORT_DAYS)
    if not df.empty:
        _save(df, filename)
    else:
        print("  ❌ Long/short ratio fetch failed")


def download_macro(force: bool = False) -> None:
    print("\n📊 Macro Indicators (yfinance)")
    filename = "macro_indicators.parquet"
    if not force and _load_if_exists(filename) is not None:
        return

    df = get_macro_indicators(days_back=MACRO_DAYS)
    if not df.empty:
        _save(df, filename)
    else:
        print("  ❌ Macro indicators fetch failed")


def download_fear_greed(force: bool = False) -> None:
    print("\n📊 Fear & Greed Index")
    filename = "fear_greed.parquet"
    if not force and _load_if_exists(filename) is not None:
        return

    df = get_fear_greed(days_back=FEAR_GREED_DAYS)
    if not df.empty:
        _save(df, filename)
    else:
        print("  ❌ Fear & Greed fetch failed")


def download_stablecoin(force: bool = False) -> None:
    print("\n📊 Stablecoin History (DeFiLlama)")
    filename = "stablecoin_history.parquet"
    if not force and _load_if_exists(filename) is not None:
        return

    df = get_stablecoin_history(days_back=STABLECOIN_DAYS)
    if not df.empty:
        _save(df, filename)
    else:
        print("  ❌ Stablecoin history fetch failed")


# ── Dispatcher ────────────────────────────────────────────────────────────────

ALL_SOURCES = {
    "ohlcv":          download_ohlcv,
    "funding_rate":   download_funding_rate,
    "open_interest":  download_open_interest,
    "perp_premium":   download_perp_premium,
    "long_short":     download_long_short,
    "macro":          download_macro,
    "fear_greed":     download_fear_greed,
    "stablecoin":     download_stablecoin,
}


def download_all(sources: list[str] | None = None, force: bool = False) -> None:
    """
    Download all (or specified) data sources to data/raw/.

    Args:
        sources: List of source names to download. None = all.
        force:   Re-download even if file already exists.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    targets = sources or list(ALL_SOURCES.keys())
    invalid = [s for s in targets if s not in ALL_SOURCES]
    if invalid:
        print(f"❌ Unknown sources: {invalid}")
        print(f"   Valid options: {list(ALL_SOURCES.keys())}")
        return

    print("=" * 60)
    print("  BTC NN — Data Downloader")
    print(f"  Output: {RAW_DIR.resolve()}")
    print(f"  Force:  {force}")
    print("=" * 60)

    start = time.time()
    for name in targets:
        ALL_SOURCES[name](force=force)

    elapsed = time.time() - start
    print(f"\n{'=' * 60}")
    print(f"  Done in {elapsed:.1f}s")
    print(f"  Files saved to: {RAW_DIR.resolve()}")
    print("=" * 60)

    # Print summary of what's on disk
    print("\n📁 data/raw/ contents:")
    for f in sorted(RAW_DIR.glob("*.parquet")):
        df  = pd.read_parquet(f)
        kb  = f.stat().st_size / 1024
        print(f"  {f.name:<40} {len(df):>6} rows  {kb:>8.1f} KB")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download BTC NN training data to disk"
    )
    parser.add_argument(
        "--sources", nargs="+",
        choices=list(ALL_SOURCES.keys()),
        help="Which sources to download (default: all)"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-download even if files already exist"
    )
    args = parser.parse_args()
    download_all(sources=args.sources, force=args.force)