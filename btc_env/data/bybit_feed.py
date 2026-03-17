"""
bybit_feed.py — Unified data feed for Bybit
=============================================

Modes:
    historical : fetches OHLCV via Bybit REST, returns a DataFrame
    live       : polls the latest closed candle + current price
    pipeline   : delegates feature engineering to the real training pipeline
                 (data/pipeline/aligner.py) so the model sees identical features

Usage:
    feed = BybitFeed(symbol="BTCUSDT", market="spot", interval="60")
    df   = feed.fetch_historical(start="2024-01-01", end="2024-12-31")

    # For backtesting (uses saved parquet files):
    X, y, cols = feed.build_backtest_features(start="2024-01-01", end="2024-12-31")

    # For live/paper trading (fetches from all 8 sources via API):
    state, cols = feed.build_live_features(window=50)
"""

import os
import sys
import json
import time
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

BYBIT_REST = "https://api.bybit.com"

# Map market type to Bybit category string
CATEGORY_MAP = {
    "spot":    "spot",
    "futures": "linear",   # USDT-margined perps
}

# Path to the data pipeline
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
PIPELINE_OUTPUT = DATA_DIR / "pipeline_output"
FEATURE_COLS_PATH = PIPELINE_OUTPUT / "feature_cols.json"


def _ensure_data_path():
    """Add the data directory and backend root to sys.path so pipeline imports work."""
    data_str = str(DATA_DIR)
    if data_str not in sys.path:
        sys.path.insert(0, data_str)
    # Also add the backend root so `from config import config` and
    # `from xchange import ...` resolve correctly after they were moved
    # from data/ to backend/
    backend_root = str(DATA_DIR.parent)
    if backend_root not in sys.path:
        sys.path.insert(0, backend_root)


class BybitFeed:
    """
    Unified data feed for Bybit — spot and futures (linear perps).

    For feature engineering, delegates to the real training pipeline
    (data/pipeline/aligner.py) so the model receives the exact same
    38-feature set it was trained on.
    """

    def __init__(
        self,
        symbol: str = "BTCUSDT",
        market: str = "spot",           # "spot" | "futures"
        interval: str = "60",           # minutes as string — Bybit convention
        feature_cols: Optional[list] = None,
    ):
        self.symbol = symbol
        self.market = market
        self.category = CATEGORY_MAP.get(market, "spot")
        self.interval = interval

        # Load the saved feature columns from training
        if feature_cols:
            self.feature_cols = feature_cols
        elif FEATURE_COLS_PATH.exists():
            with open(FEATURE_COLS_PATH) as f:
                self.feature_cols = json.load(f)
            logger.info(f"Loaded {len(self.feature_cols)} feature columns from {FEATURE_COLS_PATH}")
        else:
            self.feature_cols = None
            logger.warning("No feature_cols.json found — pipeline will determine columns dynamically")

    # ------------------------------------------------------------------
    # Historical OHLCV fetch (raw — used by the pipeline internally)
    # ------------------------------------------------------------------

    def fetch_historical(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        max_candles: int = 200_000,
    ) -> pd.DataFrame:
        """
        Fetch full OHLCV history between start and end (inclusive).

        Returns:
            DataFrame with columns: open, high, low, close, volume
            Index: DatetimeIndex UTC
        """
        end_ms = self._to_ms(end) if end else int(time.time() * 1000)
        interval_ms = int(self.interval) * 60 * 1000

        if start:
            start_ms = self._to_ms(start)
        else:
            start_ms = end_ms - (max_candles * interval_ms)

        all_rows = []
        cursor_ms = start_ms

        logger.info(f"Fetching {self.symbol} {self.market} {self.interval}m candles "
                    f"from {start or 'calculated_start'} to {end or 'now'}")

        while cursor_ms < end_ms and len(all_rows) < max_candles:
            batch = self._fetch_klines(cursor_ms, end_ms, limit=200)
            if not batch:
                break
            all_rows.extend(batch)
            last_ts = int(batch[-1][0])
            cursor_ms = last_ts + interval_ms
            time.sleep(0.1)   # polite rate limiting

        if not all_rows:
            raise ValueError(f"No data returned for {self.symbol} between {start or 'calculated_start'} and {end or 'now'}")

        df = self._to_dataframe(all_rows)
        df = df[(df.index >= pd.Timestamp(start_ms, unit="ms", tz="UTC")) &
                (df.index <= pd.Timestamp(end_ms, unit="ms", tz="UTC"))]
                
        if not start and len(df) > max_candles:
            df = df.tail(max_candles)
            
        logger.info(f"Fetched {len(df)} candles")
        return df

    def _fetch_klines(self, start_ms: int, end_ms: int, limit: int = 200) -> list:
        url = f"{BYBIT_REST}/v5/market/kline"
        params = {
            "category": self.category,
            "symbol":   self.symbol,
            "interval": self.interval,
            "start":    start_ms,
            "end":      end_ms,
            "limit":    limit,
        }
        try:
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            if data["retCode"] != 0:
                logger.error(f"Bybit API error: {data['retMsg']}")
                return []
            rows = data["result"]["list"]
            return list(reversed(rows))
        except Exception as e:
            logger.error(f"Fetch error: {e}")
            return []

    def _to_dataframe(self, rows: list) -> pd.DataFrame:
        df = pd.DataFrame(rows, columns=[
            "timestamp", "open", "high", "low", "close", "volume", "turnover"
        ])
        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(np.int64), unit="ms", utc=True)
        df = df.set_index("timestamp")
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
        df = df[["open", "high", "low", "close", "volume"]]
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="last")]
        return df

    # ------------------------------------------------------------------
    # Live polling
    # ------------------------------------------------------------------

    def latest_closed_candle(self) -> Optional[pd.Series]:
        """
        Fetch the most recently closed candle from Bybit REST.
        """
        rows = self._fetch_klines(
            start_ms=int(time.time() * 1000) - int(self.interval) * 60 * 1000 * 3,
            end_ms=int(time.time() * 1000),
            limit=3,
        )
        if not rows:
            return None
        df = self._to_dataframe(rows)
        closed = df.iloc[-2] if len(df) >= 2 else df.iloc[-1]
        return closed

    def fetch_current_price(self, symbol: Optional[str] = None) -> float:
        """
        Fetch the current instantaneous mark price.
        Used for updating live equity ticks between closed candles.
        """
        sym = symbol or self.symbol
        url = f"{BYBIT_REST}/v5/market/tickers"
        params = {
            "category": self.category,
            "symbol": sym,
        }
        try:
            resp = requests.get(url, params=params, timeout=5)
            resp.raise_for_status()
            data = resp.json()
            if data["retCode"] != 0:
                logger.error(f"Bybit ticker error: {data['retMsg']}")
                return 0.0
            ticker = data["result"]["list"][0]
            price_str = ticker.get("markPrice") or ticker.get("lastPrice")
            return float(price_str) if price_str else 0.0
        except Exception as e:
            logger.error(f"Ticker fetch error: {e}")
            return 0.0

    # ------------------------------------------------------------------
    # REAL Pipeline Feature Engineering
    # ------------------------------------------------------------------

    def build_backtest_features(
        self,
        start: str = "2024-01-01",
        end: Optional[str] = None,
        window: int = 50,
        norm_window: int = 200,
    ) -> tuple:
        """
        Build the full feature matrix for backtesting using the REAL
        training data pipeline (from saved parquet files on disk).

        Returns:
            X       : pd.DataFrame of normalized features (n_samples, n_features)
            y       : pd.Series of targets
            feature_cols : list of column names
        """
        _ensure_data_path()
        from pipeline.aligner import build_backtest_dataset

        feature_cols_path = str(FEATURE_COLS_PATH) if FEATURE_COLS_PATH.exists() else None

        X, y, feature_cols = build_backtest_dataset(
            start_date=start,
            end_date=end,
            norm_window=norm_window,
            feature_cols_path=feature_cols_path,
        )
        return X, y, feature_cols

    def build_live_features(
        self,
        window: int = 50,
        norm_window: int = 200,
    ) -> tuple:
        """
        Fetch latest data from ALL 8 sources via live API, run the full
        training pipeline, and return the most recent state array.

        Called every time a new 1h candle closes during paper trading.

        Returns:
            state        : np.ndarray of shape (window, n_features)
            feature_cols : list of column names
        """
        _ensure_data_path()
        from pipeline.aligner import build_live_state

        feature_cols_path = str(FEATURE_COLS_PATH) if FEATURE_COLS_PATH.exists() else None

        state, feature_cols = build_live_state(
            window=window,
            norm_window=norm_window,
            feature_cols_path=feature_cols_path,
        )
        return state, feature_cols

    # ------------------------------------------------------------------
    # Legacy build_features (kept for backwards compatibility)
    # ------------------------------------------------------------------

    def build_features(self, df: pd.DataFrame, window: int = 50):
        """
        DEPRECATED — Use build_live_features() or build_backtest_features().
        Falls back to build_live_features() for paper trading.
        """
        logger.warning("build_features() is deprecated — use build_live_features() for live data")
        return self.build_live_features(window=window)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_ms(date_str: str) -> int:
        dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
