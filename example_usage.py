"""
example_usage.py — How to wire your model into btc_env.

Run:
    python example_usage.py

This shows:
    1. How to implement BaseModel with your trained model
    2. How to define a custom position sizer
    3. How to run a backtest
    4. How to start paper trading
"""

import logging
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

from btc_env import make_env, BaseModel, Signal, PositionSizer
from btc_env.models.base_model import EMACrossoverModel


# =============================================================================
# STEP 1 — Plug in your model
# =============================================================================

class MyBTCModel(BaseModel):
    """
    Replace the body of predict() with your actual model inference.

    state shape: (window_size, n_features)
    Default features (in order):
        0: open   1: high   2: low   3: close   4: volume
        5: returns  6: hl_range  7: body  8: vol_change
    All features are rolling z-score normalised.
    """

    def __init__(self, model_path: str = None):
        # Load your model here
        # e.g. self.model = torch.load(model_path)
        #      self.model = joblib.load(model_path)
        self.model_path = model_path
        # Fallback to EMACrossoverModel until you plug in your own
        self._fallback = EMACrossoverModel()

    def predict(self, state: np.ndarray) -> str:
        # ----------------------------------------------------------------
        # Replace this with your real inference:
        #
        # Example — sklearn model expecting flat features:
        #   flat = state.flatten().reshape(1, -1)
        #   pred = self.model.predict(flat)[0]   # 0=BUY, 1=SELL, 2=HOLD
        #   return [Signal.BUY, Signal.SELL, Signal.HOLD][pred]
        #
        # Example — PyTorch LSTM:
        #   import torch
        #   x = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        #   with torch.no_grad():
        #       logits = self.model(x)
        #   idx = logits.argmax(dim=-1).item()
        #   return [Signal.BUY, Signal.SELL, Signal.HOLD][idx]
        # ----------------------------------------------------------------

        # Using EMA crossover baseline until you wire your own model
        return self._fallback.predict(state)

    def reset(self):
        # Called before each episode. Reset any stateful internals here.
        # e.g. self.hidden_state = None
        pass

    def on_trade_result(self, signal, pnl, metadata):
        # Optional: log or use for online learning
        print(f"  Trade closed | signal={signal} | PnL={pnl:.2f} USDT | "
              f"entry={metadata['entry_price']:.2f} -> exit={metadata['exit_price']:.2f}")


# =============================================================================
# STEP 2 — Define your custom position sizer
# =============================================================================

class MyPositionSizer(PositionSizer):
    """
    Example: volatility-scaled position sizing.

    Risks a base fraction of balance, scaled DOWN when volatility is high.
    You have access to:
        signal:     BUY | SELL | HOLD
        portfolio:  balance, position, trades, equity_curve
        price:      current fill price
        confidence: optional float from model (if you return it)
        volatility: rolling std of returns (from env)
    """

    def __init__(self, base_fraction: float = 0.15, vol_scale: bool = True):
        self.base_fraction = base_fraction
        self.vol_scale     = vol_scale

    def __call__(self, signal, portfolio, price, confidence=None, volatility=None, **kwargs) -> float:
        usdt_to_risk = portfolio.balance * self.base_fraction

        if self.vol_scale and volatility and volatility > 0:
            # Scale down position in high-vol regimes
            vol_scalar   = min(1.0, 0.02 / (volatility + 1e-8))
            usdt_to_risk *= vol_scalar

        if confidence:
            # Scale with model confidence if available
            usdt_to_risk *= confidence

        quantity = usdt_to_risk / price
        return max(quantity, 0.0)


# =============================================================================
# STEP 3 — Create the environment
# =============================================================================

model  = MyBTCModel()
sizer  = MyPositionSizer(base_fraction=0.15)

backtest_env, paper_env = make_env(
    model=model,
    market="spot",               # "spot" | "futures"
    initial_balance=10_000.0,
    position_sizer=sizer,
    symbol="BTCUSDT",
    interval="60",               # 1h candles
    window=50,                   # lookback window fed to model
    fee_rate=0.001,              # 0.1% Bybit taker fee
    slippage_bps=5.0,            # 5 bps slippage
    verbose=True,
)


# =============================================================================
# STEP 4a — Run a backtest
# =============================================================================

def run_backtest():
    print("\n" + "="*50)
    print("  RUNNING BACKTEST")
    print("="*50)

    feed = backtest_env.feed

    # Fetch historical data from Bybit
    df = feed.fetch_historical(start="2024-01-01", end="2024-12-31")

    # Build feature windows (no lookahead)
    feature_windows, timestamps = feed.build_features(df, window=50)

    # Run the episode
    report = backtest_env.run(feature_windows, df)

    # report is also returned for further analysis
    return report


# =============================================================================
# STEP 4b — Run paper trading (live, non-blocking)
# =============================================================================

def run_paper_trading(max_steps: int = 48):
    print("\n" + "="*50)
    print("  STARTING PAPER TRADING")
    print("="*50)

    paper_env.max_steps = max_steps  # e.g. 48 steps = 48 hours at 1h candles
    paper_env.start(blocking=False)  # runs in background thread

    # Your main process can do other things here
    # Check status any time:
    import time
    while paper_env._running:
        status = paper_env.status()
        print(f"  Live status: step={status['step']} | "
              f"balance={status['portfolio']['balance']:.2f} | "
              f"unrealized_pnl={status['portfolio']['unrealized_pnl']:.2f}")
        time.sleep(60)   # check every minute

    report = paper_env.get_report()
    if report:
        print(report)
    return report


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "backtest"

    if mode == "backtest":
        run_backtest()
    elif mode == "paper":
        run_paper_trading(max_steps=24)
    else:
        print("Usage: python example_usage.py [backtest|paper]")
