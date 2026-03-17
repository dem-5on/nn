import numpy as np
from typing import Union


class Signal:
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class BaseModel:
    """
    Abstract interface for any BTC direction prediction model.

    To plug in your model:
        1. Subclass BaseModel
        2. Implement predict(state) -> Signal
        3. Optionally implement reset() for stateful models (e.g. RNNs)
    """

    def predict(self, state: np.ndarray) -> str:
        """
        Given the current market state, return a trading signal.

        Args:
            state: np.ndarray of shape (window_size, n_features)

        Returns:
            Signal.BUY | Signal.SELL | Signal.HOLD
        """
        raise NotImplementedError

    def reset(self) -> None:
        """Called at the start of each episode."""
        pass

    def on_trade_result(self, signal: str, pnl: float, metadata: dict) -> None:
        pass


class EMACrossoverModel(BaseModel):
    """
    Baseline fallback model using EMA crossovers.
    Looks at the 'close' price column of the state feature window.
    """
    def __init__(self, short_window: int = 12, long_window: int = 26):
        self.short_window = short_window
        self.long_window = long_window

    def predict(self, state: np.ndarray) -> str:
        if len(state) < self.long_window:
            return Signal.HOLD

        if len(state.shape) == 2:
            closes = state[:, 3] if state.shape[1] > 3 else state[:, -1]
        else:
            closes = state

        short_ma = np.mean(closes[-self.short_window:])
        long_ma = np.mean(closes[-self.long_window:])
        prev_short_ma = np.mean(closes[-(self.short_window+1):-1])
        prev_long_ma = np.mean(closes[-(self.long_window+1):-1])

        if prev_short_ma <= prev_long_ma and short_ma > long_ma:
            return Signal.BUY
        elif prev_short_ma >= prev_long_ma and short_ma < long_ma:
            return Signal.SELL
        return Signal.HOLD
