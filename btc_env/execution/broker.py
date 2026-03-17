import logging
from typing import Callable, Optional
import numpy as np

from btc_env.execution.portfolio import Portfolio
from btc_env.models.base_model import Signal

logger = logging.getLogger(__name__)


class PositionSizer:
    """
    Base class for position sizing.
    Subclass this and implement __call__ to define your custom sizing logic.

    Example — fixed fractional:
        class FixedFractional(PositionSizer):
            def __init__(self, fraction=0.1):
                self.fraction = fraction
            def __call__(self, signal, portfolio, price, **kwargs):
                usdt_to_risk = portfolio.balance * self.fraction
                return usdt_to_risk / price

    Your sizer receives the full portfolio state so you can implement
    anything: Kelly, volatility-scaled, confidence-weighted, etc.
    """

    def __call__(
        self,
        signal: str,
        portfolio: Portfolio,
        price: float,
        confidence: Optional[float] = None,
        volatility: Optional[float] = None,
        **kwargs,
    ) -> float:
        """
        Returns the quantity of BTC to trade.
        Return 0.0 to skip the trade.
        """
        raise NotImplementedError("Implement your position sizing logic here.")


class FixedFractional(PositionSizer):
    """Default fallback sizer — risks a fixed fraction of balance per trade."""

    def __init__(self, fraction: float = 0.1):
        self.fraction = fraction

    def __call__(self, signal, portfolio, price, **kwargs) -> float:
        usdt = portfolio.balance * self.fraction
        return usdt / price


class Broker:
    """
    Simulates order execution with realistic market friction.

    Handles:
        - Taker fees (default: 0.1% — Bybit standard)
        - Slippage model: fixed bps or volatility-scaled
        - Signal → action routing (open long, open short, close, hold)
        - Spot mode: no shorting
        - Futures mode: long + short

    The broker is the single point of contact between the env loop
    and the portfolio. The env calls broker.execute(signal, price, ...).
    """

    def __init__(
        self,
        portfolio: Portfolio,
        position_sizer: PositionSizer,
        fee_rate: float = 0.001,        # 0.1% taker fee
        slippage_bps: float = 5.0,      # 5 bps fixed slippage
        slippage_mode: str = "fixed",   # "fixed" | "volatility"
    ):
        self.portfolio       = portfolio
        self.position_sizer  = position_sizer
        self.fee_rate        = fee_rate
        self.slippage_bps    = slippage_bps
        self.slippage_mode   = slippage_mode

    def execute(
        self,
        signal: str,
        price: float,
        timestamp,
        confidence: Optional[float] = None,
        volatility: Optional[float] = None,
    ) -> Optional[dict]:
        """
        Process a model signal and execute the appropriate order.

        Returns a dict describing the action taken, or None if HOLD / skipped.
        """
        port   = self.portfolio
        action = self._resolve_action(signal, port)

        if action == "hold":
            return None

        fill_price = self._apply_slippage(price, action, volatility)

        if action == "close":
            trade = port.close_position(
                price=fill_price,
                timestamp=timestamp,
                signal=signal,
                fee_rate=self.fee_rate,
            )
            if trade:
                return {
                    "action":      "close",
                    "fill_price":  fill_price,
                    "net_pnl":     trade.net_pnl,
                    "fees":        trade.fees,
                }
            return None

        # open new position
        side = "long" if signal == Signal.BUY else "short"
        qty  = self.position_sizer(
            signal=signal,
            portfolio=port,
            price=fill_price,
            confidence=confidence,
            volatility=volatility,
        )

        if qty <= 0:
            logger.debug("Sizer returned 0 quantity — skipping.")
            return None

        success = port.open_position(
            side=side,
            quantity=qty,
            price=fill_price,
            timestamp=timestamp,
            signal=signal,
            fee_rate=self.fee_rate,
        )
        if success:
            return {
                "action":     "open",
                "side":       side,
                "quantity":   qty,
                "fill_price": fill_price,
            }
        return None

    def _resolve_action(self, signal: str, port: Portfolio) -> str:
        """
        Map signal + current position state → concrete action.

        Logic:
            No position:
                BUY  → open long
                SELL → open short (futures) | skip (spot)
                HOLD → hold

            Long open:
                BUY  → hold (already long)
                SELL → close long, then open short (futures) | just close (spot)
                HOLD → hold

            Short open:
                SELL → hold (already short)
                BUY  → close short, then open long
                HOLD → hold
        """
        pos = port.position

        if pos is None:
            if signal == Signal.BUY:
                return "open_long"
            if signal == Signal.SELL:
                return "open_short" if port.market == "futures" else "hold"
            return "hold"

        if pos.side == "long":
            if signal == Signal.SELL:
                return "close"   # close long (broker will then let next tick open short)
            return "hold"

        if pos.side == "short":
            if signal == Signal.BUY:
                return "close"   # close short
            return "hold"

        return "hold"

    def _apply_slippage(self, price: float, action: str, volatility: Optional[float]) -> float:
        """
        Add realistic slippage to the fill price.
        Buys fill slightly higher, sells fill slightly lower.
        """
        if self.slippage_mode == "volatility" and volatility:
            bps = self.slippage_bps * (1 + volatility * 10)
        else:
            bps = self.slippage_bps

        slip = price * (bps / 10_000)

        if action in ("open_long",):
            return price + slip
        if action in ("open_short", "close"):
            return price - slip
        return price
