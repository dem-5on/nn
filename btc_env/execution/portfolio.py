import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)


@dataclass
class Position:
    side: str  # "long" or "short"
    quantity: float
    entry_price: float
    entry_time: str
    signal: str

    @property
    def value(self):
        return self.quantity * self.entry_price


@dataclass
class Trade:
    trade_num: int
    side: str
    entry_time: str
    exit_time: str
    entry_price: float
    exit_price: float
    quantity: float
    gross_pnl: float
    fees: float
    net_pnl: float
    holding_candles: int

    def to_dict(self):
        return {
            "trade_num": self.trade_num,
            "side": self.side,
            "entry_time": self.entry_time,
            "exit_time": self.exit_time,
            "entry_price": self.entry_price,
            "exit_price": self.exit_price,
            "quantity": self.quantity,
            "gross_pnl": self.gross_pnl,
            "fees": self.fees,
            "net_pnl": self.net_pnl,
            "holding_candles": self.holding_candles,
        }


class Portfolio:
    """
    Tracks balance, open positions, equity curve, and closed trades.
    """

    def __init__(self, initial_balance: float = 10000.0, market: str = "spot"):
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.market = market
        self.position: Optional[Position] = None

        self.trades: List[Dict] = []
        self.equity_curve: List[Dict] = []
        
        self._trade_counter = 0

    def open_position(self, side: str, quantity: float, price: float, timestamp: str, signal: str, fee_rate: float) -> bool:
        if self.position is not None:
            logger.warning(f"Cannot open {side} position: already holding {self.position.side}")
            return False

        cost = quantity * price
        fee = cost * fee_rate

        if cost + fee > self.balance and self.market == "spot":
            # Scale down to max possible
            quantity = self.balance / (price * (1 + fee_rate))
            cost = quantity * price
            fee = cost * fee_rate

        self.balance -= fee
        
        # Spot market deduces cost from balance. Futures uses margin (simplified here)
        if self.market == "spot":
            self.balance -= cost
        
        self.position = Position(
            side=side,
            quantity=quantity,
            entry_price=price,
            entry_time=timestamp,
            signal=signal
        )
        return True

    def close_position(self, price: float, timestamp: str, signal: str, fee_rate: float) -> Optional[Trade]:
        if self.position is None:
            return None

        pos = self.position
        exit_val = pos.quantity * price
        fee = exit_val * fee_rate

        # Calculate PnL
        if pos.side == "long":
            gross_pnl = exit_val - pos.value
        else:
            gross_pnl = pos.value - exit_val

        self.balance -= fee
        if self.market == "spot":
            self.balance += exit_val
        else:
            self.balance += gross_pnl

        self._trade_counter += 1
        
        # Approximate holding candles by diffing equity curve indices (hacky but works for demo)
        holding_candles = 0 # Can be calculated properly by Env

        trade = Trade(
            trade_num=self._trade_counter,
            side=pos.side,
            entry_time=pos.entry_time,
            exit_time=timestamp,
            entry_price=pos.entry_price,
            exit_price=price,
            quantity=pos.quantity,
            gross_pnl=gross_pnl,
            fees=fee + (pos.value * fee_rate), # entry + exit fees
            net_pnl=gross_pnl - (fee + (pos.value * fee_rate)),
            holding_candles=holding_candles,
        )
        
        self.trades.append(trade)
        self.position = None
        return trade

    def update_equity(self, timestamp: str, current_price: float):
        equity = self.balance
        if self.position is not None:
            if self.market == "spot":
                equity += self.position.quantity * current_price
            else:
                if self.position.side == "long":
                    equity += (current_price - self.position.entry_price) * self.position.quantity
                else:
                    equity += (self.position.entry_price - current_price) * self.position.quantity

        max_equity = max([p["equity"] for p in self.equity_curve] + [equity]) if self.equity_curve else equity
        drawdown_pct = min(0, (equity / max_equity - 1) * 100) if max_equity > 0 else 0

        self.equity_curve.append({
            "timestamp": timestamp,
            "equity": equity,
            "price": current_price,
            "drawdown_pct": drawdown_pct,
        })
        return equity
