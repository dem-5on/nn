import numpy as np
import pandas as pd
from typing import Optional
from dataclasses import dataclass


@dataclass
class EvalReport:
    # Returns
    total_return_pct:       float
    annualized_return_pct:  float

    # Risk
    sharpe_ratio:           float
    sortino_ratio:          float
    max_drawdown_pct:       float
    max_drawdown_duration:  int     # candles

    # Trading
    n_trades:               int
    win_rate_pct:           float
    avg_win_usdt:           float
    avg_loss_usdt:          float
    profit_factor:          float
    avg_holding_candles:    float

    # Directional accuracy
    directional_accuracy_pct: float   # did the signal match actual price direction?

    # vs buy-and-hold
    buy_hold_return_pct:    float
    alpha_pct:              float

    def __str__(self):
        lines = [
            "=" * 46,
            f"  BTC Trading Environment — Eval Report",
            "=" * 46,
            f"  Total return        : {self.total_return_pct:+.2f}%",
            f"  Annualized return   : {self.annualized_return_pct:+.2f}%",
            f"  Buy & hold return   : {self.buy_hold_return_pct:+.2f}%",
            f"  Alpha               : {self.alpha_pct:+.2f}%",
            "  ---",
            f"  Sharpe ratio        : {self.sharpe_ratio:.3f}",
            f"  Sortino ratio       : {self.sortino_ratio:.3f}",
            f"  Max drawdown        : {self.max_drawdown_pct:.2f}%",
            f"  Max DD duration     : {self.max_drawdown_duration} candles",
            "  ---",
            f"  Trades              : {self.n_trades}",
            f"  Win rate            : {self.win_rate_pct:.1f}%",
            f"  Avg win             : +{self.avg_win_usdt:.2f} USDT",
            f"  Avg loss            : {self.avg_loss_usdt:.2f} USDT",
            f"  Profit factor       : {self.profit_factor:.2f}",
            f"  Avg holding period  : {self.avg_holding_candles:.1f} candles",
            "  ---",
            f"  Directional acc.    : {self.directional_accuracy_pct:.1f}%",
            "=" * 46,
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class Evaluator:
    """
    Computes all performance metrics from a completed portfolio.

    Usage:
        evaluator = Evaluator(candles_per_year=8760)   # 1h candles
        report    = evaluator.evaluate(portfolio, price_series)
        print(report)
    """

    def __init__(self, candles_per_year: int = 8_760):
        self.candles_per_year = candles_per_year  # 8760 for 1h candles

    def evaluate(
        self,
        portfolio,          # Portfolio instance
        price_series: pd.Series,
        signals: Optional[list] = None,
    ) -> EvalReport:
        """
        Args:
            portfolio:    Portfolio after episode completion
            price_series: pd.Series of close prices (index = timestamps)
            signals:      optional list of (timestamp, signal, actual_direction) tuples
        """
        if portfolio.equity_curve and isinstance(portfolio.equity_curve[0], dict):
            equity = np.array([e["equity"] for e in portfolio.equity_curve])
        else:
            equity = np.array(portfolio.equity_curve)
        trades = portfolio.trades
        initial = portfolio.initial_balance

        # ------------------------------------------------------------------
        # Returns
        # ------------------------------------------------------------------
        total_ret = (equity[-1] / initial - 1) * 100
        n_candles = len(equity)
        ann_factor = self.candles_per_year / max(n_candles, 1)
        ann_ret    = ((1 + total_ret / 100) ** ann_factor - 1) * 100

        # ------------------------------------------------------------------
        # Sharpe & Sortino (on per-candle equity returns)
        # ------------------------------------------------------------------
        eq_returns = np.diff(equity) / equity[:-1]
        sharpe  = self._sharpe(eq_returns)
        sortino = self._sortino(eq_returns)

        # ------------------------------------------------------------------
        # Drawdown
        # ------------------------------------------------------------------
        max_dd, max_dd_dur = self._drawdown(equity)

        # ------------------------------------------------------------------
        # Trade stats
        # ------------------------------------------------------------------
        n_trades  = len(trades)
        wins      = [t for t in trades if t.net_pnl > 0]
        losses    = [t for t in trades if t.net_pnl <= 0]
        win_rate  = (len(wins) / n_trades * 100) if n_trades else 0.0
        avg_win   = np.mean([t.net_pnl for t in wins])  if wins   else 0.0
        avg_loss  = np.mean([t.net_pnl for t in losses]) if losses else 0.0

        gross_wins   = sum(t.net_pnl for t in wins)
        gross_losses = abs(sum(t.net_pnl for t in losses))
        profit_factor = (gross_wins / gross_losses) if gross_losses > 0 else float("inf")

        # Average holding period in candles
        avg_hold = self._avg_holding(trades, price_series)

        # ------------------------------------------------------------------
        # Directional accuracy
        # ------------------------------------------------------------------
        dir_acc = self._directional_accuracy(trades, price_series) if trades else 0.0

        # ------------------------------------------------------------------
        # Buy & hold benchmark
        # ------------------------------------------------------------------
        if len(price_series) >= 2:
            bh_ret = (price_series.iloc[-1] / price_series.iloc[0] - 1) * 100
        else:
            bh_ret = 0.0
        alpha = total_ret - bh_ret

        return EvalReport(
            total_return_pct       = round(total_ret, 4),
            annualized_return_pct  = round(ann_ret, 4),
            sharpe_ratio           = round(sharpe, 4),
            sortino_ratio          = round(sortino, 4),
            max_drawdown_pct       = round(max_dd, 4),
            max_drawdown_duration  = max_dd_dur,
            n_trades               = n_trades,
            win_rate_pct           = round(win_rate, 2),
            avg_win_usdt           = round(avg_win, 4),
            avg_loss_usdt          = round(avg_loss, 4),
            profit_factor          = round(profit_factor, 4),
            avg_holding_candles    = round(avg_hold, 2),
            directional_accuracy_pct = round(dir_acc, 2),
            buy_hold_return_pct    = round(bh_ret, 4),
            alpha_pct              = round(alpha, 4),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sharpe(self, returns: np.ndarray, rf: float = 0.0) -> float:
        excess = returns - rf / self.candles_per_year
        std    = np.std(excess)
        if std == 0:
            return 0.0
        return float(np.mean(excess) / std * np.sqrt(self.candles_per_year))

    def _sortino(self, returns: np.ndarray, rf: float = 0.0) -> float:
        excess   = returns - rf / self.candles_per_year
        downside = excess[excess < 0]
        if len(downside) == 0:
            return float("inf")
        down_std = np.std(downside)
        if down_std == 0:
            return 0.0
        return float(np.mean(excess) / down_std * np.sqrt(self.candles_per_year))

    def _drawdown(self, equity: np.ndarray) -> tuple[float, int]:
        peak      = np.maximum.accumulate(equity)
        drawdown  = (equity - peak) / peak * 100
        max_dd    = float(np.min(drawdown))

        # Duration: longest consecutive period underwater
        underwater = drawdown < 0
        max_dur, cur_dur = 0, 0
        for u in underwater:
            if u:
                cur_dur += 1
                max_dur = max(max_dur, cur_dur)
            else:
                cur_dur = 0

        return abs(max_dd), max_dur

    def _avg_holding(self, trades, price_series: pd.Series) -> float:
        if not trades or not hasattr(trades[0], "entry_time"):
            return 0.0
        durations = []
        idx = price_series.index
        for t in trades:
            try:
                i_in  = idx.get_indexer([t.entry_time], method="nearest")[0]
                i_out = idx.get_indexer([t.exit_time],  method="nearest")[0]
                durations.append(abs(i_out - i_in))
            except Exception:
                pass
        return float(np.mean(durations)) if durations else 0.0

    def _directional_accuracy(self, trades, price_series: pd.Series) -> float:
        correct = 0
        idx     = price_series.index
        for t in trades:
            try:
                i_in  = idx.get_indexer([t.entry_time], method="nearest")[0]
                i_out = idx.get_indexer([t.exit_time],  method="nearest")[0]
                if i_in < 0 or i_out < 0 or i_in == i_out:
                    continue
                actual_dir = np.sign(
                    price_series.iloc[i_out] - price_series.iloc[i_in]
                )
                predicted_dir = 1 if t.side == "long" else -1
                if actual_dir == predicted_dir:
                    correct += 1
            except Exception:
                pass
        return (correct / len(trades) * 100) if trades else 0.0
