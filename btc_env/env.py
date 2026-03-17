import logging
import datetime
from typing import Dict, Any

from btc_env.execution.portfolio import Portfolio
from btc_env.execution.broker import Broker, PositionSizer, FixedFractional
from btc_env.evaluation.metrics import Evaluator

logger = logging.getLogger(__name__)


class Environment:
    """
    Main environment loop for running backtests.
    """
    def __init__(self, model, feed, market, initial_balance, sizer, fee_rate, slippage_bps):
        self.model = model
        self.feed = feed
        self.market = market
        self.portfolio = Portfolio(initial_balance=initial_balance, market=market)
        self.broker = Broker(
            portfolio=self.portfolio,
            position_sizer=sizer,
            fee_rate=fee_rate,
            slippage_bps=slippage_bps
        )
        self.evaluator = Evaluator()

    def run(self, features, df, run_state=None) -> Dict[str, Any]:
        """
        Runs the simulation loop over features.
        """
        logger.info(f"Starting simulation with {len(features)} steps")
        self.model.reset()
        
        # Calculate signal stats
        signals_log = []

        # Extract timestamps aligning to the end of the feature windows
        window_size = len(df) - len(features) + 1
        timestamps = df.index[window_size - 1:]

        for i, state in enumerate(features):
            timestamp = timestamps[i]
            if run_state:
                run_state.current_step = i
                
            # Current price (close of current step)
            current_price = df.loc[timestamp, "close"]
            
            # Predict
            signal = self.model.predict(state)
            
            # Execute
            action = self.broker.execute(
                signal=signal,
                price=current_price,
                timestamp=str(timestamp),
                confidence=1.0, 
                volatility=None
            )
            
            signals_log.append(signal)

            # Update equity
            self.portfolio.update_equity(str(timestamp), current_price)

        report = self.evaluator.evaluate(self.portfolio, df["close"])
        return {
            "report": report.__dict__,
            "trades": self.portfolio.trades,
            "equity_curve": self.portfolio.equity_curve,
            "signals": signals_log
        }


def make_env(model, market="spot", initial_balance=10000.0, position_sizer=None, **kwargs):
    """
    Creates and wires the Environment. Returns (backtest_env, paper_env) mock for example_usage.
    """
    from btc_env.data.bybit_feed import BybitFeed
    
    feed = BybitFeed(symbol=kwargs.get("symbol", "BTCUSDT"), interval=kwargs.get("interval", "60"))
    sizer = position_sizer or FixedFractional(0.1)
    
    env = Environment(
        model=model,
        feed=feed,
        market=market,
        initial_balance=initial_balance,
        sizer=sizer,
        fee_rate=kwargs.get("fee_rate", 0.001),
        slippage_bps=kwargs.get("slippage_bps", 5.0)
    )
    
    # Just returning the same env twice for example usage mock
    return env, env
