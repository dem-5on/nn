"""
RunManager — bridges FastAPI ↔ btc_env, persisted via PostgreSQL + SQLAlchemy using asyncpg.
"""
import uuid
import threading
import logging
import time
import asyncio
import json
import websockets
from typing import Optional
from dataclasses import dataclass, field
import pandas as pd
import numpy as np

from sqlalchemy.future import select
from sqlalchemy.orm import selectinload
from sqlalchemy import desc

from api.database import AsyncSessionLocal
from api.models import Run, Trade, EquityTick, OHLCV, RunStatus

from btc_env import make_env, Signal, PositionSizer
from btc_env.execution.broker import FixedFractional
from btc_env.models.base_model import EMACrossoverModel

logger = logging.getLogger(__name__)


class RunManager:
    async def start_backtest(self, config: dict) -> str:
        run_id = str(uuid.uuid4())[:8]
        
        async with AsyncSessionLocal() as session:
            new_run = Run(
                id=run_id,
                mode='backtest',
                status=RunStatus.running,
                config=config
            )
            session.add(new_run)
            await session.commit()

        asyncio.create_task(self._async_run_backtest(run_id))
        logger.info(f"Started backtest run {run_id}")
        return run_id

    async def start_paper_trade(self, config: dict) -> str:
        run_id = str(uuid.uuid4())[:8]
        
        async with AsyncSessionLocal() as session:
            new_run = Run(
                id=run_id,
                mode='paper',
                status=RunStatus.running,
                config=config
            )
            session.add(new_run)
            await session.commit()

        asyncio.create_task(self._async_run_paper(run_id))
        logger.info(f"Started paper trade run {run_id}")
        return run_id

    async def get_run(self, run_id: str) -> Optional[dict]:
        async with AsyncSessionLocal() as session:
            result = await session.execute(select(Run).where(Run.id == run_id))
            run = result.scalar_one_or_none()
            if not run:
                return None
            return {
                "id": run.id,
                "config": run.config,
                "status": run.status.value,
                "report": run.report,
                "error_message": run.error_message,
                "mode": run.mode
            }

    async def get_all_runs(self) -> list[dict]:
        async with AsyncSessionLocal() as session:
            result = await session.execute(select(Run).order_by(desc(Run.created_at)))
            runs = result.scalars().all()
            
            summaries = []
            for state in runs:
                summary = {
                    'id': state.id,
                    'model_name': state.config.get('model_name', 'Unknown'),
                    'mode': state.mode,
                    'market': state.config.get('market', 'futures'),
                    'symbol': state.config.get('symbol', 'BTCUSDT'),
                    'interval': state.config.get('interval', '60'),
                    'date_range': f"{state.config.get('start_date', '-')} — {state.config.get('end_date', '-')}",
                    'status': state.status.value,
                }
                if state.report:
                    summary['total_return_pct'] = state.report.get('total_return_pct')
                    summary['sharpe_ratio'] = state.report.get('sharpe_ratio')
                    summary['max_drawdown_pct'] = state.report.get('max_drawdown_pct')
                    summary['win_rate_pct'] = state.report.get('win_rate_pct')
                    summary['n_trades'] = state.report.get('n_trades')
                summaries.append(summary)
            return summaries

    async def delete_run(self, run_id: str) -> bool:
        async with AsyncSessionLocal() as session:
            result = await session.execute(select(Run).where(Run.id == run_id))
            run = result.scalar_one_or_none()
            if not run:
                return False
            await session.delete(run)
            await session.commit()
            return True

    async def get_trades(self, run_id: str, page: int, per_page: int, sort_by: str, sort_dir: str) -> dict:
        async with AsyncSessionLocal() as session:
            # Query count
            count_res = await session.execute(select(Trade).where(Trade.run_id == run_id))
            trades_list = count_res.scalars().all()
            total = len(trades_list)
            
            if total == 0:
                return {'trades': [], 'total': 0}
            
            order_col = getattr(Trade, sort_by, Trade.trade_num)
            if sort_dir == 'desc':
                order_col = desc(order_col)
                
            result = await session.execute(
                select(Trade)
                .where(Trade.run_id == run_id)
                .order_by(order_col)
                .offset((page - 1) * per_page)
                .limit(per_page)
            )
            trades_page = result.scalars().all()
            
            def map_side(s):
                if hasattr(s, 'value'): return s.value
                return s

            return {
                'trades': [{
                    'run_id': t.run_id,
                    'trade_num': t.trade_num,
                    'timestamp': t.timestamp,
                    'side': map_side(t.side),
                    'price': t.price,
                    'quantity': t.quantity,
                    'fee': t.fee,
                    'pnl': t.pnl,
                    'return_pct': t.return_pct,
                } for t in trades_page],
                'total': total
            }

    async def get_equity(self, run_id: str) -> list[dict]:
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(EquityTick).where(EquityTick.run_id == run_id).order_by(EquityTick.timestamp)
            )
            ticks = result.scalars().all()
            return [{
                'timestamp': t.timestamp,
                'equity': t.equity,
                'price': t.price,
                'drawdown_pct': t.drawdown_pct,
                'signal': t.signal,
            } for t in ticks]

    async def get_signal_stats(self, run_id: str) -> list:
        async with AsyncSessionLocal() as session:
            result = await session.execute(select(Run).where(Run.id == run_id))
            run = result.scalar_one_or_none()
            if not run or not run.signal_stats:
                return []
            return run.signal_stats

    async def get_monthly_returns(self, run_id: str) -> list:
        async with AsyncSessionLocal() as session:
            result = await session.execute(select(Run).where(Run.id == run_id))
            run = result.scalar_one_or_none()
            if not run or not run.monthly_returns:
                return []
            return run.monthly_returns

    async def get_ohlcv(self, run_id: str) -> Optional[list[dict]]:
        async with AsyncSessionLocal() as session:
            # Check run exists
            result = await session.execute(select(Run).where(Run.id == run_id))
            if not result.scalar_one_or_none():
                return None
                
            result = await session.execute(
                select(OHLCV).where(OHLCV.run_id == run_id).order_by(OHLCV.time)
            )
            candles = result.scalars().all()
            return [{
                "time": c.time,
                "open": c.open,
                "high": c.high,
                "low": c.low,
                "close": c.close
            } for c in candles]

    async def stop_run(self, run_id: str) -> bool:
        async with AsyncSessionLocal() as session:
            result = await session.execute(select(Run).where(Run.id == run_id))
            run = result.scalar_one_or_none()
            if not run:
                return False
            if run.status == RunStatus.running:
                run.status = RunStatus.completed
            await session.commit()
            return True

    # ─── Internal run logic ──────────────────────────────────

    def _run_backtest(self, run_id: str):
        asyncio.run(self._async_run_backtest(run_id))

    async def _async_run_backtest(self, run_id: str):
        logger.info(f"Setting up backtest for {run_id}")
        
        async with AsyncSessionLocal() as session:
            result = await session.execute(select(Run).where(Run.id == run_id))
            run_obj = result.scalar_one_or_none()
            if not run_obj:
                return
            config = run_obj.config

        try:
            market = config.get('market', 'futures')
            symbol = config.get('symbol', 'BTCUSDT')
            interval = config.get('interval', '60')
            window = config.get('window', 50)
            initial_balance = config.get('initial_balance', 10000.0)
            fee_rate = config.get('fee_rate', 0.001)
            slippage_bps = config.get('slippage_bps', 5.0)
            base_fraction = config.get('base_fraction', 0.1)

            model = EMACrossoverModel()
            sizer = FixedFractional(base_fraction)

            backtest_env, _ = make_env(
                model=model,
                market=market,
                initial_balance=initial_balance,
                position_sizer=sizer,
                symbol=symbol,
                interval=interval,
                window=window,
                fee_rate=fee_rate,
                slippage_bps=slippage_bps,
            )

            # USE THE REAL TRAINING DATA PIPELINE
            start_date = config.get('start_date', '2024-01-01')
            end_date = config.get('end_date', '2024-12-31')

            logger.info(f"Building features via real pipeline for {run_id}")
            
            # Offload blocking CPU operations
            def run_blocking_ops():
                X_feat, y_tgt, f_cols = backtest_env.feed.build_backtest_features(
                    start=start_date,
                    end=end_date,
                    window=window,
                )
                df_hist = backtest_env.feed.fetch_historical(start=start_date, end=end_date)
                
                if X_feat.empty:
                    raise ValueError(f"No data from pipeline for {symbol} from {start_date} to {end_date}")

                arr = X_feat.values
                features = np.array([
                    arr[i - window: i]
                    for i in range(window, len(arr) + 1)
                ])  
                
                mock_state = {"status": "running", "current_step": 0}
                res = backtest_env.run(features, df_hist, run_state=mock_state)
                return X_feat, df_hist, res

            X, df, results = await asyncio.to_thread(run_blocking_ops)
            logger.info(f"Pipeline returned {X.shape[0]} samples with {X.shape[1]} features")

            # Format and save OHLCV records (now async since we are back in event loop)
            ohlcv_records = [
                OHLCV(
                    run_id=run_id,
                    time=int(ts.timestamp()),
                    open=float(row.open),
                    high=float(row.high),
                    low=float(row.low),
                    close=float(row.close)
                )
                for ts, row in df.iterrows()
            ]
            
            async with AsyncSessionLocal() as session:
                session.add_all(ohlcv_records)
                await session.commit()
                
            signals = results['signals']
            total = len(signals)
            buy_c = signals.count(Signal.BUY)
            sell_c = signals.count(Signal.SELL)
            hold_c = signals.count(Signal.HOLD)

            signal_stats = [
                {'signal': 'BUY', 'count': buy_c, 'pct': buy_c / max(1, total) * 100, 'accuracy_pct': 0.0},
                {'signal': 'SELL', 'count': sell_c, 'pct': sell_c / max(1, total) * 100, 'accuracy_pct': 0.0},
                {'signal': 'HOLD', 'count': hold_c, 'pct': hold_c / max(1, total) * 100, 'accuracy_pct': 0.0},
            ]

            async with AsyncSessionLocal() as session:
                result = await session.execute(select(Run).where(Run.id == run_id))
                run_obj = result.scalar_one()
                
                run_obj.report = results['report']
                run_obj.signal_stats = signal_stats
                run_obj.status = RunStatus.completed
                
                trades = results['trades']
                trade_records = []
                for t in trades:
                    td = t.to_dict() if hasattr(t, "to_dict") else t
                    trade_records.append(Trade(
                        run_id=run_id,
                        trade_num=td.get('trade_num', 0),
                        timestamp=td.get('timestamp', ''),
                        side=td.get('side', 'long'),
                        price=td.get('entry_price') or td.get('exit_price') or td.get('price', 0),
                        quantity=td.get('quantity', 0),
                        fee=td.get('fee', 0),
                        pnl=td.get('pnl'),
                        return_pct=td.get('return_pct')
                    ))
                
                equity_curve = results['equity_curve']
                equity_records = []
                for eq in equity_curve:
                    equity_records.append(EquityTick(
                        run_id=run_id,
                        timestamp=eq.get('timestamp'),
                        equity=eq.get('equity'),
                        price=eq.get('price'),
                        drawdown_pct=eq.get('drawdown_pct'),
                        signal=str(eq.get('signal')) if eq.get('signal') else None
                    ))
                
                session.add_all(trade_records)
                session.add_all(equity_records)
                await session.commit()
                
            logger.info(f"Backtest {run_id} completed successfully")

        except Exception as e:
            logger.exception(f"Backtest {run_id} failed: {e}")
            async with AsyncSessionLocal() as session:
                result = await session.execute(select(Run).where(Run.id == run_id))
                run_obj = result.scalar_one_or_none()
                if run_obj:
                    run_obj.status = RunStatus.failed
                    run_obj.error_message = str(e)
                    await session.commit()

    def _run_paper(self, run_id: str):
        asyncio.run(self._async_run_paper(run_id))

    async def _async_run_paper(self, run_id: str):
        logger.info(f"Setting up paper trade for {run_id} via WebSockets")
        
        async with AsyncSessionLocal() as session:
            result = await session.execute(select(Run).where(Run.id == run_id))
            run_obj = result.scalar_one_or_none()
            if not run_obj:
                return
            config = run_obj.config

        try:
            market = config.get('market', 'futures')
            symbol = config.get('symbol', 'BTCUSDT')
            interval = config.get('interval', '60')
            window = config.get('window', 50)
            initial_balance = config.get('initial_balance', 10000.0)
            fee_rate = config.get('fee_rate', 0.001)
            slippage_bps = config.get('slippage_bps', 5.0)
            base_fraction = config.get('base_fraction', 0.1)

            model = EMACrossoverModel()
            sizer = FixedFractional(base_fraction)

            paper_env, _ = make_env(
                model=model,
                market=market,
                initial_balance=initial_balance,
                position_sizer=sizer,
                symbol=symbol,
                interval=interval,
                window=window,
                fee_rate=fee_rate,
                slippage_bps=slippage_bps,
            )

            # Offload blocking setup
            def run_paper_setup():
                logger.info(f"Fetching recent OHLCV history for {run_id}")
                d = paper_env.feed.fetch_historical(start=None, end=None, max_candles=window*2)
                
                logger.info(f"Building initial live state via real pipeline for {run_id}")
                try:
                    l_state, f_cols = paper_env.feed.build_live_features(window=window)
                    logger.info(f"Initial live state: shape={l_state.shape}, features={len(f_cols)}")
                    l_sig = model.predict(l_state)
                    logger.info(f"Initial prediction: {l_sig}")
                except Exception as ex:
                    logger.warning(f"Initial pipeline fetch failed: {ex} — starting with HOLD")
                    l_state, f_cols = None, []
                    l_sig = Signal.HOLD
                return d, l_state, f_cols, l_sig
                
            df, live_state, feature_cols, last_signal = await asyncio.to_thread(run_paper_setup)
            
            ohlcv_records = [
                OHLCV(
                    run_id=run_id,
                    time=int(ts.timestamp()),
                    open=float(row.open),
                    high=float(row.high),
                    low=float(row.low),
                    close=float(row.close)
                )
                for ts, row in df.iterrows()
            ]
            async with AsyncSessionLocal() as session:
                session.add_all(ohlcv_records)
                await session.commit()
            
            last_ohlcv_time = int(df.index[-1].timestamp()) if not df.empty else 0

            ws_url = "wss://stream.bybit.com/v5/public/linear"
            if market == "spot":
                ws_url = "wss://stream.bybit.com/v5/public/spot"

            topic = f"kline.{interval}.{symbol}"
            last_equity_ts = 0

            async with websockets.connect(ws_url) as ws:
                logger.info(f"Connected to Bybit WebSockets for {symbol} {interval}m interval")
                subscribe_msg = {
                    "op": "subscribe",
                    "args": [topic]
                }
                await ws.send(json.dumps(subscribe_msg))

                step = 0
                run_status = RunStatus.running
                
                # Check run status occasionally to allow external stopping
                last_status_check = time.time()

                while run_status == RunStatus.running:
                    # Occasional status sync
                    curr_time = time.time()
                    if curr_time - last_status_check > 5.0:
                        async with AsyncSessionLocal() as session:
                            r_res = await session.execute(select(Run).where(Run.id == run_id))
                            r_obj = r_res.scalar_one_or_none()
                            if not r_obj or r_obj.status != RunStatus.running:
                                run_status = getattr(r_obj, 'status', RunStatus.failed)
                        last_status_check = curr_time
                        if run_status != RunStatus.running:
                            break

                    msg = await ws.recv()
                    data = json.loads(msg)

                    if 'topic' in data and data['topic'] == topic:
                        kline_data = data['data'][0]
                        current_price = float(kline_data['close'])
                        ts_now = pd.Timestamp.utcnow().isoformat()
                        kline_start = int(kline_data['start']) / 1000

                        async with AsyncSessionLocal() as session:
                            # ── 1. Update state.ohlcv_data candle for Charting ──
                            if kline_start == last_ohlcv_time:
                                # Update existing latest candle
                                c_res = await session.execute(
                                    select(OHLCV).where(OHLCV.run_id == run_id, OHLCV.time == kline_start)
                                )
                                c_obj = c_res.scalar_one_or_none()
                                if c_obj:
                                    c_obj.high = max(c_obj.high, float(kline_data['high']))
                                    c_obj.low = min(c_obj.low, float(kline_data['low']))
                                    c_obj.close = current_price
                                    # session.add(c_obj)
                            else:
                                # New candle
                                c_obj = OHLCV(
                                    run_id=run_id,
                                    time=int(kline_start),
                                    open=float(kline_data['open']),
                                    high=float(kline_data['high']),
                                    low=float(kline_data['low']),
                                    close=current_price
                                )
                                session.add(c_obj)
                                last_ohlcv_time = int(kline_start)

                            # ── 2. Update equity tracker efficiently ──
                            equity = paper_env.portfolio.balance
                            pos = paper_env.portfolio.position
                            if pos:
                                if paper_env.portfolio.market == "spot":
                                    equity += pos.quantity * current_price
                                elif pos.side == "long":
                                    equity += (current_price - pos.entry_price) * pos.quantity
                                else:
                                    equity += (pos.entry_price - current_price) * pos.quantity

                            drawdown_pct = min(0.0, (equity / initial_balance - 1) * 100)
                            
                            # Throttle equity curve pushes to ~1 per second
                            if curr_time - last_equity_ts >= 1.0:
                                eq_obj = EquityTick(
                                    run_id=run_id,
                                    timestamp=ts_now,
                                    equity=round(float(equity), 2),
                                    price=round(float(current_price), 2),
                                    drawdown_pct=round(float(drawdown_pct), 2),
                                    signal=str(last_signal) if last_signal else None
                                )
                                session.add(eq_obj)
                                last_equity_ts = curr_time

                            # ── 3. Check for newly closed candle for model prediction ──
                            if kline_data.get('confirm') == True:
                                logger.info(f"🕐 New 1h candle closed on WebSocket! (ts={kline_start})")
                                step += 1

                                try:
                                    live_state, feature_cols = paper_env.feed.build_live_features(
                                        window=window,
                                    )
                                    signal = model.predict(live_state)
                                    last_signal = signal
                                    logger.info(f"📊 Pipeline prediction: {signal} (state shape: {live_state.shape})")

                                    trade = paper_env.broker.execute(
                                        signal=signal,
                                        price=current_price,
                                        portfolio=paper_env.portfolio,
                                        timestamp=ts_now,
                                    )

                                    if trade:
                                        td = trade.to_dict() if hasattr(trade, "to_dict") else trade
                                        tr_obj = Trade(
                                            run_id=run_id,
                                            trade_num=td.get('trade_num', 0),
                                            timestamp=td.get('timestamp', ''),
                                            side=td.get('side', 'long'),
                                            price=td.get('entry_price') or td.get('exit_price') or td.get('price', 0),
                                            quantity=td.get('quantity', 0),
                                            fee=td.get('fee', 0),
                                            pnl=td.get('pnl'),
                                            return_pct=td.get('return_pct')
                                        )
                                        session.add(tr_obj)
                                        logger.info(f"✅ Trade executed: {signal}")

                                    # Let portfolio know about latest price
                                    paper_env.portfolio.update_equity(ts_now, current_price)

                                except Exception as pipeline_err:
                                    logger.error(f"Pipeline error on candle {kline_start}: {pipeline_err}")

                            await session.commit()

        except asyncio.CancelledError:
            logger.info(f"Paper trade {run_id} loop cancelled")
        except websockets.ConnectionClosed:
            logger.warning(f"WebSocket closed for {run_id}. Restarting could be implemented here.")
            async with AsyncSessionLocal() as session:
                r_res = await session.execute(select(Run).where(Run.id == run_id))
                r_obj = r_res.scalar_one_or_none()
                if r_obj:
                    r_obj.status = RunStatus.failed
                    r_obj.error_message = "WebSocket connection closed unexpectedly"
                    await session.commit()
        except Exception as e:
            logger.exception(f"Paper trade {run_id} failed: {e}")
            async with AsyncSessionLocal() as session:
                r_res = await session.execute(select(Run).where(Run.id == run_id))
                r_obj = r_res.scalar_one_or_none()
                if r_obj:
                    r_obj.status = RunStatus.failed
                    r_obj.error_message = str(e)
                    await session.commit()


run_manager = RunManager()
