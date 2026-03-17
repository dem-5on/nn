"""
REST endpoints for managing runs (backtest + paper trade).
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
from api.services.run_manager import run_manager

router = APIRouter()


class RunConfigRequest(BaseModel):
    mode: str = 'backtest'
    market: str = 'futures'
    symbol: str = 'BTCUSDT'
    interval: str = '60'
    window: int = 50
    initial_balance: float = 10000
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    data_source: Optional[str] = 'bybit'
    fill_mode: Optional[str] = 'next_open'
    model_id: Optional[str] = None
    model_name: str = ''
    model_class: Optional[str] = None
    sizer_type: str = 'fixed_fractional'
    base_fraction: float = 0.1
    vol_scale: Optional[bool] = False
    fee_rate: float = 0.001
    slippage_bps: float = 5
    slippage_mode: str = 'fixed'


@router.post("/runs/backtest")
async def start_backtest(config: RunConfigRequest):
    run_id = await run_manager.start_backtest(config.model_dump())
    return {"run_id": run_id}


@router.post("/runs/paper")
async def start_paper_trade(config: RunConfigRequest):
    run_id = await run_manager.start_paper_trade(config.model_dump())
    return {"run_id": run_id}


@router.get("/runs")
async def list_runs():
    return await run_manager.get_all_runs()


@router.get("/runs/{run_id}")
async def get_run(run_id: str):
    state = await run_manager.get_run(run_id)
    if not state:
        raise HTTPException(status_code=404, detail="Run not found")
    return {
        "id": state['id'],
        "config": state['config'],
        "status": state['status'],
        "report": state['report'],
        "error_message": state.get('error_message'),
    }


@router.get("/runs/{run_id}/trades")
async def get_trades(
    run_id: str,
    page: int = 1,
    per_page: int = 25,
    sort_by: str = 'trade_num',
    sort_dir: str = 'asc',
):
    return await run_manager.get_trades(run_id, page, per_page, sort_by, sort_dir)


@router.get("/runs/{run_id}/equity")
async def get_equity(run_id: str):
    return await run_manager.get_equity(run_id)


@router.get("/runs/{run_id}/signals")
async def get_signal_stats(run_id: str):
    return await run_manager.get_signal_stats(run_id)


@router.get("/runs/{run_id}/ohlcv")
async def get_ohlcv(run_id: str):
    data = await run_manager.get_ohlcv(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return data


@router.get("/runs/{run_id}/monthly")
async def get_monthly_returns(run_id: str):
    return await run_manager.get_monthly_returns(run_id)


@router.delete("/runs/{run_id}")
async def delete_run(run_id: str):
    deleted = await run_manager.delete_run(run_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"status": "deleted"}
