import json
import asyncio
import logging
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from api.services.run_manager import run_manager

logger = logging.getLogger(__name__)

router = APIRouter()


@router.websocket("/ws/runs/{run_id}")
async def ws_run(websocket: WebSocket, run_id: str):
    await websocket.accept()
    logger.info(f"WebSocket connected for run {run_id}")

    state = await run_manager.get_run(run_id)
    if not state:
        await websocket.send_json({"type": "error", "message": "Run not found"})
        await websocket.close(code=1000)
        return

    last_length = 0

    try:
        while True:
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=1.0)
                data = json.loads(msg)
                if data.get('type') == 'stop':
                    await run_manager.stop_run(run_id)
                    state = await run_manager.get_run(run_id)
                    await websocket.send_json({
                        "type": "complete",
                        "report": state.get('report'),
                    })
                    break
                elif data.get('type') == 'ping':
                    await websocket.send_json({"type": "pong"})
            except asyncio.TimeoutError:
                pass

            equity = await run_manager.get_equity(run_id)
            curr_len = len(equity)
            if curr_len > last_length:
                last_length = curr_len
                latest = equity[-1]

                candles = await run_manager.get_ohlcv(run_id)
                latest_candle = candles[-1] if candles else None
                
                state = await run_manager.get_run(run_id)

                await websocket.send_json({
                    "type": "tick",
                    "step": curr_len,
                    "timestamp": latest.get('timestamp', ''),
                    "signal": latest.get('signal', 'HOLD'),
                    "price": latest.get('price', 0),
                    "equity": latest.get('equity', 0),
                    "position": None,
                    "candle": latest_candle
                })

            state = await run_manager.get_run(run_id)
            if not state:
                break
                
            if state.get('status') in ('completed', 'failed'):
                if state.get('status') == 'completed':
                    await websocket.send_json({
                        "type": "complete",
                        "report": state.get('report'),
                    })
                else:
                    await websocket.send_json({
                        "type": "error",
                        "message": state.get('error_message') or "Run failed",
                    })
                await websocket.close(code=1000)
                break

            await asyncio.sleep(0.5)

    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for run {run_id}")
    except Exception as e:
        logger.error(f"WebSocket error for run {run_id}: {e}")
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
