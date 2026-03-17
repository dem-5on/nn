"""
FastAPI backend for BTC Trading Environment.
Exposes btc_env over REST + WebSocket for the React frontend.
"""
import os
import sys
import uuid
import asyncio
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Add the parent dir so btc_env imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.routers import runs, models, ws
from api.database import init_db

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing database...")
    await init_db()
    logger.info("BTC Trading Env backend starting up")
    yield
    logger.info("BTC Trading Env backend shutting down")


app = FastAPI(
    title="BTC Trading Environment API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routers
app.include_router(runs.router)
app.include_router(models.router)
app.include_router(ws.router)


@app.get("/health")
async def health():
    return {"status": "ok"}
