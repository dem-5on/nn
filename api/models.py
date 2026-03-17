import enum
from datetime import datetime, timezone
from sqlalchemy import Column, String, Integer, Float, DateTime, Enum, JSON, ForeignKey, Boolean
from sqlalchemy.orm import relationship
from api.database import Base

class RunStatus(str, enum.Enum):
    running = "running"
    completed = "completed"
    failed = "failed"

class TradeSide(str, enum.Enum):
    long = "long"
    short = "short"
    exit = "exit"

class Run(Base):
    __tablename__ = "runs"

    id = Column(String, primary_key=True, index=True)
    mode = Column(String, nullable=False) # 'backtest' | 'paper'
    status = Column(Enum(RunStatus), default=RunStatus.running, nullable=False)
    config = Column(JSON, nullable=False)
    error_message = Column(String, nullable=True)
    
    # Results (populated on completion or live tracking)
    report = Column(JSON, nullable=True)
    signal_stats = Column(JSON, nullable=True)
    monthly_returns = Column(JSON, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    trades = relationship("Trade", back_populates="run", cascade="all, delete-orphan")
    equity_ticks = relationship("EquityTick", back_populates="run", cascade="all, delete-orphan")
    ohlcv_data = relationship("OHLCV", back_populates="run", cascade="all, delete-orphan")

class Trade(Base):
    __tablename__ = "trades"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String, ForeignKey("runs.id"), nullable=False)
    trade_num = Column(Integer, nullable=False)
    timestamp = Column(String, nullable=False)
    side = Column(Enum(TradeSide), nullable=False)
    price = Column(Float, nullable=False)
    quantity = Column(Float, nullable=False)
    fee = Column(Float, nullable=False)
    pnl = Column(Float, nullable=True)
    return_pct = Column(Float, nullable=True)
    
    run = relationship("Run", back_populates="trades")

class EquityTick(Base):
    __tablename__ = "equity_ticks"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String, ForeignKey("runs.id"), nullable=False)
    timestamp = Column(String, nullable=False)
    equity = Column(Float, nullable=False)
    price = Column(Float, nullable=False)
    drawdown_pct = Column(Float, nullable=False)
    signal = Column(String, nullable=True)
    
    run = relationship("Run", back_populates="equity_ticks")

class OHLCV(Base):
    __tablename__ = "ohlcv"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String, ForeignKey("runs.id"), nullable=False)
    time = Column(Integer, nullable=False) # Unix timestamp
    open = Column(Float, nullable=False)
    high = Column(Float, nullable=False)
    low = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    
    run = relationship("Run", back_populates="ohlcv_data")
