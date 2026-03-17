# BTC Trading Environment Backend

This is the FastAPI backend for the **BTC Trading Environment**, designed to run Neural Network-based models for Bitcoin trading. It exposes the `btc_env` custom reinforcement learning trading environment over REST and WebSockets, facilitating interaction with the frontend interface for backtesting analysis and live trading visualization.

## Prerequisites

- Python 3.10+
- PostgreSQL database
- Bybit API Credentials (Mainnet and/or Testnet)

## Setup & Installation

1. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Environment Variables:**

   Create a `.env` file in the root `backend/` directory with the following variables:

   ```env
   # Bybit Config
   BYBIT_API_KEY=your_bybit_api_key
   BYBIT_API_SECRET=your_bybit_api_secret
   BYBIT_TESTNET_API=your_testnet_api_key
   BYBIT_TESTNET_SECRET=your_testnet_secret
   BYBIT_TESTNET=true
   MARKET_TYPE=spot # or linear
   
   # Data Feeds
   KEYWORDS=keyword1,keyword2
   RSS_FEEDS=url1,url2
   
   # Database Info (for SQLAlchemy + Asyncpg)
   DATABASE_URL=postgresql+asyncpg://user:password@localhost/dbname
   ```

## Running the Application

### Development Server

Run the FastAPI API server natively using Uvicorn:

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### Docker

The server can be containerized and run locally via Docker:

```bash
# Build the Docker image
docker build -t btc-trading-backend .

# Run the container
docker run -p 8000:8000 --env-file .env btc-trading-backend
```

## Project Structure

- **`api/` (FastAPI Core)**:
  - `main.py`: The application entry point, lifecycle events, and API configuration.
  - `database.py`: Handles PostgreSQL connection management using asynchronous operations.
  - `routers/`
    - `runs.py`: Endpoints relating to executing and tracking trading algorithm runs.
    - `models.py`: Endpoints handling trading strategy models.
    - `ws.py`: WebSocket endpoint for streaming real-time OHLCV market chart data.

- **`btc_env/` (Trading Logic)**:
  - Houses the core reinforcement learning components defining state spaces, environment steps, order execution, and data polling (historically aligned and real-time).

- **`example_usage.py`**:
  - Provides a complete, independent script demonstrating how to define custom prediction models (e.g. Scikit-learn, PyTorch), specify custom position sizing, initialize the environment, and orchestrate backtests and live paper trading sessions outside of the REST API context.
