import time
import pandas as pd
from xchange import bybit_future, bybit_spot


def get_quarterly_symbols(base: str = "BTC") -> list[str]:
    """
    Find all active quarterly/delivery futures symbols for a given base asset.
    These are symbols with an expiry date, e.g. "BTC/USDT:USDT-20250328"

    Args:
        base (str): Base asset, e.g. "BTC"

    Returns:
        list[str]: List of quarterly futures symbols sorted by expiry
    """
    try:
        markets = bybit_future.load_markets()
        quarterly = [
            symbol for symbol, market in markets.items()
            if market.get("base") == base
            and market.get("type") == "future"        # delivery future, not perpetual
            and market.get("expiry") is not None
            and market.get("active", False)
        ]
        # Sort by expiry so nearest contract is first
        quarterly.sort(key=lambda s: markets[s]["expiry"])
        return quarterly

    except Exception as e:
        print(f"❌ Error loading markets: {e}")
        return []


def get_futures_basis(symbol_spot: str = "BTC/USDT",
                      base: str = "BTC",
                      interval: str = "1h",
                      days_back: int = 7) -> pd.DataFrame:
    """
    Calculate futures basis for the nearest quarterly contract.
    Basis = (futures_price - spot_price) / spot_price * 100

    A positive basis = futures trading at a premium (contango).
    A negative basis = futures trading at a discount (backwardation).

    Args:
        symbol_spot (str): Spot symbol, e.g. "BTC/USDT"
        base (str): Base asset to find quarterly contracts for
        interval (str): Candle timeframe, e.g. "1h"
        days_back (int): Number of days of history to fetch

    Returns:
        pd.DataFrame: Columns → futures_close, spot_close, basis_pct, futures_symbol
    """
    since_ms = int((time.time() - days_back * 24 * 60 * 60) * 1000)

    try:
        # Find nearest quarterly contract
        quarterly_symbols = get_quarterly_symbols(base)

        if not quarterly_symbols:
            print(f"⚠️  No active quarterly futures found for {base}")
            return pd.DataFrame()

        nearest_contract = quarterly_symbols[0]
        print(f"ℹ️  Using nearest contract: {nearest_contract}")

        # Fetch OHLCV for futures and spot
        futures_ohlcv = bybit_future.fetch_ohlcv(nearest_contract, interval, since=since_ms)
        spot_ohlcv    = bybit_spot.fetch_ohlcv(symbol_spot, interval, since=since_ms)

        # Build DataFrames
        df_futures = pd.DataFrame(futures_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df_futures = df_futures[["timestamp", "close"]].rename(columns={"close": "futures_close"})
        df_futures["timestamp"] = pd.to_datetime(df_futures["timestamp"], unit="ms")
        df_futures.set_index("timestamp", inplace=True)

        df_spot = pd.DataFrame(spot_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df_spot = df_spot[["timestamp", "close"]].rename(columns={"close": "spot_close"})
        df_spot["timestamp"] = pd.to_datetime(df_spot["timestamp"], unit="ms")
        df_spot.set_index("timestamp", inplace=True)

        # Align and calculate basis
        df = df_futures.join(df_spot, how="inner")
        df["basis_pct"]       = (df["futures_close"] - df["spot_close"]) / df["spot_close"] * 100
        df["futures_symbol"]  = nearest_contract  # useful context when merging later

        return df

    except Exception as e:
        print(f"❌ Error calculating futures basis: {e}")
        return pd.DataFrame()


if __name__ == "__main__":
    df = get_futures_basis()
    print(df.tail(10))