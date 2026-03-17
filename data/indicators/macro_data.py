import requests
import pandas as pd


COINGECKO_GLOBAL_URL = "https://api.coingecko.com/api/v3/global"
COINGECKO_COINS_URL  = "https://api.coingecko.com/api/v3/coins/markets"

# Only the two stablecoins the guide references
STABLECOINS = {
    "tether":   "usdt",
    "usd-coin": "usdc",
}


def get_stablecoin_data() -> dict:
    """
    Fetch USDT and USDC supply and market cap from CoinGecko.
    Also computes combined stablecoin market cap.

    Returns a flat dict — pipeline-ready for merging into a DataFrame row.
    Returns empty dict on error.

    Note: CoinGecko free tier has a rate limit (~30 req/min).
    This function makes 1 request only.
    """
    try:
        params = {
            "vs_currency": "usd",
            "ids":         ",".join(STABLECOINS.keys()),
            "per_page":    10,
            "page":        1,
        }
        resp = requests.get(COINGECKO_COINS_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        result = {}
        total_marketcap = 0.0

        for coin in data:
            coin_id = coin["id"]
            if coin_id not in STABLECOINS:
                continue

            symbol = STABLECOINS[coin_id]           # "usdt" or "usdc"
            supply = float(coin.get("circulating_supply") or 0)
            mcap   = float(coin.get("market_cap") or 0)

            result[f"{symbol}_supply"]     = supply
            result[f"{symbol}_market_cap"] = mcap
            total_marketcap += mcap

        result["stablecoin_marketcap"] = total_marketcap
        return result

    except Exception as e:
        print(f"❌ Error fetching stablecoin data: {e}")
        return {}


def get_btc_dominance() -> dict:
    """
    Fetch BTC dominance and total crypto market cap from CoinGecko /global.

    Returns a flat dict. Returns empty dict on error.
    """
    try:
        resp = requests.get(COINGECKO_GLOBAL_URL, timeout=10)
        resp.raise_for_status()
        data = resp.json()["data"]

        return {
            "btc_dominance_pct":     float(data["market_cap_percentage"]["btc"]),
            "total_market_cap_usd":  float(data["total_market_cap"]["usd"]),
            "market_cap_change_24h": float(data["market_cap_change_percentage_24h_usd"]),
        }

    except Exception as e:
        print(f"❌ Error fetching BTC dominance: {e}")
        return {}


def get_crypto_macro() -> pd.DataFrame:
    """
    Combines stablecoin data and BTC dominance into a single-row DataFrame
    stamped with the current UTC time.

    This data is daily-resolution — forward-fill into hourly in align_features().

    Returns:
        pd.DataFrame: Single row, DatetimeIndex (UTC).
                      Columns: usdt_supply, usdt_market_cap, usdc_supply,
                               usdc_market_cap, stablecoin_marketcap,
                               btc_dominance_pct, total_market_cap_usd,
                               market_cap_change_24h
    """
    row = {}
    row.update(get_stablecoin_data())
    row.update(get_btc_dominance())

    if not row:
        return pd.DataFrame()

    df = pd.DataFrame([row], index=pd.DatetimeIndex(
        [pd.Timestamp.now(tz="UTC")], name="timestamp"
    ))

    return df


if __name__ == "__main__":
    print("── Stablecoin Data ──")
    print(get_stablecoin_data())

    print("\n── BTC Dominance ──")
    print(get_btc_dominance())

    print("\n── Combined ──")
    print(get_crypto_macro())