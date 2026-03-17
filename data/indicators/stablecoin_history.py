import requests
import pandas as pd


DEFILLAMA_BASE        = "https://stablecoins.llama.fi"
STABLECOINS_LIST_URL  = f"{DEFILLAMA_BASE}/stablecoins"
STABLECOIN_CHART_URL  = f"{DEFILLAMA_BASE}/stablecoin"       # + /{id}
TOTAL_MCAP_URL        = f"{DEFILLAMA_BASE}/stablecoincharts/all"

# Stablecoin names to look up — matched against DeFiLlama's 'symbol' field
TARGET_SYMBOLS = {"USDT", "USDC"}


def _get_stablecoin_ids() -> dict:
    """
    Fetch the DeFiLlama stablecoin registry and return a
    {symbol: id} map for the stablecoins we care about.
    IDs are not hardcoded — DeFiLlama may change them.
    """
    resp = requests.get(STABLECOINS_LIST_URL, timeout=30)
    resp.raise_for_status()
    coins = resp.json().get("peggedAssets", [])

    id_map = {}
    for coin in coins:
        symbol = coin.get("symbol", "").upper()
        if symbol in TARGET_SYMBOLS:
            id_map[symbol] = coin["id"]

    missing = TARGET_SYMBOLS - set(id_map.keys())
    if missing:
        print(f"⚠️  Could not find DeFiLlama IDs for: {missing}")

    return id_map


def _fetch_asset_history(symbol: str, asset_id: str, days_back: int) -> pd.Series:
    """
    Fetch historical circulating supply for a single stablecoin.
    Returns a pd.Series with DatetimeIndex named after the symbol.
    """
    resp = requests.get(f"{STABLECOIN_CHART_URL}/{asset_id}", timeout=30)
    resp.raise_for_status()
    data = resp.json()

    # DeFiLlama returns chainBalances and totalCirculating over time
    history = data.get("chainBalances", {})

    # Aggregate across all chains per date using totalCirculatingUSD
    tokens_by_date = data.get("tokens", [])

    if not tokens_by_date:
        print(f"⚠️  No historical tokens data for {symbol}")
        return pd.Series(dtype=float, name=f"{symbol.lower()}_supply")

    rows = []
    for entry in tokens_by_date:
        date_ts = pd.to_datetime(int(entry["date"]), unit="s", utc=True)
        # totalCirculatingUSD is a dict like {"peggedUSD": 80000000000}
        circulating = entry.get("circulating", {})
        value = sum(circulating.values()) if circulating else 0.0
        rows.append((date_ts, float(value)))

    series = pd.Series(
        {r[0]: r[1] for r in rows},
        name=f"{symbol.lower()}_supply"
    )
    series.index.name = "timestamp"

    # Filter to days_back
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days_back)
    return series[series.index >= cutoff]


def _fetch_total_mcap_history(days_back: int) -> pd.Series:
    """
    Fetch total stablecoin market cap history across all assets.
    """
    resp = requests.get(TOTAL_MCAP_URL, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    rows = []
    for entry in data:
        date_ts = pd.to_datetime(int(entry["date"]), unit="s", utc=True)
        mcap    = float(entry.get("totalCirculatingUSD", {}).get("peggedUSD", 0))
        rows.append((date_ts, mcap))

    series = pd.Series(
        {r[0]: r[1] for r in rows},
        name="stablecoin_marketcap"
    )
    series.index.name = "timestamp"

    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days_back)
    return series[series.index >= cutoff]


def get_stablecoin_history(days_back: int = 365) -> pd.DataFrame:
    """
    Fetch historical stablecoin supply data from DeFiLlama (free, no API key).

    Provides the signals from Guide Section 5:
        - usdt_supply         : USDT circulating supply in USD
        - usdc_supply         : USDC circulating supply in USD
        - stablecoin_marketcap: Total stablecoin market cap across all assets

    Data is daily resolution — forward-fill into hourly in align_features().

    Args:
        days_back (int): Number of days of history. DeFiLlama has data
                         going back to ~2019 for major stablecoins.

    Returns:
        pd.DataFrame: DatetimeIndex (UTC, daily), columns as above.
                      Returns empty DataFrame on error.
    """
    try:
        # Step 1: Resolve IDs (don't hardcode — they can change)
        id_map = _get_stablecoin_ids()
        if not id_map:
            print("❌ Could not resolve any stablecoin IDs from DeFiLlama")
            return pd.DataFrame()

        # Step 2: Fetch per-asset history
        series_list = []
        for symbol, asset_id in id_map.items():
            s = _fetch_asset_history(symbol, asset_id, days_back)
            if not s.empty:
                series_list.append(s)

        # Step 3: Fetch total stablecoin market cap
        total_mcap = _fetch_total_mcap_history(days_back)
        if not total_mcap.empty:
            series_list.append(total_mcap)

        if not series_list:
            return pd.DataFrame()

        # Step 4: Combine, sort, forward-fill any gaps
        df = pd.concat(series_list, axis=1)
        df.sort_index(inplace=True)
        df.ffill(inplace=True)

        return df

    except requests.RequestException as e:
        print(f"❌ HTTP error fetching stablecoin history: {e}")
        return pd.DataFrame()
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return pd.DataFrame()


if __name__ == "__main__":
    df = get_stablecoin_history(days_back=90)
    if not df.empty:
        print(df.tail(10))
        print(f"\nShape  : {df.shape}")
        print(f"Range  : {df.index[0]} → {df.index[-1]}")
        print(f"Columns: {df.columns.tolist()}")