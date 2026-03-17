import asyncio
import json
import pandas as pd
from datetime import datetime
from websockets import connect

LIQUIDATION_LOG = "liquidations_raw.jsonl"

async def stream_liquidations(symbol: str = "BTCUSDT"):
    """
    Streams all liquidations from Bybit and appends to a local file.
    Run this as a background process to build up historical data.
    Topic: allLiquidation (new, full feed — not the deprecated one)
    """
    url = "wss://stream.bybit.com/v5/public/linear"

    async with connect(url, ping_interval=20, ping_timeout=10) as ws:
        await ws.send(json.dumps({
            "op": "subscribe",
            "args": [f"allLiquidation.{symbol}"]
        }))
        print(f"✅ Subscribed to allLiquidation.{symbol}")
        print(f"📡 Listening for liquidations... (this runs continuously, Ctrl+C to stop)")
        print(f"📁 Events are saved to {LIQUIDATION_LOG}\n")

        count = 0
        async for message in ws:
            data = json.loads(message)
            if data.get("topic", "").startswith("allLiquidation"):
                for event in data["data"]:
                    with open(LIQUIDATION_LOG, "a") as f:
                        f.write(json.dumps(event) + "\n")

                    count += 1
                    side = event.get("side", "?")
                    price = float(event.get("price", 0))
                    size = float(event.get("size", 0))
                    value = price * size
                    ts = datetime.fromtimestamp(int(event.get("updatedTime", 0)) / 1000).strftime("%H:%M:%S")
                    direction = "🔴 LONG LIQ" if side == "Sell" else "🟢 SHORT LIQ"
                    print(f"  {ts} │ {direction} │ ${value:,.0f} │ {size} BTC @ ${price:,.0f} │ total: {count}")

def load_liquidations(interval: str = "1h") -> pd.DataFrame:
    """Read stored liquidation events and resample into candles."""
    rows = []
    with open(LIQUIDATION_LOG) as f:
        for line in f:
            rows.append(json.loads(line))

    df_raw = pd.DataFrame(rows)
    df_raw["timestamp"] = pd.to_datetime(df_raw["updatedTime"], unit="ms")
    df_raw.set_index("timestamp", inplace=True)
    df_raw["value_usd"] = df_raw["size"].astype(float) * df_raw["price"].astype(float)

    long_liqs  = df_raw[df_raw["side"] == "Sell"]["value_usd"].resample(interval).sum()
    short_liqs = df_raw[df_raw["side"] == "Buy"]["value_usd"].resample(interval).sum()

    df = pd.DataFrame({
        "long_liquidations_usd":  long_liqs,
        "short_liquidations_usd": short_liqs,
    }).fillna(0)
    df["total_liquidations_usd"] = df["long_liquidations_usd"] + df["short_liquidations_usd"]
    return df

if __name__ == "__main__":
    asyncio.run(stream_liquidations())