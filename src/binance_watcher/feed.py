"""Binance public market data: REST history + WebSocket kline stream."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pandas as pd
import websockets

COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time"]

INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000,
    "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000,
}


async def fetch_history(client: httpx.AsyncClient, base: str, symbol: str, interval: str,
                        limit: int) -> pd.DataFrame:
    """Closed klines only (the still-forming last bar is dropped)."""
    r = await client.get(f"{base}/api/v3/klines",
                         params={"symbol": symbol, "interval": interval, "limit": min(limit + 1, 1000)})
    r.raise_for_status()
    rows = [[k[0], k[1], k[2], k[3], k[4], k[5], k[6]] for k in r.json()]
    df = pd.DataFrame(rows, columns=COLUMNS)
    df[["open", "high", "low", "close", "volume"]] = df[["open", "high", "low", "close", "volume"]].astype(float)
    now_ms = pd.Timestamp.now(tz="UTC").value // 1_000_000
    return df[df["close_time"] < now_ms].reset_index(drop=True)


def kline_row(k: dict) -> dict:
    return {
        "open_time": k["t"], "open": float(k["o"]), "high": float(k["h"]), "low": float(k["l"]),
        "close": float(k["c"]), "volume": float(k["v"]), "close_time": k["T"],
    }


async def stream_closed_klines(ws_base: str, subs: dict[str, list[str]]) -> AsyncIterator[tuple[str, str, dict]]:
    """subs: {symbol: [intervals]}. Yield (symbol, interval, kline_row) for each kline that has
    just closed. Raises on disconnect."""
    streams = "/".join(f"{sym.lower()}@kline_{i}" for sym, ivs in subs.items() for i in ivs)
    url = f"{ws_base}/stream?streams={streams}"
    async with websockets.connect(url, ping_interval=None, max_size=2**20) as ws:
        async for raw in ws:
            msg = json.loads(raw)
            k = msg.get("data", {}).get("k")
            if k and k.get("x"):
                yield k["s"], k["i"], kline_row(k)
