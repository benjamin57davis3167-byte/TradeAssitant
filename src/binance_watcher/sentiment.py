"""Historical sentiment data for backtests: Fear & Greed index and BTCUSDT perpetual funding.

Both are joined to the 1h frame without look-ahead:
- Fear & Greed is a daily value stamped at 00:00 UTC; we only use it from the *next* day
  (lag of one day) so a bar never sees a value that might have been published after it.
- Funding is known at its settlement time (every 8h); a bar sees the last settled rate and
  the average of the last 9 settlements (3 days).
"""

from __future__ import annotations

import asyncio
import logging

import httpx
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # not imported from the package: avoids a circular import

FNG_URL = "https://api.alternative.me/fng/"
FAPI = "https://fapi.binance.com"
DAY_MS = 86_400_000
log = logging.getLogger("watcher")


SENTIMENT_KEYS = ("fg_long_max", "fg_short_min", "fg_confirm", "funding_long_max", "funding_short_min")


def uses_sentiment(params: dict) -> bool:
    return any(params.get(k) not in (None, False) for k in SENTIMENT_KEYS)


async def fetch_fear_greed(client: httpx.AsyncClient, limit: int = 0) -> pd.DataFrame:
    r = await client.get(FNG_URL, params={"limit": limit, "format": "json"})
    r.raise_for_status()
    rows = [(int(d["timestamp"]) * 1000, int(d["value"])) for d in r.json()["data"]]
    df = pd.DataFrame(rows, columns=["ts", "fg"]).sort_values("ts").drop_duplicates("ts")
    df["ts"] = df["ts"] + DAY_MS  # usable from the following day only
    return df.reset_index(drop=True)


async def fetch_funding(client: httpx.AsyncClient, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    rows, cursor = [], start_ms
    while cursor < end_ms:
        r = await client.get(f"{FAPI}/fapi/v1/fundingRate",
                             params={"symbol": symbol, "startTime": cursor, "endTime": end_ms, "limit": 1000})
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows += [(int(b["fundingTime"]), float(b["fundingRate"]) * 100) for b in batch]
        cursor = int(batch[-1]["fundingTime"]) + 1
    df = pd.DataFrame(rows, columns=["ts", "funding"]).sort_values("ts").drop_duplicates("ts")
    df["funding_3d"] = df["funding"].rolling(9).mean()
    return df.reset_index(drop=True)


async def load(symbol: str, start_ms: int, end_ms: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(fear_greed, funding), cached under data/."""
    fg_path = ROOT / "data" / f"fng_{end_ms}.csv"
    fu_path = ROOT / "data" / f"funding_{symbol}_{start_ms}_{end_ms}.csv"
    async with httpx.AsyncClient(timeout=30) as client:
        if fg_path.exists():
            fg = pd.read_csv(fg_path)
        else:
            fg = await fetch_fear_greed(client)
            fg.to_csv(fg_path, index=False)
        if fu_path.exists():
            fu = pd.read_csv(fu_path)
        else:
            fu = await fetch_funding(client, symbol, start_ms, end_ms)
            fu.to_csv(fu_path, index=False)
    return fg, fu


def attach(frame: pd.DataFrame, fg: pd.DataFrame, fu: pd.DataFrame) -> pd.DataFrame:
    """Add fg, funding (% per 8h) and funding_3d columns as known at each bar's close."""
    out = frame.sort_values("close_time")
    if fg is None or fg.empty:
        fg = pd.DataFrame({"ts": pd.Series(dtype="int64"), "fg": pd.Series(dtype="float")})
    if fu is None or fu.empty:
        fu = pd.DataFrame({"ts": pd.Series(dtype="int64"), "funding": pd.Series(dtype="float"),
                           "funding_3d": pd.Series(dtype="float")})
    fg, fu = fg.astype({"ts": "int64"}), fu.astype({"ts": "int64"})
    out = pd.merge_asof(out, fg.rename(columns={"ts": "fg_ts"}), left_on="close_time",
                        right_on="fg_ts", direction="backward")
    out = pd.merge_asof(out, fu.rename(columns={"ts": "funding_ts"}), left_on="close_time",
                        right_on="funding_ts", direction="backward")
    return out.drop(columns=["fg_ts", "funding_ts"]).reset_index(drop=True)


async def fetch_recent(client: httpx.AsyncClient, symbol: str,
                       now_ms: int) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Live: last ~2 weeks of Fear & Greed and funding (enough for the 3-day average).
    A source that fails comes back as None (its filters then let trades through)."""
    fg = fu = None
    try:
        fg = await fetch_fear_greed(client, limit=15)
    except (httpx.HTTPError, KeyError, ValueError) as e:
        log.warning("Không lấy được Fear & Greed: %s", type(e).__name__)
    try:
        fu = await fetch_funding(client, symbol, now_ms - 15 * DAY_MS, now_ms)
    except (httpx.HTTPError, KeyError, ValueError) as e:
        log.warning("Không lấy được funding: %s", type(e).__name__)
    return fg, fu


def load_sync(symbol: str, start_ms: int, end_ms: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    return asyncio.run(load(symbol, start_ms, end_ms))
