"""Market context attached to signals: Fear & Greed, futures funding rate, open interest.

All sources are public and keyless. Each one fails independently: a failed source is
reported under "errors" and the others are still returned.
"""

from __future__ import annotations

import asyncio
import logging

import httpx
import pandas as pd

log = logging.getLogger("watcher")

FNG_URL = "https://api.alternative.me/fng/?limit=2"
FAPI = "https://fapi.binance.com"


def parse_fear_greed(payload: dict) -> dict:
    data = payload["data"]
    cur = data[0]
    out = {"value": int(cur["value"]), "label": cur["value_classification"]}
    if len(data) > 1:
        out["yesterday"] = int(data[1]["value"])
    return out


def parse_funding(payload: dict) -> dict:
    rate = float(payload["lastFundingRate"])
    if rate > 0.0003:
        bias = "long rất đông (funding cao)"
    elif rate > 0.0001:
        bias = "nghiêng long"
    elif rate < -0.0001:
        bias = "nghiêng short (funding âm)"
    else:
        bias = "trung tính"
    return {
        "rate_pct": round(rate * 100, 4),  # per 8h
        "bias": bias,
        "mark_price": round(float(payload["markPrice"]), 2),
        "next_funding": pd.Timestamp(payload["nextFundingTime"], unit="ms", tz="UTC").isoformat(),
    }


def parse_open_interest(current: dict, history: list[dict]) -> dict:
    now = float(current["openInterest"])
    out = {"btc": round(now, 1)}
    if history:
        first = float(history[0]["sumOpenInterest"])
        if first:
            out["change_24h_pct"] = round((now - first) / first * 100, 2)
    return out


async def _get(client: httpx.AsyncClient, url: str, **params):
    r = await client.get(url, params=params or None)
    r.raise_for_status()
    return r.json()


async def fetch_context(client: httpx.AsyncClient, symbol: str) -> dict:
    async def fng():
        return parse_fear_greed(await _get(client, FNG_URL))

    async def funding():
        return parse_funding(await _get(client, f"{FAPI}/fapi/v1/premiumIndex", symbol=symbol))

    async def oi():
        cur, hist = await asyncio.gather(
            _get(client, f"{FAPI}/fapi/v1/openInterest", symbol=symbol),
            _get(client, f"{FAPI}/futures/data/openInterestHist", symbol=symbol, period="1h", limit=25),
        )
        return parse_open_interest(cur, hist)

    names = ["fear_greed", "funding", "open_interest"]
    results = await asyncio.gather(fng(), funding(), oi(), return_exceptions=True)
    ctx: dict = {"fetched": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
    errors = {}
    for name, res in zip(names, results):
        if isinstance(res, Exception):
            errors[name] = type(res).__name__
            ctx[name] = None
        else:
            ctx[name] = res
    if errors:
        ctx["errors"] = errors
        log.warning("Không lấy được context: %s", errors)
    return ctx


class ContextCache:
    """Refreshes context at most every `ttl` seconds; keeps the last good value per source."""

    def __init__(self, client: httpx.AsyncClient, symbol: str, ttl: float = 300):
        self.client, self.symbol, self.ttl = client, symbol, ttl
        self.value: dict | None = None
        self._at = 0.0

    async def get(self) -> dict | None:
        loop = asyncio.get_running_loop()
        if self.value is None or loop.time() - self._at >= self.ttl:
            new = await fetch_context(self.client, self.symbol)
            if self.value:
                for k in ("fear_greed", "funding", "open_interest"):
                    if new.get(k) is None and self.value.get(k) is not None:
                        new[k] = self.value[k]  # stale but better than nothing
            self.value, self._at = new, loop.time()
        return self.value
