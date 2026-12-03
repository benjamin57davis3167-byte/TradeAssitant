import asyncio

import httpx

from binance_watcher import context
from binance_watcher.notify import format_context

FNG = {"data": [{"value": "13", "value_classification": "Extreme Fear"},
                {"value": "12", "value_classification": "Extreme Fear"}]}
PREMIUM = {"lastFundingRate": "0.00003716", "markPrice": "52925.3159", "nextFundingTime": 1796342400000}
OI_NOW = {"openInterest": "119144.660"}
OI_HIST = [{"sumOpenInterest": "104287.768"}, {"sumOpenInterest": "110000"}]


def test_parse_fear_greed():
    assert context.parse_fear_greed(FNG) == {"value": 13, "label": "Extreme Fear", "yesterday": 12}


def test_parse_funding_bias():
    f = context.parse_funding(PREMIUM)
    assert f["rate_pct"] == 0.0037 and f["bias"] == "trung tính" and f["mark_price"] == 52925.32
    assert context.parse_funding(dict(PREMIUM, lastFundingRate="0.0005"))["bias"].startswith("long rất đông")
    assert context.parse_funding(dict(PREMIUM, lastFundingRate="-0.0002"))["bias"].startswith("nghiêng short")


def test_parse_open_interest_change():
    oi = context.parse_open_interest(OI_NOW, OI_HIST)
    assert oi["btc"] == 119144.7
    assert oi["change_24h_pct"] == round((119144.66 - 104287.768) / 104287.768 * 100, 2)


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_fetch_context_one_source_down_keeps_others():
    def handler(req: httpx.Request):
        if "alternative.me" in req.url.host:
            return httpx.Response(503)
        if req.url.path.endswith("premiumIndex"):
            return httpx.Response(200, json=PREMIUM)
        if req.url.path.endswith("openInterest"):
            return httpx.Response(200, json=OI_NOW)
        return httpx.Response(200, json=OI_HIST)

    async def go():
        async with _client(handler) as c:
            return await context.fetch_context(c, "BTCUSDT")

    ctx = asyncio.run(go())
    assert ctx["fear_greed"] is None and ctx["errors"] == {"fear_greed": "HTTPStatusError"}
    assert ctx["funding"]["rate_pct"] == 0.0037
    assert ctx["open_interest"]["btc"] == 119144.7


def test_cache_keeps_last_good_value_when_source_fails():
    calls = {"n": 0}

    def handler(req: httpx.Request):
        if "alternative.me" in req.url.host:
            calls["n"] += 1
            return httpx.Response(200, json=FNG) if calls["n"] == 1 else httpx.Response(500)
        if req.url.path.endswith("premiumIndex"):
            return httpx.Response(200, json=PREMIUM)
        if req.url.path.endswith("openInterest"):
            return httpx.Response(200, json=OI_NOW)
        return httpx.Response(200, json=OI_HIST)

    async def go():
        async with _client(handler) as c:
            cache = context.ContextCache(c, "BTCUSDT", ttl=0)
            await cache.get()
            return await cache.get()

    ctx = asyncio.run(go())
    assert ctx["fear_greed"]["value"] == 13      # stale value kept
    assert "fear_greed" in ctx["errors"]          # but the failure is still reported


def test_format_context():
    ctx = {"fear_greed": {"value": 13, "label": "Extreme Fear"},
           "funding": {"rate_pct": 0.0037, "bias": "trung tính"},
           "open_interest": {"btc": 119144.7, "change_24h_pct": 14.25}}
    text = format_context(ctx)
    assert "Fear&Greed 13 (Extreme Fear)" in text and "+14.25% 24h" in text
    assert format_context(None) == ""
