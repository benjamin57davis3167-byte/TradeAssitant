"""Minimal Binance USDⓈ-M Futures REST client for the live executor.

Endpoints follow the official docs as read on 2026-12-04:
- orders:            POST /fapi/v1/order (MARKET only)
- conditional stops: POST/DELETE /fapi/v1/algoOrder, GET /fapi/v1/openAlgoOrders
  (since 2025-12-09 STOP_MARKET & co. are rejected on /fapi/v1/order with -4120)
- balance:           GET /fapi/v3/balance
- position:          GET /fapi/v3/positionRisk
- leverage / margin: POST /fapi/v1/leverage, POST /fapi/v1/marginType
- position mode:     GET /fapi/v1/positionSide/dual (this client requires One-way mode)
Signing: HMAC-SHA256 of the query string, header X-MBX-APIKEY, timestamp + recvWindow.

Secrets are never logged; error messages only carry Binance's code and message.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import time
from dataclasses import dataclass
from urllib.parse import urlencode

import httpx

LIVE_BASE = "https://fapi.binance.com"
TESTNET_BASE = "https://demo-fapi.binance.com"   # docs also mention testnet.binancefuture.com; configurable


class BinanceError(Exception):
    def __init__(self, status: int, code: int | None, msg: str):
        super().__init__(f"HTTP {status} code={code} {msg}")
        self.status, self.code, self.msg = status, code, msg


@dataclass
class SymbolRules:
    tick: float          # PRICE_FILTER tickSize
    step: float          # MARKET_LOT_SIZE (or LOT_SIZE) stepSize
    min_qty: float
    min_notional: float  # MIN_NOTIONAL notional

    @staticmethod
    def _decimals(x: float) -> int:
        """Decimal places of a filter increment, e.g. 0.001 -> 3, 0.10 -> 1, 1 -> 0."""
        t = f"{x:.12f}".rstrip("0")
        return len(t.split(".")[1]) if "." in t else 0

    def qty(self, q: float) -> float:
        """Round a quantity DOWN to the step (never trade more than intended)."""
        n = math.floor(q / self.step + 1e-9)
        return round(n * self.step, self._decimals(self.step))

    def price(self, p: float, side: str) -> float:
        """Round a stop price to the tick, away from the market by < 1 tick at most:
        a long's stop (sell) rounds down, a short's stop (buy) rounds up."""
        n = p / self.tick
        n = math.floor(n + 1e-9) if side == "long" else math.ceil(n - 1e-9)
        return round(n * self.tick, self._decimals(self.tick))


class BinanceFutures:
    def __init__(self, key: str, secret: str, base: str, client: httpx.AsyncClient, recv_window: int = 5000):
        if not key or not secret:
            raise ValueError("thiếu API key / secret")
        self._key, self._secret = key, secret.encode()
        self.base, self.client, self.recv_window = base.rstrip("/"), client, recv_window
        self._offset = 0

    # -- transport ---------------------------------------------------------------------------
    async def _public(self, path: str, params: dict | None = None):
        r = await self.client.get(self.base + path, params=params or {})
        return self._check(r)

    async def _signed(self, method: str, path: str, params: dict | None = None):
        p = {k: v for k, v in (params or {}).items() if v is not None}
        p["timestamp"] = int(time.time() * 1000) + self._offset
        p["recvWindow"] = self.recv_window
        q = urlencode(p)
        sig = hmac.new(self._secret, q.encode(), hashlib.sha256).hexdigest()
        r = await self.client.request(method, f"{self.base}{path}?{q}&signature={sig}",
                                      headers={"X-MBX-APIKEY": self._key})
        return self._check(r)

    @staticmethod
    def _check(r: httpx.Response):
        try:
            data = r.json()
        except ValueError:
            data = None
        if r.status_code >= 400 or (isinstance(data, dict) and isinstance(data.get("code"), int) and data["code"] < 0):
            code = data.get("code") if isinstance(data, dict) else None
            msg = data.get("msg", "") if isinstance(data, dict) else r.text[:200]
            raise BinanceError(r.status_code, code, msg)
        return data

    # -- setup -------------------------------------------------------------------------------
    async def sync_time(self) -> None:
        t = (await self._public("/fapi/v1/time"))["serverTime"]
        self._offset = int(t) - int(time.time() * 1000)

    async def rules(self, symbol: str) -> SymbolRules:
        info = await self._public("/fapi/v1/exchangeInfo")
        s = next(x for x in info["symbols"] if x["symbol"] == symbol)
        f = {x["filterType"]: x for x in s["filters"]}
        lot = f.get("MARKET_LOT_SIZE") or f["LOT_SIZE"]
        if float(lot.get("stepSize", 0)) <= 0:
            lot = f["LOT_SIZE"]
        return SymbolRules(tick=float(f["PRICE_FILTER"]["tickSize"]), step=float(lot["stepSize"]),
                           min_qty=float(lot["minQty"]),
                           min_notional=float(f.get("MIN_NOTIONAL", {}).get("notional", 0)))

    async def hedge_mode(self) -> bool:
        return bool((await self._signed("GET", "/fapi/v1/positionSide/dual"))["dualSidePosition"])

    async def set_leverage(self, symbol: str, leverage: int) -> None:
        await self._signed("POST", "/fapi/v1/leverage", {"symbol": symbol, "leverage": leverage})

    async def set_margin_type(self, symbol: str, margin_type: str) -> None:
        try:
            await self._signed("POST", "/fapi/v1/marginType", {"symbol": symbol, "marginType": margin_type})
        except BinanceError as e:
            if e.code != -4046:  # "No need to change margin type."
                raise

    # -- state -------------------------------------------------------------------------------
    async def usdt_balance(self) -> float:
        rows = await self._signed("GET", "/fapi/v3/balance")
        return float(next(r for r in rows if r["asset"] == "USDT")["balance"])

    async def position_amt(self, symbol: str) -> float:
        """Signed position size (One-way mode): >0 long, <0 short, 0 flat."""
        rows = await self._signed("GET", "/fapi/v3/positionRisk", {"symbol": symbol})
        return sum(float(r["positionAmt"]) for r in rows if r.get("symbol", symbol) == symbol)

    async def open_stops(self, symbol: str) -> list[dict]:
        rows = await self._signed("GET", "/fapi/v1/openAlgoOrders", {"symbol": symbol})
        return rows if isinstance(rows, list) else rows.get("orders", [])

    # -- actions -----------------------------------------------------------------------------
    async def market(self, symbol: str, side: str, qty: float, reduce_only: bool = False) -> dict:
        """side: BUY | SELL."""
        return await self._signed("POST", "/fapi/v1/order", {
            "symbol": symbol, "side": side, "type": "MARKET", "quantity": f"{qty:.12g}",
            "reduceOnly": "true" if reduce_only else None, "newOrderRespType": "RESULT"})

    async def place_stop(self, symbol: str, side: str, trigger: float) -> str:
        """Close-all STOP_MARKET via the Algo Service, triggered on mark price. Returns algoId."""
        r = await self._signed("POST", "/fapi/v1/algoOrder", {
            "algoType": "CONDITIONAL", "symbol": symbol, "side": side, "type": "STOP_MARKET",
            "triggerPrice": f"{trigger:.12g}", "closePosition": "true", "workingType": "MARK_PRICE",
            "priceProtect": "true"})
        return str(r["algoId"])

    async def cancel_stop(self, algo_id: str) -> None:
        try:
            await self._signed("DELETE", "/fapi/v1/algoOrder", {"algoId": algo_id})
        except BinanceError as e:
            if e.status != 400:  # already triggered / cancelled: nothing to do
                raise
