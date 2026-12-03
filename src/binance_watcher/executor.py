"""Live executor: mirrors the strategy engine's positions (one per symbol) onto a Binance USDⓈ-M futures account.

Design
- Decisions come from a PaperTrader engine (same rules as the backtest), with its own state
  file data/live_engine.json. Before each step, while flat, the engine's equity is set to the
  real account balance (capped by live.capital_usdt) so position sizes follow the real money.
- After every step the executor *reconciles* the exchange with the engine's target:
  open / add / reduce / close with MARKET orders, and keep exactly one close-all STOP_MARKET
  (Algo Service, mark price) at the engine's stop. The stop lives on the exchange, so the
  position stays protected even if this computer is off.
- If the exchange stop fills while the engine still holds the position, the executor does NOT
  re-open it; the engine closes on its next bar.
- Safety: off by default; testnet by default; real money needs live.testnet = false AND the
  environment variable LIVE_TRADING_CONFIRM=I_UNDERSTAND_REAL_MONEY; One-way mode required;
  max notional cap per position; drawdown kill switch (no new entries below peak * (1 - kill_drawdown_pct)).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from .exchange import BinanceError, BinanceFutures, SymbolRules, LIVE_BASE, TESTNET_BASE
from .paper import PaperTrader

log = logging.getLogger("watcher")
CONFIRM_VALUE = "I_UNDERSTAND_REAL_MONEY"


def credentials(live_cfg: dict) -> tuple[str, str, str]:
    """(key, secret, base_url) from the environment, refusing real money without the confirm flag."""
    if live_cfg.get("testnet", True):
        return (os.getenv("BINANCE_TESTNET_API_KEY", ""), os.getenv("BINANCE_TESTNET_API_SECRET", ""),
                live_cfg.get("testnet_base", TESTNET_BASE))
    if os.getenv("LIVE_TRADING_CONFIRM") != CONFIRM_VALUE:
        raise SystemExit("Từ chối chạy tiền thật: cần live.testnet = false VÀ biến môi trường "
                         f"LIVE_TRADING_CONFIRM={CONFIRM_VALUE} do chính bạn đặt.")
    return os.getenv("BINANCE_API_KEY", ""), os.getenv("BINANCE_API_SECRET", ""), LIVE_BASE


class LiveExecutor:
    def __init__(self, cfg: dict, data_dir: Path, ex: BinanceFutures):
        self.cfg, self.lc, self.ex = cfg, cfg["live"], ex
        self.engine = PaperTrader(cfg, data_dir, state_file="live_engine.json")
        self.symbols = self.engine.symbols
        self.path = data_dir / "live_exec.json"
        st = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        if "opened_for" in st:  # single-symbol state from before multi-coin support
            st["sym"] = {self.symbols[0]: {k: st.pop(k) for k in ("opened_for", "scale", "algo_id", "stop_sent")}}
        st.setdefault("peak", None)
        st.setdefault("halted", False)
        st.setdefault("sym", {})
        for s in self.symbols:
            st["sym"].setdefault(s, {"opened_for": None, "scale": 1.0, "algo_id": None, "stop_sent": None})
        self.st = st
        self.rules: dict[str, SymbolRules] = {}

    @property
    def sig(self) -> str:
        return self.engine.sig

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.st, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    async def setup(self) -> None:
        await self.ex.sync_time()
        if await self.ex.hedge_mode():
            raise SystemExit("Tài khoản futures đang ở Hedge Mode; bot cần One-way Mode.")
        for s in self.symbols:
            self.rules[s] = await self.ex.rules(s)
            await self.ex.set_margin_type(s, self.lc.get("margin_type", "CROSSED"))
            await self.ex.set_leverage(s, int(self.lc.get("leverage", 5)))

    # -- one step ----------------------------------------------------------------------------
    async def step(self, frames: dict, now_ms: int, sentiment: dict | None = None) -> list[dict]:
        """frames: {symbol: (df1h, df_signal)}; sentiment: {symbol: (fear_greed, funding)}."""
        if not self.engine.pending(frames):
            return []
        bal = await self.ex.usdt_balance()
        self.st["peak"] = max(self.st["peak"] or bal, bal)
        kill = self.lc.get("kill_drawdown_pct")
        if kill and bal < self.st["peak"] * (1 - kill / 100):
            if not self.st["halted"]:
                log.error("LIVE dừng vào lệnh mới: số dư %.2f < đỉnh %.2f × (1 - %s%%)", bal, self.st["peak"], kill)
            self.st["halted"] = True
        if all(p is None for p in self.engine.pos.values()):
            self.engine.state["equity"] = min(bal, float(self.lc.get("capital_usdt", bal)))
        self.engine.update(frames, now_ms, sentiment, allow_entries=not self.st["halted"])
        actions = []
        for s in self.symbols:
            actions += [{"symbol": s, **a} for a in await self.reconcile(s)]
        self.save()
        return actions

    # -- reconcile exchange to the engine ----------------------------------------------------
    async def reconcile(self, sym: str) -> list[dict]:
        r, st, acts = self.rules[sym], self.st["sym"][sym], []
        pos = self.engine.pos[sym]
        amt = await self.ex.position_amt(sym)
        if pos is None:
            if abs(amt) >= r.step:
                side = "SELL" if amt > 0 else "BUY"
                await self.ex.market(sym, side, r.qty(abs(amt)), reduce_only=True)
                acts.append({"action": "close", "side": side, "qty": r.qty(abs(amt))})
            await self._drop_stop(sym, acts)
            st["opened_for"] = None
            return acts

        sgn = 1 if pos.side == "long" else -1
        if st["opened_for"] != pos.opened_at:
            # new engine position
            if abs(amt) >= r.step:  # leftover from something else: flatten first
                await self.ex.market(sym, "SELL" if amt > 0 else "BUY", r.qty(abs(amt)), reduce_only=True)
                acts.append({"action": "flatten_leftover", "qty": r.qty(abs(amt))})
            want, price = pos.qty, pos.entry
            cap = self.lc.get("max_notional_usdt")
            if cap and want * price > cap:
                want = cap / price
            q = r.qty(want)
            if q < r.min_qty or q * price < r.min_notional:
                log.warning("LIVE bỏ lệnh %s: khối lượng %.6f dưới mức tối thiểu của sàn", sym, q)
                st["opened_for"] = pos.opened_at
                st["scale"] = 0.0
                return acts
            await self.ex.market(sym, "BUY" if sgn > 0 else "SELL", q)
            acts.append({"action": "open", "side": pos.side, "qty": q})
            st.update(opened_for=pos.opened_at, scale=q / pos.qty)
            amt = sgn * q
        else:
            if st["scale"] == 0.0:
                return acts               # skipped as too small; nothing on the exchange
            if abs(amt) < r.step:
                # the exchange stop already closed it: do not re-open, wait for the engine
                await self._drop_stop(sym, acts)
                return acts
            target = r.qty(pos.qty * st["scale"])
            diff = target - abs(amt)
            if diff >= r.step and target * pos.entry >= r.min_notional:
                await self.ex.market(sym, "BUY" if sgn > 0 else "SELL", r.qty(diff))
                acts.append({"action": "add", "qty": r.qty(diff)})
            elif -diff >= r.step:
                await self.ex.market(sym, "SELL" if sgn > 0 else "BUY", r.qty(-diff), reduce_only=True)
                acts.append({"action": "reduce", "qty": r.qty(-diff)})

        stop = r.price(pos.stop, pos.side)
        if st["algo_id"] is None or st["stop_sent"] is None or abs(stop - st["stop_sent"]) >= r.tick:
            old = st["algo_id"]
            new = await self.ex.place_stop(sym, "SELL" if sgn > 0 else "BUY", stop)  # new first: never unprotected
            st.update(algo_id=new, stop_sent=stop)
            acts.append({"action": "stop", "price": stop})
            if old:
                await self.ex.cancel_stop(old)
        return acts

    async def _drop_stop(self, sym: str, acts: list) -> None:
        st = self.st["sym"][sym]
        if st["algo_id"]:
            await self.ex.cancel_stop(st["algo_id"])
            acts.append({"action": "cancel_stop"})
        st.update(algo_id=None, stop_sent=None)


async def safe_step(execu: LiveExecutor, frames: dict, now_ms: int,
                    sentiment: dict | None) -> tuple[list[dict], str | None]:
    """Never let an exchange problem stop the watcher: returns (actions, error message)."""
    try:
        return await execu.step(frames, now_ms, sentiment), None
    except BinanceError as e:
        log.error("LIVE lỗi sàn: %s", e)
        return [], f"lỗi sàn: code={e.code} {e.msg}"
    except Exception as e:  # noqa: BLE001
        log.exception("LIVE lỗi")
        return [], f"{type(e).__name__}: {e}"
