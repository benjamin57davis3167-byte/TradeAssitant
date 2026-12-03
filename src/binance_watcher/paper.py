"""Live paper trading: the backtest rules applied to the watcher's closed bars, with virtual money.

Never sends orders anywhere. Several symbols share one virtual account (paper.symbols,
paper.max_open). State (virtual equity, open positions, trade history) is kept in
data/paper.json so a restart carries on where it stopped.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import pandas as pd

from .feed import INTERVAL_MS
from .events import attach_events, uses_events
from .sentiment import attach, uses_sentiment
from .strategy import prepare
from .trading import Market, Position, advance

log = logging.getLogger("watcher")
ENTRY_MAX_DELAY_MS = 10 * 60_000  # only enter on a bar that closed in the last 10 minutes


def _ts(ms: int) -> str:
    return pd.Timestamp(ms, unit="ms", tz="UTC").tz_convert("Asia/Ho_Chi_Minh").strftime("%Y-%m-%d %H:%M")


def variant_cfg(cfg: dict, v: dict) -> dict:
    """Config for a parallel paper book: [[paper.variants]] entry with optional signal_interval,
    risk_pct, equity, symbols, max_open and a `params` table merged into the strategy params."""
    import copy
    c = copy.deepcopy(cfg)
    for k in ("signal_interval", "risk_pct", "equity", "symbols", "max_open", "strategy"):
        if k in v:
            c["paper"][k] = v[k]
    name = c["paper"]["strategy"]
    c["strategies"][name] = {**c["strategies"][name], **v.get("params", {})}
    return c


def paper_books(cfg: dict, data_dir: Path) -> list["PaperTrader"]:
    """Main paper book (data/paper.json) plus one per [[paper.variants]] (data/paper_<name>.json)."""
    books = [PaperTrader(cfg, data_dir)]
    for v in cfg["paper"].get("variants", []):
        books.append(PaperTrader(variant_cfg(cfg, v), data_dir, state_file=f"paper_{v['name']}.json",
                                 label=v["name"]))
    return books


class PaperTrader:
    """Several symbols sharing one virtual account, processed on a common 1h clock in the same
    order as portfolio.simulate_portfolio (symbols in config order, at most `max_open` open)."""

    def __init__(self, cfg: dict, data_dir: Path, state_file: str = "paper.json", label: str = "chính"):
        pc = cfg["paper"]
        self.label = label
        self.name = pc["strategy"]
        self.params = cfg["strategies"][self.name]
        self.ind_cfg = cfg["indicators"]
        self.market = Market.from_cfg(pc["market"], cfg)
        self.risk_pct = float(pc["risk_pct"])
        self.symbols = list(pc.get("symbols") or [cfg.get("symbol", "BTCUSDT")])
        self.max_open = int(pc.get("max_open", len(self.symbols)))
        self.sig = pc.get("signal_interval", "4h")   # timeframe the strategy reads ("*_4h" columns)
        self.sig_ms = INTERVAL_MS[self.sig]
        self.path = data_dir / state_file
        self.needs_sentiment = uses_sentiment(self.params)
        if self.path.exists():
            s = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            s = {"start_equity": float(pc["equity"]), "equity": float(pc["equity"]),
                 "positions": {}, "trades": [], "last_bar": None}
        if "position" in s:  # single-symbol state from before multi-coin support
            old = s.pop("position")
            s["positions"] = {self.symbols[0]: old}
            for t in s["trades"]:
                t.setdefault("symbol", self.symbols[0])
        for sym in self.symbols:
            s["positions"].setdefault(sym, None)
        self.state = s
        self.pos: dict[str, Position | None] = {
            sym: Position(**d) if d else None for sym, d in s["positions"].items() if sym in self.symbols}
        for sym, d in s["positions"].items():
            if sym not in self.symbols and d:
                log.warning("PAPER: %s có vị thế nhưng không còn trong paper.symbols; bỏ qua", sym)

    # -- persistence -------------------------------------------------------------------------
    def save(self) -> None:
        for sym, p in self.pos.items():
            self.state["positions"][sym] = p.to_dict() if p else None
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    # -- main step ---------------------------------------------------------------------------
    def _clock_end(self, frames: dict) -> int | None:
        """Latest 1h close that every symbol has reached (the common clock), or None."""
        if any(sym not in frames or frames[sym][0].empty or frames[sym][1].empty for sym in self.symbols):
            return None
        return min(int(frames[sym][0]["close_time"].iloc[-1]) for sym in self.symbols)

    def pending(self, frames: dict) -> bool:
        """frames: {symbol: (df1h, df_signal)}. True if update() would process a new bar now."""
        last = self._clock_end(frames)
        if last is None:
            return False
        done = self.state["last_bar"]
        if done is not None and last <= done:
            return False
        # A 1h bar that ends on a signal-bar boundary must be processed together with that
        # signal bar; the stream messages arrive separately, so wait for every signal bar.
        if (last + 1) % self.sig_ms == 0:
            return all(int(frames[sym][1]["close_time"].iloc[-1]) >= last for sym in self.symbols)
        return True

    def update(self, frames: dict, now_ms: int, sentiment: dict | None = None,
               allow_entries: bool = True) -> list[dict]:
        """Process every common 1h bar closed since the last call. Returns events (opened / closed).

        frames: {symbol: (df1h, df_signal)}; sentiment: {symbol: (fear_greed, funding)} recent
        history (see sentiment.py), needed only if the strategy params enable sentiment filters."""
        if not self.pending(frames):
            return []
        last, done = self._clock_end(frames), self.state["last_bar"]
        rows, idx = {}, {}
        for sym in self.symbols:
            df1h, dfsig = frames[sym]
            frame = prepare(df1h[df1h["close_time"] <= last], dfsig, self.ind_cfg)
            if self.needs_sentiment:
                fg, fu = (sentiment or {}).get(sym, (None, None))
                frame = attach(frame, fg, fu)
            if uses_events(self.params):
                frame = attach_events(frame)
            rows[sym] = frame.to_dict("records")
            idx[sym] = {r["close_time"]: i for i, r in enumerate(rows[sym])}
        clock = [last] if done is None else sorted(
            {t for d in idx.values() for t in d if done < t <= last})
        events = []
        for t in clock:
            fresh = allow_entries and t == last and now_ms - t <= ENTRY_MAX_DELAY_MS
            for sym in self.symbols:
                i = idx[sym].get(t)
                if i is None or i == 0:
                    continue
                n_open = sum(p is not None for p in self.pos.values())
                allow = fresh and (self.pos[sym] is not None or n_open < self.max_open)
                cur = rows[sym][i]
                self.pos[sym], self.state["equity"], closed, opened = advance(
                    self.pos[sym], self.state["equity"], rows[sym][i - 1], cur, self.name, self.params,
                    self.ind_cfg, self.market, self.risk_pct, allow_entry=allow)
                for tr in closed:
                    tr["symbol"] = sym
                    self.state["trades"].append(tr)
                    events.append(self._closed_event(tr))
                if opened:
                    events.append(self._opened_event(sym, opened, cur))
        self.state["last_bar"] = last
        self.save()
        return events

    # -- reporting ---------------------------------------------------------------------------
    def summary(self) -> dict:
        t = self.state["trades"]
        eq, eq0 = self.state["equity"], self.state["start_equity"]
        out = {"book": self.label, "strategy": self.name, "market": self.market.name, "symbols": self.symbols,
               "signal_interval": self.sig, "lookback": self.params.get("lookback"),
               "dca": bool(self.params.get("dca_max")),
               "risk_pct": self.risk_pct, "equity": round(eq, 2), "return_pct": round((eq / eq0 - 1) * 100, 2),
               "trades": len(t), "wins": sum(x["pnl"] > 0 for x in t)}
        open_ = {sym: {"side": p.side, "entry": float(f"{p.entry:.6g}"), "stop": float(f"{p.stop:.6g}"),
                       "qty": round(p.qty, 6), "opened": _ts(p.opened_at)}
                 for sym, p in self.pos.items() if p}
        if open_:
            out["positions"] = open_
        return out

    def _opened_event(self, sym: str, pos: Position, bar: dict) -> dict:
        notional = pos.qty * pos.entry
        fund = bar.get("funding_3d")
        return {"event": "OPEN", "book": self.label, "symbol": sym, "time": _ts(pos.opened_at), "side": pos.side,
                "entry": float(f"{pos.entry:.6g}"),
                "funding_3d": None if fund is None or pd.isna(fund) else round(float(fund), 4),
                "stop": float(f"{pos.stop:.6g}"), "qty": round(pos.qty, 6), "notional": round(notional, 2),
                "leverage": round(notional / self.state["equity"], 2),
                "risk_usdt": round(pos.risk_usdt, 2),
                "take_profit": None if math.isinf(pos.take_profit) else pos.take_profit,
                "reason": pos.reason, "equity": round(self.state["equity"], 2)}

    def _closed_event(self, t: dict) -> dict:
        return {"event": "CLOSE", "book": self.label, "symbol": t["symbol"], "time": _ts(t["closed_at"]), "side": t["side"],
                "entry": t["entry"], "exit": t["exit"], "reason": t["reason"], "pnl": round(t["pnl"], 2),
                "r": t["r"], "fees": round(t["fees"], 2), "hours": t["hours"],
                "equity": round(self.state["equity"], 2)}


def format_event(e: dict) -> str:
    side = "MUA (long)" if e["side"] == "long" else "BÁN KHỐNG (short)"
    coin = e.get("symbol", "BTCUSDT").removesuffix("USDT")
    tag = "PAPER" if e.get("book", "chính") == "chính" else f"PAPER [{e['book']}]"
    if e["event"] == "OPEN":
        return (f"📄 {tag} mở lệnh {side} {coin} @ {e['entry']:,.2f}\n"
                f"Stop {e['stop']:,.2f} | {e['qty']} {coin} ≈ {e['notional']:,.0f} USDT "
                f"(đòn bẩy {e['leverage']}x) | rủi ro {e['risk_usdt']:,.2f} USDT\n"
                f"{e['reason']}\nVốn ảo {e['equity']:,.2f} USDT | {e['time']}")
    icon = "✅" if e["pnl"] > 0 else "❌"
    return (f"{icon} {tag} đóng lệnh {side} {coin} @ {e['exit']:,.2f} ({e['reason']})\n"
            f"Vào {e['entry']:,.2f} | lãi/lỗ {e['pnl']:+,.2f} USDT ({e['r']:+}R) | giữ {e['hours']:.0f} giờ\n"
            f"Vốn ảo {e['equity']:,.2f} USDT | {e['time']}")
