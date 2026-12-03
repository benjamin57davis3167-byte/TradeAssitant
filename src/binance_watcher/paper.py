"""Live paper trading: the backtest rules applied to the watcher's closed bars, with virtual money.

Never sends orders anywhere. State (virtual equity, open position, trade history) is kept in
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


class PaperTrader:
    def __init__(self, cfg: dict, data_dir: Path, state_file: str = "paper.json"):
        pc = cfg["paper"]
        self.name = pc["strategy"]
        self.params = cfg["strategies"][self.name]
        self.ind_cfg = cfg["indicators"]
        self.market = Market.from_cfg(pc["market"], cfg)
        self.risk_pct = float(pc["risk_pct"])
        self.sig = pc.get("signal_interval", "4h")   # timeframe the strategy reads ("*_4h" columns)
        self.sig_ms = INTERVAL_MS[self.sig]
        self.path = data_dir / state_file
        self.needs_sentiment = uses_sentiment(self.params)
        if self.path.exists():
            s = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            s = {"start_equity": float(pc["equity"]), "equity": float(pc["equity"]),
                 "position": None, "trades": [], "last_bar": None}
        self.state = s
        self.pos = Position(**s["position"]) if s["position"] else None

    # -- persistence -------------------------------------------------------------------------
    def save(self) -> None:
        self.state["position"] = self.pos.to_dict() if self.pos else None
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    # -- main step ---------------------------------------------------------------------------
    def pending(self, df1h: pd.DataFrame, df4h: pd.DataFrame) -> bool:
        """True if update() would process a new bar now (lets the caller fetch sentiment only then)."""
        if df1h.empty or df4h.empty:
            return False
        last = int(df1h["close_time"].iloc[-1])
        done = self.state["last_bar"]
        if done is not None and last <= done:
            return False
        # A 1h bar that ends on a signal-bar boundary must be processed together with that
        # signal bar; the two stream messages arrive separately, so wait for the signal bar.
        return not ((last + 1) % self.sig_ms == 0 and int(df4h["close_time"].iloc[-1]) < last)

    def update(self, df1h: pd.DataFrame, df4h: pd.DataFrame, now_ms: int,
               fg: pd.DataFrame | None = None, funding: pd.DataFrame | None = None,
               allow_entries: bool = True) -> list[dict]:
        """Process every 1h bar closed since the last call. Returns events (opened / closed trades).

        fg / funding: recent sentiment history (see sentiment.py), needed only if the strategy
        params enable sentiment filters."""
        if not self.pending(df1h, df4h):
            return []
        last = int(df1h["close_time"].iloc[-1])
        done = self.state["last_bar"]
        frame = prepare(df1h, df4h, self.ind_cfg)
        if self.needs_sentiment:
            frame = attach(frame, fg, funding)
        if uses_events(self.params):
            frame = attach_events(frame)
        rows = frame.to_dict("records")
        start = len(rows) - 1 if done is None else next(
            (i for i, r in enumerate(rows) if r["close_time"] > done), len(rows))
        events = []
        for i in range(max(start, 1), len(rows)):
            cur = rows[i]
            fresh = allow_entries and i == len(rows) - 1 and now_ms - cur["close_time"] <= ENTRY_MAX_DELAY_MS
            self.pos, self.state["equity"], closed, opened = advance(
                self.pos, self.state["equity"], rows[i - 1], cur, self.name, self.params,
                self.ind_cfg, self.market, self.risk_pct, allow_entry=fresh)
            for t in closed:
                self.state["trades"].append(t)
                events.append(self._closed_event(t))
            if opened:
                events.append(self._opened_event(opened, cur))
        self.state["last_bar"] = last
        self.save()
        return events

    # -- reporting ---------------------------------------------------------------------------
    def summary(self) -> dict:
        t = self.state["trades"]
        eq, eq0 = self.state["equity"], self.state["start_equity"]
        out = {"strategy": self.name, "market": self.market.name, "risk_pct": self.risk_pct,
               "equity": round(eq, 2), "return_pct": round((eq / eq0 - 1) * 100, 2), "trades": len(t),
               "wins": sum(x["pnl"] > 0 for x in t)}
        if self.pos:
            out["position"] = {"side": self.pos.side, "entry": float(f"{self.pos.entry:.6g}"),
                               "stop": self.pos.stop, "qty": round(self.pos.qty, 6),
                               "opened": _ts(self.pos.opened_at)}
        return out

    def _opened_event(self, pos: Position, bar: dict) -> dict:
        notional = pos.qty * pos.entry
        fund = bar.get("funding_3d")
        return {"event": "OPEN", "time": _ts(pos.opened_at), "side": pos.side, "entry": float(f"{pos.entry:.6g}"),
                "funding_3d": None if fund is None or pd.isna(fund) else round(float(fund), 4),
                "stop": float(f"{pos.stop:.6g}"), "qty_btc": round(pos.qty, 6), "notional": round(notional, 2),
                "leverage": round(notional / self.state["equity"], 2),
                "risk_usdt": round(pos.risk_usdt, 2),
                "take_profit": None if math.isinf(pos.take_profit) else pos.take_profit,
                "reason": pos.reason, "equity": round(self.state["equity"], 2)}

    def _closed_event(self, t: dict) -> dict:
        return {"event": "CLOSE", "time": _ts(t["closed_at"]), "side": t["side"], "entry": t["entry"],
                "exit": t["exit"], "reason": t["reason"], "pnl": round(t["pnl"], 2), "r": t["r"],
                "fees": round(t["fees"], 2), "hours": t["hours"], "equity": round(self.state["equity"], 2)}


def format_event(e: dict) -> str:
    side = "MUA (long)" if e["side"] == "long" else "BÁN KHỐNG (short)"
    if e["event"] == "OPEN":
        return (f"📄 PAPER mở lệnh {side} BTC @ {e['entry']:,.2f}\n"
                f"Stop {e['stop']:,.2f} | {e['qty_btc']} BTC ≈ {e['notional']:,.0f} USDT "
                f"(đòn bẩy {e['leverage']}x) | rủi ro {e['risk_usdt']:,.2f} USDT\n"
                f"{e['reason']}\nVốn ảo {e['equity']:,.2f} USDT | {e['time']}")
    icon = "✅" if e["pnl"] > 0 else "❌"
    return (f"{icon} PAPER đóng lệnh {side} @ {e['exit']:,.2f} ({e['reason']})\n"
            f"Vào {e['entry']:,.2f} | lãi/lỗ {e['pnl']:+,.2f} USDT ({e['r']:+}R) | giữ {e['hours']:.0f} giờ\n"
            f"Vốn ảo {e['equity']:,.2f} USDT | {e['time']}")
