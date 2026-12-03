"""Signal outputs: stdout line, JSONL journal, latest state file, optional Telegram."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import httpx

from .signals import Signal

log = logging.getLogger("watcher")

ARROW = {"bull": "🟢", "bear": "🔴", "neutral": "⚪"}


def format_context(ctx: dict | None) -> str:
    if not ctx:
        return ""
    parts = []
    if fg := ctx.get("fear_greed"):
        parts.append(f"Fear&Greed {fg['value']} ({fg['label']})")
    if fu := ctx.get("funding"):
        parts.append(f"Funding {fu['rate_pct']}%/8h – {fu['bias']}")
    if oi := ctx.get("open_interest"):
        chg = oi.get("change_24h_pct")
        parts.append(f"OI {oi['btc']:,} BTC" + (f" ({chg:+}% 24h)" if chg is not None else ""))
    return " | ".join(parts)


def format_text(s: Signal) -> str:
    ctx = format_context(s.context)
    return (f"{ARROW.get(s.direction, '')} {s.symbol} {s.interval} {s.type}\n"
            f"{s.detail}\n"
            f"Giá {s.close:,.2f} | RSI {s.rsi} | ATR {s.atr} | xu hướng (giá so với EMA dài): {s.trend}\n"
            + (f"{ctx}\n" if ctx else "")
            + s.time)


class Notifier:
    def __init__(self, data_dir: Path, telegram: bool, client: httpx.AsyncClient):
        self.journal = data_dir / "signals.jsonl"
        self.state = data_dir / "state.json"
        self.client = client
        self.tg_token = os.getenv("TELEGRAM_BOT_TOKEN") if telegram else None
        self.tg_chat = os.getenv("TELEGRAM_CHAT_ID") if telegram else None
        if telegram and not (self.tg_token and self.tg_chat):
            log.warning("telegram=true nhưng thiếu TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID trong .env — bỏ qua Telegram")

    async def emit(self, s: Signal) -> None:
        line = json.dumps(s.to_dict(), ensure_ascii=False)
        print(f"SIGNAL {line}", flush=True)
        with self.journal.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        await self.telegram(format_text(s))

    async def emit_paper(self, event: dict, text: str) -> None:
        print("PAPER " + json.dumps(event, ensure_ascii=False), flush=True)
        await self.telegram(text)

    async def telegram(self, text: str) -> None:
        if not (self.tg_token and self.tg_chat):
            return
        try:
            r = await self.client.post(
                f"https://api.telegram.org/bot{self.tg_token}/sendMessage",
                json={"chat_id": self.tg_chat, "text": text},
            )
            r.raise_for_status()
        except httpx.HTTPError as e:
            # Never log the URL: it contains the bot token.
            log.error("Gửi Telegram thất bại: %s", type(e).__name__)

    def write_state(self, snapshot: dict) -> None:
        tmp = self.state.with_suffix(".tmp")
        tmp.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.state)
