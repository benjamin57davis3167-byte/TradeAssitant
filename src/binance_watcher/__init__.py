"""BTC real-time watcher: Binance public kline stream -> indicators -> signals.

stdout carries one event per line, meant to be watched by a person or by Claude:
  READY {...}      connected; snapshot of every interval
  SIGNAL {...}     a new signal on a just-closed bar
  PAPER {...}      paper trading (virtual money): a position was opened or closed
  LIVE {...}       live executor: orders sent to Binance Futures (testnet by default)
  RECONNECT ...    stream dropped; reconnecting after a delay
  ERROR ...        something failed (the watcher keeps going)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import tomllib
from pathlib import Path

import httpx
import pandas as pd
from dotenv import load_dotenv

from . import feed, indicators, signals
from .context import ContextCache
from .exchange import BinanceFutures
from .executor import LiveExecutor, credentials, safe_step
from .notify import Notifier
from .paper import PaperTrader, format_event
from .sentiment import fetch_recent

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("watcher")


def load_config(path: Path) -> dict:
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    unknown = [i for i in cfg["intervals"] if i not in feed.INTERVAL_MS]
    if unknown:
        raise SystemExit(f"Khung thời gian không hỗ trợ: {unknown}")
    return cfg


def snapshot_row(frame: pd.DataFrame) -> dict:
    cur = frame.iloc[-1]
    keys = ["close", "rsi", "ema_fast", "ema_slow", "ema_trend", "atr", "range_high", "range_low", "volume_z"]
    row = {k: (None if pd.isna(cur[k]) else round(float(cur[k]), 2)) for k in keys}
    row["bar_close_time"] = pd.Timestamp(cur["close_time"], unit="ms", tz="UTC").isoformat()
    row["trend"] = "unknown" if row["ema_trend"] is None else ("up" if row["close"] > row["ema_trend"] else "down")
    return row


def snapshot(cfg: dict, computed: dict[str, pd.DataFrame], context: dict | None = None,
             paper: "PaperTrader | None" = None) -> dict:
    snap = {
        "symbol": cfg["symbol"],
        "updated": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "intervals": {i: snapshot_row(f) for i, f in computed.items()},
        "context": context,
    }
    if paper:
        snap["paper"] = paper.summary()
    return snap


def now_ms() -> int:
    return pd.Timestamp.now(tz="UTC").value // 1_000_000


async def run_live(execu: "LiveExecutor | None", frames: dict, notifier: Notifier,
                   client: httpx.AsyncClient, symbol: str) -> None:
    if execu is None or not execu.engine.pending(frames["1h"], frames[execu.sig]):
        return
    fg = fu = None
    try:
        if execu.engine.needs_sentiment:
            fg, fu = await fetch_recent(client, symbol, now_ms())
    except Exception as e:  # sentiment is optional data; the engine handles None
        log.warning("LIVE: không lấy được funding/F&G: %r", e)
    actions, err = await safe_step(execu, frames, now_ms(), fg, fu)
    mode = "testnet" if execu.lc.get("testnet", True) else "THẬT"
    if actions or err:
        line = {"mode": mode, "actions": actions, "error": err, "engine": execu.engine.summary()}
        print("LIVE " + json.dumps(line, ensure_ascii=False), flush=True)
        text = f"[LIVE {mode}] " + ("; ".join(
            " ".join(f"{k}={v}" for k, v in a.items()) for a in actions) or "") + (f" LỖI: {err}" if err else "")
        await notifier.telegram(text)


async def run_paper(paper: "PaperTrader | None", frames: dict, notifier: Notifier,
                    client: httpx.AsyncClient, symbol: str) -> None:
    if paper is None or not paper.pending(frames["1h"], frames[paper.sig]):
        return
    try:
        fg = fu = None
        if paper.needs_sentiment:
            fg, fu = await fetch_recent(client, symbol, now_ms())
        for e in paper.update(frames["1h"], frames[paper.sig], now_ms(), fg, fu):
            await notifier.emit_paper(e, format_event(e))
    except Exception as e:  # a paper-trading bug must not stop the watcher
        print(f"ERROR paper: {type(e).__name__}: {e}", flush=True)
        log.exception("Paper trading lỗi")


def merge_bar(df: pd.DataFrame, row: dict, keep: int) -> pd.DataFrame:
    if len(df) and row["open_time"] <= df["open_time"].iloc[-1]:
        df = df[df["open_time"] != row["open_time"]]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True).sort_values("open_time")
    return df.tail(keep).reset_index(drop=True)


async def load_all(client: httpx.AsyncClient, cfg: dict) -> dict[str, pd.DataFrame]:
    frames = {}
    for i in cfg["intervals"]:
        frames[i] = await feed.fetch_history(client, cfg["rest_base"], cfg["symbol"], i, cfg["history_bars"])
    return frames


async def run(cfg: dict) -> None:
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    ind_cfg, sym = cfg["indicators"], cfg["symbol"]
    cooldown = signals.Cooldown(cfg["alerts"]["cooldown_bars"])
    backoff = 1
    async with httpx.AsyncClient(timeout=15) as client:
        notifier = Notifier(data_dir, cfg["alerts"].get("telegram", False), client)
        ctx_cache = ContextCache(client, sym)
        paper = None
        if cfg.get("paper", {}).get("enabled"):
            paper = PaperTrader(cfg, data_dir)
            if not {"1h", paper.sig} <= set(cfg["intervals"]):
                raise SystemExit(f"Paper trading cần intervals có cả \"1h\" và \"{paper.sig}\"")
            log.info("Paper trading BẬT: %s", paper.summary())
        execu = None
        lc = cfg.get("live", {})
        if lc.get("enabled"):
            key, secret, base = credentials(lc)
            if not key or not secret:
                raise SystemExit("[live] enabled nhưng thiếu API key/secret trong .env")
            execu = LiveExecutor(cfg, data_dir, BinanceFutures(key, secret, base, client))
            if not {"1h", execu.sig} <= set(cfg["intervals"]):
                raise SystemExit(f"Live cần intervals có cả \"1h\" và \"{execu.sig}\"")
            await execu.setup()
            print("LIVE " + json.dumps({"mode": "testnet" if lc.get("testnet", True) else "THẬT",
                                        "base": base, "ready": True}), flush=True)
        while True:
            try:
                frames = await load_all(client, cfg)
                computed = {i: indicators.compute(f, ind_cfg) for i, f in frames.items()}
                await run_paper(paper, frames, notifier, client, sym)
                await run_live(execu, frames, notifier, client, sym)
                snap = snapshot(cfg, computed, await ctx_cache.get(), paper)
                notifier.write_state(snap)
                print("READY " + json.dumps(snap, ensure_ascii=False), flush=True)
                async for interval, row in feed.stream_closed_klines(cfg["ws_base"], sym, cfg["intervals"]):
                    backoff = 1
                    frames[interval] = merge_bar(frames[interval], row, cfg["history_bars"])
                    computed[interval] = indicators.compute(frames[interval], ind_cfg)
                    bar_index = row["open_time"] // feed.INTERVAL_MS[interval]
                    ctx = await ctx_cache.get()
                    for s in signals.detect(computed[interval], sym, interval, ind_cfg):
                        if cooldown.allow(interval, s.type, bar_index):
                            s.context = ctx
                            await notifier.emit(s)
                    if paper and interval in ("1h", paper.sig):
                        await run_paper(paper, frames, notifier, client, sym)
                    if execu and interval in ("1h", execu.sig):
                        await run_live(execu, frames, notifier, client, sym)
                    notifier.write_state(snapshot(cfg, computed, ctx, paper))
                    log.info("%s %s đóng nến %.2f", sym, interval, row["close"])
                raise ConnectionError("stream ended")
            except asyncio.CancelledError:
                raise
            except Exception as e:  # keep the watcher alive through network errors
                print(f"RECONNECT sau {backoff}s ({type(e).__name__}: {e})", flush=True)
                log.warning("Mất kết nối: %r", e)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)


async def replay(cfg: dict, bars: int) -> None:
    """Show which signals the last `bars` closed bars would have produced (no cooldown state kept)."""
    ind_cfg, sym = cfg["indicators"], cfg["symbol"]
    cooldown = signals.Cooldown(cfg["alerts"]["cooldown_bars"])
    async with httpx.AsyncClient(timeout=15) as client:
        frames = await load_all(client, cfg)
        ctx = await ContextCache(client, sym).get()  # current context, for the snapshot only
    for interval, df in frames.items():
        full = indicators.compute(df, ind_cfg)
        for end in range(max(2, len(full) - bars), len(full) + 1):
            window = full.iloc[:end]
            bar_index = int(window["open_time"].iloc[-1]) // feed.INTERVAL_MS[interval]
            for s in signals.detect(window, sym, interval, ind_cfg):
                if cooldown.allow(interval, s.type, bar_index):
                    print("SIGNAL " + json.dumps(s.to_dict(), ensure_ascii=False))
    computed = {i: indicators.compute(f, ind_cfg) for i, f in frames.items()}
    print("SNAPSHOT " + json.dumps(snapshot(cfg, computed, ctx), ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="BTC real-time watcher (chỉ đọc dữ liệu, không đặt lệnh thật; paper trading dùng tiền ảo)")
    parser.add_argument("--config", type=Path, default=ROOT / "config.toml")
    parser.add_argument("--replay", type=int, metavar="N",
                        help="không stream; in các tín hiệu của N nến gần nhất rồi thoát")
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    load_dotenv(ROOT / ".env")
    (ROOT / "data").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stderr),
                  logging.FileHandler(ROOT / "data" / "watcher.log", encoding="utf-8")],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    try:
        asyncio.run(replay(cfg, args.replay) if args.replay else run(cfg))
    except KeyboardInterrupt:
        pass
