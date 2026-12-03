"""Multi-coin backtest: the same strategy on several symbols sharing one equity.

Every symbol is processed bar by bar on a common 1h clock with the shared rules in
trading.advance(); position size is a % of the *total* equity, and at most `max_open`
positions can be open at once.

    uv run python -m binance_watcher.portfolio --symbols BTCUSDT,ETHUSDT --signal 6h
"""

from __future__ import annotations

import argparse
import asyncio
import sys

import httpx
import pandas as pd

from . import ROOT, load_config
from .backtest import fetch_range, metrics
from .sentiment import fetch_fear_greed, fetch_funding, attach
from .strategy import prepare
from .trading import HOUR_MS, Market, advance, close_position

DAY_MS = 86_400_000


async def load_symbol(cfg: dict, symbol: str, intervals: tuple[str, ...], start_ms: int,
                      end_ms: int) -> dict[str, pd.DataFrame]:
    out = {}
    async with httpx.AsyncClient(timeout=30) as client:
        for iv in intervals:
            cache = ROOT / "data" / f"klines_{symbol}_{iv}_{start_ms}_{end_ms}.csv"
            if cache.exists():
                out[iv] = pd.read_csv(cache)
            else:
                out[iv] = await fetch_range(client, cfg["rest_base"], symbol, iv, start_ms, end_ms)
                out[iv].to_csv(cache, index=False)
        cache = ROOT / "data" / f"funding_{symbol}_{start_ms}_{end_ms}.csv"
        if cache.exists():
            out["funding"] = pd.read_csv(cache)
        else:
            out["funding"] = await fetch_funding(client, symbol, start_ms, end_ms)
            out["funding"].to_csv(cache, index=False)
    return out


async def load_fg(end_ms: int) -> pd.DataFrame:
    cache = ROOT / "data" / f"fng_{end_ms}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    async with httpx.AsyncClient(timeout=30) as client:
        fg = await fetch_fear_greed(client)
    fg.to_csv(cache, index=False)
    return fg


def build_frames(cfg: dict, symbols: list[str], signal: str, start_ms: int,
                 end_ms: int) -> dict[str, pd.DataFrame]:
    fg = asyncio.run(load_fg(end_ms))
    frames = {}
    for s in symbols:
        d = asyncio.run(load_symbol(cfg, s, ("1h", signal), start_ms, end_ms))
        frames[s] = attach(prepare(d["1h"], d[signal], cfg["indicators"]), fg, d["funding"])
    return frames


def simulate_portfolio(frames: dict[str, pd.DataFrame], cfg: dict, market: Market, params: dict,
                       risk_pct: float, start_ms: int, end_ms: int, max_open: int,
                       equity0: float = 1000.0, deposit_monthly: float = 0.0,
                       ledger: list | None = None) -> tuple[list[dict], list[float]]:
    """deposit_monthly: cash added at the first bar of every new UTC month inside the span
    (sizing then uses the bigger account). ledger, if given, receives one row per month:
    {"month", "equity" (before that month's deposit), "deposited" (total so far, incl. equity0)}."""
    # A value may also be (frame, strategy_name, params[, risk_pct]): several strategies sharing one
    # account, each optionally with its own risk per trade.
    books = {k: (v if isinstance(v, tuple) else (v, "trend_follow", params)) for k, v in frames.items()}
    risks = {k: (v[3] if len(v) > 3 else risk_pct) for k, v in books.items()}
    frames = {k: v[0] for k, v in books.items()}
    rows = {s: f[f["close_time"] <= end_ms].to_dict("records") for s, f in frames.items()}
    idx = {s: {r["close_time"]: i for i, r in enumerate(rs)} for s, rs in rows.items()}
    clock = sorted(set().union(*(d.keys() for d in idx.values())))
    pos: dict[str, object] = {s: None for s in frames}
    equity, trades, curve = equity0, [], [equity0]
    deposited, month = equity0, None
    for t in clock:
        if start_ms <= t < end_ms:
            m = pd.Timestamp(t, unit="ms").strftime("%Y-%m")
            if month is not None and m != month:
                if ledger is not None:
                    ledger.append({"month": month, "equity": equity, "deposited": deposited})
                if deposit_monthly:
                    equity += deposit_monthly
                    deposited += deposit_monthly
                    curve.append(equity)
            month = m
        for s in frames:
            i = idx[s].get(t)
            if i is None or i == 0:
                continue
            n_open = sum(p is not None for p in pos.values())
            allow = start_ms <= t < end_ms and (pos[s] is not None or n_open < max_open)
            _, strat, prm = books[s][:3]
            pos[s], equity, closed, _ = advance(pos[s], equity, rows[s][i - 1], rows[s][i], strat,
                                                prm, cfg["indicators"], market, risks[s], allow_entry=allow)
            for c in closed:
                c["symbol"] = s
            if closed:
                trades += closed
                curve.append(equity)
    for s, p in pos.items():  # mark still-open trades at the last close
        if p is not None:
            last = rows[s][-1]
            c = close_position(p, last["close"], "end", last["close_time"], market)
            c["symbol"] = s
            equity += c["pnl"]
            trades.append(c)
            curve.append(equity)
    if ledger is not None and month is not None:
        ledger.append({"month": month, "equity": equity, "deposited": deposited})
    return trades, curve


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest nhiều coin dùng chung vốn")
    ap.add_argument("--symbols", default="BTCUSDT,ETHUSDT,BNBUSDT,SOLUSDT,XRPUSDT,ADAUSDT,DOGEUSDT")
    ap.add_argument("--signal", default="6h")
    ap.add_argument("--days", type=int, default=1825)
    ap.add_argument("--risk", type=float, default=None, help="% vốn rủi ro mỗi lệnh (mặc định theo config)")
    ap.add_argument("--max-open", type=int, default=7)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(ROOT / "config.toml")
    end_ms = pd.Timestamp.now(tz="UTC").floor("D").value // 1_000_000
    start_ms = end_ms - (args.days + 120) * DAY_MS
    symbols = args.symbols.split(",")
    frames = build_frames(cfg, symbols, args.signal, start_ms, end_ms)
    t0, t1 = end_ms - args.days * DAY_MS, end_ms
    split = t0 + (t1 - t0) // 2
    mk = Market.from_cfg("futures", cfg)
    p = cfg["strategies"]["trend_follow"]
    risk = args.risk if args.risk is not None else cfg["paper"]["risk_pct"]
    for tag, a, b in (("chọn", t0, split), ("chưa thấy", split, t1)):
        tr, cv = simulate_portfolio(frames, cfg, mk, p, risk, a, b, args.max_open)
        print(tag, metrics(tr, cv, 1000))


if __name__ == "__main__":
    main()
