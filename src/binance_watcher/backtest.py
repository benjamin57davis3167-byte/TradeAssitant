"""Backtest the entry strategies on Binance 1h/4h history.

    uv run binance-backtest                     # all strategies, spot + futures, 730 days
    uv run binance-backtest --days 365 --strategy breakout --market futures
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import math
import sys
from pathlib import Path

import httpx
import pandas as pd

from . import ROOT, events, load_config, sentiment
from .feed import COLUMNS, INTERVAL_MS
from .strategy import STRATEGIES, prepare
from .trading import HOUR_MS, Market, advance, close_position


async def fetch_range(client: httpx.AsyncClient, base: str, symbol: str, interval: str,
                      start_ms: int, end_ms: int) -> pd.DataFrame:
    rows, cursor = [], start_ms
    while cursor < end_ms:
        r = await client.get(f"{base}/api/v3/klines", params={
            "symbol": symbol, "interval": interval, "startTime": cursor, "endTime": end_ms, "limit": 1000})
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows += [[k[0], k[1], k[2], k[3], k[4], k[5], k[6]] for k in batch]
        cursor = batch[-1][0] + INTERVAL_MS[interval]
    df = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates("open_time")
    df[["open", "high", "low", "close", "volume"]] = df[["open", "high", "low", "close", "volume"]].astype(float)
    return df[df["close_time"] < end_ms].reset_index(drop=True)


async def load_history(cfg: dict, days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """1h and 4h closed klines for the last `days` (+ warm-up), cached under data/."""
    end_ms = pd.Timestamp.now(tz="UTC").floor("h").value // 1_000_000
    start_ms = end_ms - (days + 60) * 24 * HOUR_MS  # 60 days of warm-up for EMA200 on 4h
    out = []
    async with httpx.AsyncClient(timeout=30) as client:
        for interval in ("1h", "4h"):
            cache = ROOT / "data" / f"klines_{cfg['symbol']}_{interval}_{start_ms}_{end_ms}.csv"
            if cache.exists():
                out.append(pd.read_csv(cache))
                continue
            df = await fetch_range(client, cfg["rest_base"], cfg["symbol"], interval, start_ms, end_ms)
            cache.parent.mkdir(exist_ok=True)
            df.to_csv(cache, index=False)
            out.append(df)
    return out[0], out[1]


def simulate(frame: pd.DataFrame, name: str, cfg: dict, market: Market,
             start_ms: int, end_ms: int | None = None,
             params: dict | None = None) -> tuple[list[dict], list[float]]:
    """Bar-by-bar replay: exits are checked on each bar after entry, entries at the signal bar's close.

    Entries are only taken in [start_ms, end_ms); a trade still open at end_ms is closed at that bar.
    `params` overrides cfg["strategies"][name] (used by the walk-forward grid).
    """
    p = params or cfg["strategies"][name]
    if end_ms is not None:
        frame = frame[frame["close_time"] <= end_ms]
    end_ms = end_ms if end_ms is not None else math.inf
    risk_pct = cfg["paper"]["risk_pct"]
    equity = float(cfg["paper"]["equity"])
    rows = frame.to_dict("records")
    trades, curve, pos = [], [equity], None
    for i in range(1, len(rows)):
        cur = rows[i]
        pos, equity, closed, _ = advance(pos, equity, rows[i - 1], cur, name, p, cfg["indicators"],
                                         market, risk_pct, allow_entry=start_ms <= cur["close_time"] < end_ms)
        if closed:
            trades += closed
            curve.append(equity)
    if pos is not None:  # mark the still-open trade to the last close
        t = close_position(pos, rows[-1]["close"], "end", rows[-1]["close_time"], market)
        equity += t["pnl"]
        trades.append(t)
        curve.append(equity)
    return trades, curve


def positions(trades: list[dict]) -> list[dict]:
    """Merge partial-exit slices back into one record per position (keyed by symbol + entry time,
    so two coins opened on the same bar stay separate trades)."""
    by: dict[tuple, dict] = {}
    for t in trades:
        p = by.setdefault((t.get("symbol"), t["opened_at"]),
                          {"symbol": t.get("symbol"), "opened_at": t["opened_at"], "side": t["side"],
                           "pnl": 0.0, "risk": 0.0, "fees": 0.0, "exits": [], "closed_at": t["closed_at"],
                           "hours": 0.0})
        p["pnl"] += t["pnl"]
        p["risk"] += t.get("risk", 0.0)
        p["fees"] += t["fees"]
        p["exits"].append(t["reason"])
        p["closed_at"] = max(p["closed_at"], t["closed_at"])
        p["hours"] = max(p["hours"], t.get("hours", 0.0))
    out = list(by.values())
    for p in out:
        p["r"] = p["pnl"] / p["risk"] if p["risk"] else 0.0
    return out


def metrics(trades: list[dict], curve: list[float], start_equity: float) -> dict:
    if not trades:
        return {"trades": 0}
    trades = positions(trades)
    pnl = [t["pnl"] for t in trades]
    wins = [x for x in pnl if x > 0]
    loss_sum = -sum(x for x in pnl if x <= 0)
    peak, max_dd = curve[0], 0.0
    for v in curve:
        peak = max(peak, v)
        max_dd = max(max_dd, (peak - v) / peak if peak > 0 else 0.0)
    return {
        "trades": len(trades),
        "longs": sum(t["side"] == "long" for t in trades),
        "shorts": sum(t["side"] == "short" for t in trades),
        "win_rate": round(len(wins) / len(trades) * 100, 1),
        "avg_r": round(sum(t["r"] for t in trades) / len(trades), 3),
        "profit_factor": round(sum(wins) / loss_sum, 2) if loss_sum > 0 else math.inf,
        "return_pct": round((curve[-1] / start_equity - 1) * 100, 2),
        "max_dd_pct": round(max_dd * 100, 2),
        "fees": round(sum(t["fees"] for t in trades), 2),
    }


def run_all(frame: pd.DataFrame, cfg: dict, days: int, strategies, markets) -> list[dict]:
    end_ms = int(frame["close_time"].iloc[-1])
    start_ms = end_ms - days * 24 * HOUR_MS
    half_ms = start_ms + (end_ms - start_ms) // 2
    eq0 = float(cfg["paper"]["equity"])
    results = []
    for m in markets:
        market = Market.from_cfg(m, cfg)
        for s in strategies:
            trades, curve = simulate(frame, s, cfg, market, start_ms)
            results.append({
                "market": m, "strategy": s, **metrics(trades, curve, eq0),
                "r_first_half": round(sum(t["r"] for t in positions(trades) if t["opened_at"] < half_ms), 2),
                "r_second_half": round(sum(t["r"] for t in positions(trades) if t["opened_at"] >= half_ms), 2),
                "trades_detail": trades,
            })
    window = frame[frame["close_time"] >= start_ms]
    bh = (window["close"].iloc[-1] / window["close"].iloc[0] - 1) * 100
    results.append({"market": "-", "strategy": "buy_and_hold", "return_pct": round(bh, 2)})
    return results


WF_GRID = {
    "lookback": (20, 40, 60, 100),
    "stop_atr": (2.0, 3.0),
    "trail_atr": (2.0, 3.0, 4.0),
    "trend_filter": (True, False),
}


def _score(m: dict) -> float:
    """In-sample ranking: return per unit of drawdown, ignoring combos with too few trades."""
    if m.get("trades", 0) < 8:
        return -math.inf
    return m["return_pct"] / max(m["max_dd_pct"], 5.0)


def walk_forward(frame: pd.DataFrame, cfg: dict, market: Market, start_ms: int, end_ms: int,
                 name: str = "trend_follow", grid: dict = WF_GRID) -> tuple[pd.DataFrame, int]:
    """Pick parameters on the first half (in-sample), report how each does on the unseen second half."""
    split = start_ms + (end_ms - start_ms) // 2
    eq0 = float(cfg["paper"]["equity"])
    base = cfg["strategies"][name]
    out = []
    keys = list(grid)
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = {**base, **dict(zip(keys, combo))}
        m_is = metrics(*simulate(frame, name, cfg, market, start_ms, split, params), eq0)
        m_oos = metrics(*simulate(frame, name, cfg, market, split, end_ms, params), eq0)
        out.append({**dict(zip(keys, combo)), "score_is": round(_score(m_is), 3),
                    "trades_is": m_is.get("trades", 0), "ret_is": m_is.get("return_pct", 0.0),
                    "dd_is": m_is.get("max_dd_pct", 0.0),
                    "trades_oos": m_oos.get("trades", 0), "ret_oos": m_oos.get("return_pct", 0.0),
                    "dd_oos": m_oos.get("max_dd_pct", 0.0), "pf_oos": m_oos.get("profit_factor", 0.0)})
    return pd.DataFrame(out).sort_values("score_is", ascending=False).reset_index(drop=True), split


def _buy_hold(frame: pd.DataFrame, a: int, b: int) -> float:
    w = frame[(frame["close_time"] >= a) & (frame["close_time"] <= b)]
    return round((w["close"].iloc[-1] / w["close"].iloc[0] - 1) * 100, 2)


def print_walk_forward(frame: pd.DataFrame, cfg: dict, days: int, markets) -> None:
    end_ms = int(frame["close_time"].iloc[-1])
    start_ms = end_ms - days * 24 * HOUR_MS
    for m in markets:
        table, split = walk_forward(frame, cfg, Market.from_cfg(m, cfg), start_ms, end_ms)
        fmt = lambda ms: f"{pd.Timestamp(ms, unit='ms', tz='UTC'):%Y-%m-%d}"
        print(f"\n=== {m} | chọn tham số: {fmt(start_ms)} → {fmt(split)} | kiểm tra: {fmt(split)} → {fmt(end_ms)}")
        print(f"Mua và giữ BTC: giai đoạn chọn {_buy_hold(frame, start_ms, split)}%, "
              f"giai đoạn kiểm tra {_buy_hold(frame, split, end_ms)}%")
        print(table.head(10).to_string(index=False))
        best = table.iloc[0]
        print(f"→ Bộ tham số tốt nhất ở giai đoạn chọn, khi chạy trên dữ liệu chưa thấy: "
              f"{best['ret_oos']}% (sụt tối đa {best['dd_oos']}%)")
        print(f"→ Trên tất cả {len(table)} bộ tham số: trung vị giai đoạn kiểm tra {table['ret_oos'].median():.2f}%, "
              f"{(table['ret_oos'] > 0).mean() * 100:.0f}% số bộ có lãi")


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest chiến thuật trên dữ liệu BTC 1h/4h của Binance")
    ap.add_argument("--days", type=int, default=730)
    ap.add_argument("--strategy", choices=STRATEGIES, action="append")
    ap.add_argument("--market", choices=("spot", "futures"), action="append")
    ap.add_argument("--json", type=Path, help="ghi kết quả chi tiết (kèm từng lệnh) ra file")
    ap.add_argument("--walk-forward", action="store_true",
                    help="trend_follow: chọn tham số trên nửa đầu, kiểm tra trên nửa sau")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(ROOT / "config.toml")
    df1h, df4h = asyncio.run(load_history(cfg, args.days))
    frame = prepare(df1h, df4h, cfg["indicators"])
    fg, fu = sentiment.load_sync(cfg["symbol"], int(frame["open_time"].iloc[0]),
                                 int(frame["close_time"].iloc[-1]) + 1)
    frame = events.attach_events(sentiment.attach(frame, fg, fu))
    if args.walk_forward:
        print_walk_forward(frame, cfg, args.days, args.market or ("spot", "futures"))
        return
    results = run_all(frame, cfg, args.days, args.strategy or STRATEGIES, args.market or ("spot", "futures"))

    end = pd.Timestamp(frame["close_time"].iloc[-1], unit="ms", tz="UTC")
    start = end - pd.Timedelta(days=args.days)
    print(f"{cfg['symbol']} {start:%Y-%m-%d} → {end:%Y-%m-%d} | vốn {cfg['paper']['equity']} USDT, "
          f"rủi ro {cfg['paper']['risk_pct']}%/lệnh")
    cols = ["market", "strategy", "trades", "longs", "shorts", "win_rate", "avg_r", "profit_factor",
            "return_pct", "max_dd_pct", "r_first_half", "r_second_half"]
    print(pd.DataFrame([{k: r.get(k, "") for k in cols} for r in results]).to_string(index=False))
    if args.json:
        args.json.write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
