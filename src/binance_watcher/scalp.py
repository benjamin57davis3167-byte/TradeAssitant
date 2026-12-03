"""Scalping backtest on 1m/5m BTC bars: is there an edge per trade larger than the fees?

    uv run python -m binance_watcher.scalp                 # 5m over 365 days + 1m over 60 days

Every trade is reported as a % move of price, so the result does not depend on sizing:
a strategy is only worth anything if its average move per trade beats the round-trip cost.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

import httpx
import numpy as np
import pandas as pd

from . import ROOT, load_config
from .backtest import fetch_range
from .indicators import atr, ema, rsi

# Round-trip cost in % of notional (both sides). Taker includes 0.01%/side slippage.
FEES = {"taker": 2 * (0.05 + 0.01), "maker": 2 * 0.02, "zero": 0.0}
STRATS = ("rsi2_bb", "ema_pullback", "vol_breakout")


async def load(cfg: dict, interval: str, days: int) -> pd.DataFrame:
    end_ms = pd.Timestamp.now(tz="UTC").floor("h").value // 1_000_000
    start_ms = end_ms - days * 86_400_000
    cache = ROOT / "data" / f"klines_{cfg['symbol']}_{interval}_{start_ms}_{end_ms}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    async with httpx.AsyncClient(timeout=30) as client:
        df = await fetch_range(client, cfg["rest_base"], cfg["symbol"], interval, start_ms, end_ms)
    df.to_csv(cache, index=False)
    return df


def features(df: pd.DataFrame) -> pd.DataFrame:
    f = df.copy()
    c = f["close"]
    f["ema9"], f["ema21"], f["ema50"], f["ema200"] = ema(c, 9), ema(c, 21), ema(c, 50), ema(c, 200)
    f["rsi2"] = rsi(c, 2)
    f["atr"] = atr(f, 14)
    mid, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    f["bb_mid"], f["bb_lo"], f["bb_hi"] = mid, mid - 2 * sd, mid + 2 * sd
    f["hh20"] = f["high"].shift(1).rolling(20).max()
    f["ll20"] = f["low"].shift(1).rolling(20).min()
    v = f["volume"].shift(1)
    f["vol_z"] = (f["volume"] - v.rolling(50).mean()) / v.rolling(50).std(ddof=0)
    return f.dropna().reset_index(drop=True)


def signals(f: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(side: +1/-1/0, stop distance, target distance, max bars) per bar."""
    c, o, a = f["close"], f["open"], f["atr"]
    side = pd.Series(0, index=f.index)
    if name == "rsi2_bb":  # fade a stretched move back to the band middle, with the 200-EMA trend
        side[(f["rsi2"] < 10) & (c < f["bb_lo"]) & (c > f["ema200"])] = 1
        side[(f["rsi2"] > 90) & (c > f["bb_hi"]) & (c < f["ema200"])] = -1
        stop, tgt, hold = 1.5 * a, (f["bb_mid"] - c).abs(), 12
    elif name == "ema_pullback":  # stacked EMAs, dip to EMA21, close back above EMA9
        up = (f["ema9"] > f["ema21"]) & (f["ema21"] > f["ema50"])
        dn = (f["ema9"] < f["ema21"]) & (f["ema21"] < f["ema50"])
        side[up & (f["low"].shift(1) <= f["ema21"].shift(1)) & (c > f["ema9"]) & (c > o)] = 1
        side[dn & (f["high"].shift(1) >= f["ema21"].shift(1)) & (c < f["ema9"]) & (c < o)] = -1
        stop, tgt, hold = 1.0 * a, 1.5 * a, 24
    elif name == "vol_breakout":  # break the 20-bar range on a volume spike
        side[(c > f["hh20"]) & (f["vol_z"] > 2.5)] = 1
        side[(c < f["ll20"]) & (f["vol_z"] > 2.5)] = -1
        stop, tgt, hold = 1.0 * a, 1.5 * a, 12
    else:
        raise ValueError(name)
    return side.to_numpy(), stop.to_numpy(), tgt.to_numpy(), np.full(len(f), hold)


def run(f: pd.DataFrame, name: str) -> pd.DataFrame:
    """One position at a time; enter at the signal bar close; stop wins if both levels are hit in a bar."""
    side, stop_d, tgt_d, hold = signals(f, name)
    o, h, l, c = (f[k].to_numpy() for k in ("open", "high", "low", "close"))
    t = f["close_time"].to_numpy()
    trades, i, n = [], 0, len(f)
    while i < n - 1:
        s = side[i]
        if s == 0 or stop_d[i] <= 0 or tgt_d[i] <= 0:
            i += 1
            continue
        entry = c[i]
        stop, tp = entry - s * stop_d[i], entry + s * tgt_d[i]
        exit_px, j = None, i + 1
        while j < n:
            if (s > 0 and l[j] <= stop) or (s < 0 and h[j] >= stop):
                exit_px = min(o[j], stop) if s > 0 else max(o[j], stop)
            elif (s > 0 and h[j] >= tp) or (s < 0 and l[j] <= tp):
                exit_px = tp
            elif j - i >= hold[i]:
                exit_px = c[j]
            if exit_px is not None:
                break
            j += 1
        if exit_px is None:
            break
        trades.append({"t": t[i], "side": s, "move_pct": s * (exit_px / entry - 1) * 100,
                       "stop_pct": stop_d[i] / entry * 100, "bars": j - i})
        i = j  # next entry is possible on the bar after the exit
    return pd.DataFrame(trades)


def summarize(tr: pd.DataFrame, risk_pct: float = 1.0, max_lev: float = 10.0) -> dict:
    half = tr["t"].iloc[0] + (tr["t"].iloc[-1] - tr["t"].iloc[0]) / 2
    out = {"trades": len(tr), "win%": round((tr["move_pct"] > 0).mean() * 100, 1),
           "avg_move%": round(tr["move_pct"].mean(), 4), "avg_stop%": round(tr["stop_pct"].mean(), 3),
           "hold_bars": round(tr["bars"].mean(), 1),
           "R_half1_gross": round((tr.loc[tr["t"] < half, "move_pct"] / tr.loc[tr["t"] < half, "stop_pct"]).sum(), 1),
           "R_half2_gross": round((tr.loc[tr["t"] >= half, "move_pct"] / tr.loc[tr["t"] >= half, "stop_pct"]).sum(), 1)}
    for fee, cost in FEES.items():
        # notional = risk / stop distance, capped at max_lev x equity; compounded per trade
        lev = np.minimum(risk_pct / tr["stop_pct"], max_lev)
        growth = np.prod(1 + lev * (tr["move_pct"] - cost) / 100)
        out[f"ret%_{fee}"] = round((growth - 1) * 100, 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest scalping BTC 1m/5m với các mức phí")
    ap.add_argument("--plan", default="5m:365,1m:60", help="khung:số ngày, phân tách bởi dấu phẩy")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(ROOT / "config.toml")
    print("Chi phí khứ hồi giả định (% giá trị lệnh): "
          + ", ".join(f"{k} {v:.2f}%" for k, v in FEES.items()) + " | rủi ro 1%/lệnh, đòn bẩy tối đa 10x")
    for part in args.plan.split(","):
        interval, days = part.split(":")
        f = features(asyncio.run(load(cfg, interval, int(days))))
        span = f"{pd.Timestamp(f['close_time'].iloc[0], unit='ms'):%Y-%m-%d} → {pd.Timestamp(f['close_time'].iloc[-1], unit='ms'):%Y-%m-%d}"
        rows = [{"strategy": s, **summarize(run(f, s))} for s in STRATS]
        print(f"\n=== {interval} | {span} | BTC {(f['close'].iloc[-1] / f['close'].iloc[0] - 1) * 100:+.1f}%")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
