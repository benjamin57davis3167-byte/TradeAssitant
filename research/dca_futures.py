"""Futures DCA bot (safety orders) on BTC+ETH, isolated margin, 500 USDT per coin.

Each deal: base order at the bar close, then up to 5 safety orders every `step` against the
position (each 1.5x the previous), close everything at +tp from the average price. The ladder's
total notional = coin equity x `lev` (sized again at the start of every deal, so it compounds).
Optional stop loss `sl` beyond the last safety order.
Direction: long, short, or trend (long when the 1h close is above EMA(1200) ≈ 6h EMA200, else short).

Liquidation (isolated): when equity <= 0.5% maintenance margin of the notional at the bar's worst
price, the coin's margin is lost and that coin's bot stops. Fees 0.05% per side, slippage 0.02% on
market orders, funding 0.01%/8h (longs pay, shorts receive). Inside a bar: safety fills and the
adverse extreme first, a bar that filled a safety order cannot also take profit (conservative)."""
import asyncio
import itertools
import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.portfolio import DAY_MS, load_symbol

cfg = load_config(ROOT / "config.toml")
SYMS = ["BTCUSDT", "ETHUSDT"]
end_ms = 1796256000000
start_ms = end_ms - (1825 + 120) * DAY_MS
D = {}
for s in SYMS:
    df = asyncio.run(load_symbol(cfg, s, ("1h",), start_ms, end_ms))["1h"]
    df["ema"] = df["close"].ewm(span=1200, adjust=False).mean()
    D[s] = df
FEE, SLIP, MM, FUND = 0.0005, 0.0002, 0.005, 0.0001 / 8
N_SO, MULT = 5, 1.5
W = [MULT ** k for k in range(N_SO + 1)]
t0, t1 = end_ms - 1825 * DAY_MS, end_ms
split = t0 + (t1 - t0) // 2
SPANS = (("21-24", t0, split), ("24-26", split, t1), ("5 năm", t0, t1))


def run_coin(df, direction, lev, tp, step, sl, cap):
    wallet, qty, avg, sgn = cap, 0.0, 0.0, 0        # qty > 0 always; sgn = +1 long / -1 short
    base = None
    filled, unit, deals, wins, liq, curve = 0, 0.0, 0, 0, False, []
    for r in df.itertuples():
        if liq:
            curve.append(0.0)
            continue
        if base is None:
            sgn = 1 if direction == "long" else -1 if direction == "short" else (1 if r.close > r.ema else -1)
            unit = wallet * lev / sum(W)
            px = r.close * (1 + SLIP * sgn)
            qty, avg, base, filled = unit * W[0] / px, px, px, 0
            wallet -= FEE * unit * W[0]
            curve.append(wallet)
            continue
        adverse = r.low if sgn > 0 else r.high
        favor = r.high if sgn > 0 else r.low
        so_hit = False
        while filled < N_SO:
            lvl = base * (1 - sgn * step * (filled + 1))
            if (adverse - lvl) * sgn > 0:
                break
            q = unit * W[filled + 1] / lvl
            avg = (avg * qty + lvl * q) / (qty + q)
            qty += q
            wallet -= FEE * unit * W[filled + 1]
            filled += 1
            so_hit = True
        wallet -= sgn * qty * r.close * FUND
        # liquidation at the bar's worst price
        if wallet + sgn * qty * (adverse - avg) <= MM * qty * adverse:
            liq = True
            curve.append(0.0)
            continue
        # stop loss beyond the last safety order
        if sl and filled == N_SO:
            stop = base * (1 - sgn * step * N_SO) * (1 - sgn * sl)
            if (adverse - stop) * sgn <= 0:
                px = stop * (1 - SLIP * sgn)
                wallet += sgn * qty * (px - avg) - FEE * qty * px
                deals += 1
                base = None
                curve.append(wallet)
                continue
        target = avg * (1 + sgn * tp)
        if not so_hit and (favor - target) * sgn >= 0:
            wallet += sgn * qty * (target - avg) - FEE * qty * target
            deals += 1
            wins += 1
            base = None
            curve.append(wallet)
            continue
        curve.append(wallet + sgn * qty * (r.close - avg))
    return curve, deals, wins, liq


def max_dd(curve):
    peak, dd = curve[0], 0.0
    for v in curve:
        peak = max(peak, v)
        dd = max(dd, (peak - v) / peak if peak > 0 else 0)
    return round(dd * 100, 1)


def run(a, b, **kw):
    curves, deals, wins, liqs = [], 0, 0, 0
    for s in SYMS:
        df = D[s][(D[s].close_time >= a) & (D[s].close_time < b)]
        c, d, w, l = run_coin(df, cap=500.0, **kw)
        curves.append(c)
        deals, wins, liqs = deals + d, wins + w, liqs + l
    total = [sum(x) for x in zip(*curves)]
    months = (b - a) / DAY_MS / 30.4
    return {"lãi%": round((total[-1] / 1000 - 1) * 100, 1), "sụt%": max_dd(total),
            "lệnh/tháng": round(deals / months, 1), "thắng%": round(wins / deals * 100, 1) if deals else None,
            "cháy": liqs}


rows = []
for direction, lev, sl in itertools.product(("long", "short", "trend"), (1, 3, 5), (None, 0.05)):
    r = {"hướng": direction, "đòn bẩy": lev, "stop": "có" if sl else "không"}
    for tag, a, b in SPANS:
        m = run(a, b, direction=direction, lev=lev, tp=0.01, step=0.03, sl=sl)
        r[f"{tag}"] = f"{m['lãi%']:+.0f}% / sụt {m['sụt%']:.0f}%" + (f" / cháy {m['cháy']}" if m["cháy"] else "")
        if tag == "5 năm":
            r["lệnh/tháng"], r["thắng%"] = m["lệnh/tháng"], m["thắng%"]
    print(r, flush=True)
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "data" / "dca_futures_wf.csv", index=False)
pd.set_option("display.width", 250)
print(df.to_string(index=False))
