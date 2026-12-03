"""DCA on BTC+ETH spot (no leverage, long only), 1000 USDT split equally between the coins.

1. Classic DCA: buy a fixed USDT amount every week, hold to the end.
2. DCA bot ("safety orders"): open a base order, buy more at fixed % drops (each safety order
   `mult` times the previous one), sell everything at +tp% above the average price, then
   start again. No stop loss (the usual setup). The full ladder uses 100% of the coin's capital.
   Inside a bar the low is checked first (safety fills), and a bar that filled a safety order
   cannot also take profit (conservative).
Fees 0.1% per side, 0.02% slippage on market orders. Drawdown is mark-to-market every hour.
Same periods as the trend-following tests: 2021-24 / 2024-26 / 5 years."""
import asyncio
import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.portfolio import DAY_MS, load_symbol

cfg = load_config(ROOT / "config.toml")
SYMS = ["BTCUSDT", "ETHUSDT"]
end_ms = 1796256000000
start_ms = end_ms - (1825 + 120) * DAY_MS
D = {s: asyncio.run(load_symbol(cfg, s, ("1h",), start_ms, end_ms))["1h"] for s in SYMS}
FEE, SLIP = 0.001, 0.0002
t0, t1 = end_ms - 1825 * DAY_MS, end_ms
split = t0 + (t1 - t0) // 2
SPANS = (("21-24", t0, split), ("24-26", split, t1), ("5 năm", t0, t1))


def max_dd(curve):
    peak, dd = curve[0], 0.0
    for v in curve:
        peak = max(peak, v)
        dd = max(dd, (peak - v) / peak if peak > 0 else 0)
    return round(dd * 100, 1)


def classic(a, b, capital=1000.0):
    """Weekly buys spread over the span; the unspent cash counts as part of the account."""
    out_val, curves = 0.0, []
    for s in SYMS:
        df = D[s][(D[s].close_time >= a) & (D[s].close_time < b)].reset_index(drop=True)
        weeks = list(range(0, len(df), 24 * 7))
        per = capital / len(SYMS) / len(weeks)
        cash, qty, curve = capital / len(SYMS), 0.0, []
        buy_at = set(weeks)
        for i, r in enumerate(df.itertuples()):
            if i in buy_at:
                px = r.close * (1 + SLIP)
                qty += per * (1 - FEE) / px
                cash -= per
            curve.append(cash + qty * r.close)
        out_val += curve[-1]
        curves.append(curve)
    total = [sum(x) for x in zip(*curves)]
    return {"lãi%": round((out_val / capital - 1) * 100, 1), "sụt%": max_dd(total), "lệnh/tháng": 4.3 * len(SYMS)}


def bot(a, b, tp, step, n_so=5, mult=1.5, capital=1000.0):
    weights = [mult ** k for k in range(n_so + 1)]
    curves, deals, open_end, longest = [], 0, 0, 0.0
    for s in SYMS:
        df = D[s][(D[s].close_time >= a) & (D[s].close_time < b)].reset_index(drop=True)
        cash = capital / len(SYMS)
        unit = cash / sum(weights)
        qty = cost = 0.0
        filled, base_px, opened, curve = 0, None, None, []
        for r in df.itertuples():
            if base_px is None:                       # start a new deal at this bar's close
                px = r.close * (1 + SLIP)
                usd = unit * weights[0]
                qty, cost, cash = usd * (1 - FEE) / px, usd, cash - usd
                base_px, filled, opened = px, 0, r.close_time
                curve.append(cash + qty * r.close)
                continue
            so_hit = False
            while filled < n_so and r.low <= base_px * (1 - step * (filled + 1)):
                px = base_px * (1 - step * (filled + 1))
                usd = unit * weights[filled + 1]
                qty += usd * (1 - FEE) / px
                cost += usd
                cash -= usd
                filled += 1
                so_hit = True
            target = cost / qty * (1 + tp) / (1 - FEE)  # +tp% net of the exit fee on the average cost
            if not so_hit and r.high >= target:
                cash += qty * target * (1 - FEE)
                longest = max(longest, (r.close_time - opened) / DAY_MS)
                deals += 1
                qty = cost = 0.0
                base_px = None
            curve.append(cash + qty * r.close)
        if base_px is not None:
            open_end += 1
            longest = max(longest, (df.close_time.iloc[-1] - opened) / DAY_MS)
        curves.append(curve)
    total = [sum(x) for x in zip(*curves)]
    months = (b - a) / DAY_MS / 30.4
    return {"lãi%": round((total[-1] / capital - 1) * 100, 1), "sụt%": max_dd(total),
            "lệnh/tháng": round(deals / months, 1), "deal dài nhất (ngày)": round(longest),
            "kẹt cuối kỳ": open_end}


def hold(a, b):
    v = 0.0
    for s in SYMS:
        df = D[s][(D[s].close_time >= a) & (D[s].close_time < b)]
        v += 500 * (df.close.iloc[-1] / df.close.iloc[0])
    return round((v / 1000 - 1) * 100, 1)


rows = []
for tag, a, b in SPANS:
    rows.append({"kỳ": tag, "cách": "mua & giữ (vào hết từ đầu)", "lãi%": hold(a, b)})
    rows.append({"kỳ": tag, "cách": "DCA cổ điển mỗi tuần", **classic(a, b)})
    for tp in (0.01, 0.02):
        for step in (0.015, 0.03):
            rows.append({"kỳ": tag, "cách": f"bot DCA tp {tp:.0%} bước {step:.1%}", **bot(a, b, tp, step)})
df = pd.DataFrame(rows)
df.to_csv(ROOT / "data" / "dca_wf.csv", index=False)
pd.set_option("display.width", 250)
print(df.to_string(index=False))
