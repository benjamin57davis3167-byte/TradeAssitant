"""B for BTC+ETH: every quarter pick (signal timeframe, Donchian lookback) using only the previous
24 months, trade the next quarter with it. Shared account, 2% risk per trade, max 2 open.
Open positions carry over quarter boundaries (the new timeframe/params apply to them from then on).

Compared over the same 3 years with fixed 6h/60 (current config) and fixed 4h/20 (most trades)."""
import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.backtest import metrics
from binance_watcher.portfolio import build_frames, simulate_portfolio, DAY_MS
from binance_watcher.trading import Market, advance, close_position

cfg = load_config(ROOT / "config.toml")
SYMS = cfg["paper"]["symbols"]
RISK, MAX_OPEN = float(cfg["paper"]["risk_pct"]), int(cfg["paper"]["max_open"])
end_ms = 1796256000000                     # same data cache as research/more_trades.py
start_ms = end_ms - (1825 + 120) * DAY_MS
mk = Market.from_cfg("futures", cfg)
T = cfg["strategies"]["trend_follow"]
SIGS, LOOKBACKS = ("4h", "6h"), (20, 40, 60)
FR = {sig: build_frames(cfg, SYMS, sig, start_ms, end_ms) for sig in SIGS}
GRID = [(sig, {**T, "lookback": lb}) for sig in SIGS for lb in LOOKBACKS]

TRAIN = 730 * DAY_MS
test_start = end_ms - 3 * 365 * DAY_MS
qs = list(pd.date_range(pd.Timestamp(test_start, unit="ms", tz="UTC").normalize(), periods=13, freq="91D"))
bounds = [int(q.value // 1_000_000) for q in qs]
bounds[-1] = end_ms


def score(m):
    return m["return_pct"] / max(m["max_dd_pct"], 5) if m.get("trades", 0) >= 6 else -1e9


chosen = []
for a in bounds[:-1]:
    scores = {}
    for sig, p in GRID:
        m = metrics(*simulate_portfolio(FR[sig], cfg, mk, p, RISK, a - TRAIN, a, MAX_OPEN), 1000)
        scores[(sig, p["lookback"])] = score(m)
    best = max(scores, key=scores.get)
    chosen.append(best)
    print(pd.Timestamp(a, unit="ms").date(), "chọn", best, "| điểm:",
          {f"{k[0]}/{k[1]}": round(v, 1) for k, v in scores.items()}, flush=True)

rows = {sig: {s: FR[sig][s][FR[sig][s]["close_time"] <= end_ms].to_dict("records") for s in SYMS} for sig in SIGS}
idx = {sig: {s: {r["close_time"]: i for i, r in enumerate(rows[sig][s])} for s in SYMS} for sig in SIGS}
clock = sorted(t for t in set().union(*(idx["6h"][s].keys() for s in SYMS)) if t >= bounds[0])


def run(choice_for):
    pos, eq, trades, curve = {s: None for s in SYMS}, 1000.0, [], [1000.0]
    for t in clock:
        sig, lb = choice_for(t)
        p = {**T, "lookback": lb}
        for s in SYMS:
            i = idx[sig][s].get(t)
            if i is None or i == 0:
                continue
            n_open = sum(x is not None for x in pos.values())
            allow = pos[s] is not None or n_open < MAX_OPEN
            pos[s], eq, closed, _ = advance(pos[s], eq, rows[sig][s][i - 1], rows[sig][s][i], "trend_follow", p,
                                            cfg["indicators"], mk, RISK, allow_entry=allow)
            for c in closed:
                c["symbol"] = s
            if closed:
                trades += closed
                curve.append(eq)
    for s, x in pos.items():
        if x is not None:
            last = rows["6h"][s][-1]
            c = close_position(x, last["close"], "end", last["close_time"], mk)
            eq += c["pnl"]
            trades.append(c)
            curve.append(eq)
    m = metrics(trades, curve, 1000)
    m["lệnh/tháng"] = round(m["trades"] / 36, 1)
    return m


def rolling_choice(t):
    return chosen[max(j for j in range(len(bounds) - 1) if bounds[j] <= t)]


KEYS = ("trades", "lệnh/tháng", "win_rate", "return_pct", "max_dd_pct", "profit_factor", "fees")
res = {"B tự chọn mỗi quý": run(rolling_choice),
       "Cố định 6h/60 (đang chạy)": run(lambda t: ("6h", 60)),
       "Cố định 4h/20 (nhiều lệnh nhất)": run(lambda t: ("4h", 20))}
print(f"\nGiai đoạn {pd.Timestamp(bounds[0], unit='ms').date()} → {pd.Timestamp(end_ms, unit='ms').date()} (3 năm), BTC+ETH, {RISK}%/lệnh")
for k, m in res.items():
    print(k, {x: m[x] for x in KEYS})
pd.DataFrame([{"quý từ": pd.Timestamp(a, unit="ms").date(), "khung": c[0], "lookback": c[1]}
              for a, c in zip(bounds[:-1], chosen)]).to_csv(ROOT / "data" / "rolling_multi_choices.csv", index=False)
