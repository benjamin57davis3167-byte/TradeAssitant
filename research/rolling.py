"""B: every quarter, re-pick parameters on the previous 24 months, trade the next quarter with them.
Open positions carry over quarter boundaries (new params apply to them from then on)."""
import itertools, sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.backtest import metrics
from binance_watcher.portfolio import build_frames, simulate_portfolio, DAY_MS
from binance_watcher.trading import Market, advance, close_position
cfg = load_config(ROOT / "config.toml")
end_ms = pd.Timestamp.now(tz="UTC").floor("D").value // 1_000_000
start_ms = end_ms - (1825 + 120) * DAY_MS
F = build_frames(cfg, ["BTCUSDT"], "6h", start_ms, end_ms)["BTCUSDT"]
mk = Market.from_cfg("futures", cfg)
risk = cfg["paper"]["risk_pct"]
T = cfg["strategies"]["trend_follow"]
PYR = {"pyramid_max": 2, "pyramid_r": 1.0, "pyramid_frac": 0.5, "pyramid_risk_cap": 1.0}
NOPYR = {"pyramid_max": 0}
GRID = [{**T, "lookback": lb, "trail_atr": tr, **py}
        for lb, tr, py in itertools.product((20, 40, 60, 100), (3.0, 4.0), (NOPYR, PYR))]
TRAIN = 730 * DAY_MS
test_start = end_ms - 3 * 365 * DAY_MS
qs = list(pd.date_range(pd.Timestamp(test_start, unit="ms", tz="UTC").normalize(), periods=13, freq="91D"))
bounds = [int(q.value // 1_000_000) for q in qs]
bounds[-1] = end_ms
def score(m): return m["return_pct"] / max(m["max_dd_pct"], 5) if m.get("trades", 0) >= 6 else -1e9
chosen = []
for a in bounds[:-1]:
    best = max(GRID, key=lambda p: score(metrics(*simulate_portfolio({"x": (F, "trend_follow", p)}, cfg, mk, None,
                                                                       risk, a - TRAIN, a, 1), 1000)))
    chosen.append(best)
    print(pd.Timestamp(a, unit="ms").date(), "chọn lookback", best["lookback"], "trail", best["trail_atr"],
          "thêm lệnh" if best.get("pyramid_max") else "không thêm", flush=True)
# trade the test span with the rolling choice
rows = F[F["close_time"] <= end_ms].to_dict("records")
def run(param_for):
    pos, eq, trades, curve = None, 1000.0, [], [1000.0]
    for i in range(1, len(rows)):
        t = rows[i]["close_time"]
        if t < bounds[0]:
            continue
        p = param_for(t)
        pos, eq, closed, _ = advance(pos, eq, rows[i - 1], rows[i], "trend_follow", p, cfg["indicators"], mk, risk)
        if closed:
            trades += closed; curve.append(eq)
    if pos is not None:
        c = close_position(pos, rows[-1]["close"], "end", rows[-1]["close_time"], mk); eq += c["pnl"]
        trades.append(c); curve.append(eq)
    return metrics(trades, curve, 1000)
def rolling_p(t):
    k = max(j for j in range(len(bounds) - 1) if bounds[j] <= t)
    return chosen[k]
rb = run(rolling_p)
fixed = run(lambda t: T)
w = F[(F.close_time >= bounds[0]) & (F.close_time <= end_ms)]
bh = round((w.close.iloc[-1] / w.close.iloc[0] - 1) * 100, 2)
print(f"\nGiai đoạn {pd.Timestamp(bounds[0], unit='ms').date()} → {pd.Timestamp(end_ms, unit='ms').date()} (3 năm)")
print("B tự chọn lại mỗi quý:", {k: rb[k] for k in ("trades", "win_rate", "return_pct", "max_dd_pct", "profit_factor")})
print("Cấu hình cố định hiện tại:", {k: fixed[k] for k in ("trades", "win_rate", "return_pct", "max_dd_pct", "profit_factor")})
print("Mua và giữ BTC:", bh, "%")
