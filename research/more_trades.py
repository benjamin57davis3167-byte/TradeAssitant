"""More trades? BTC+ETH 2%, max 2 open, 6h vs 4h signal and Donchian lookback 20/40/60."""
import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.backtest import metrics
from binance_watcher.portfolio import build_frames, simulate_portfolio, DAY_MS
from binance_watcher.trading import Market
cfg = load_config(ROOT / "config.toml")
SYMS = ["BTCUSDT", "ETHUSDT"]
end_ms = 1796256000000
start_ms = end_ms - (1825 + 120) * DAY_MS
t0, t1 = end_ms - 1825 * DAY_MS, end_ms
split = t0 + (t1 - t0) // 2
mk = Market.from_cfg("futures", cfg)
rows = []
for sig in ("6h", "4h"):
    frames = build_frames(cfg, SYMS, sig, start_ms, end_ms)
    for lb in (20, 40, 60):
        p = {**cfg["strategies"]["trend_follow"], "lookback": lb}
        r = {"khung": sig, "lookback": lb}
        for tag, a, b in (("21-24", t0, split), ("24-26", split, t1), ("5 năm", t0, t1)):
            tr, cv = simulate_portfolio(frames, cfg, mk, p, 2.0, a, b, 2)
            m = metrics(tr, cv, 1000)
            r[f"lãi% {tag}"], r[f"sụt% {tag}"] = m.get("return_pct"), m.get("max_dd_pct")
            if tag == "5 năm":
                r["lệnh/tháng"] = round(m["trades"] / 60, 1)
                r["thắng%"] = m["win_rate"]
                r["phí USDT"] = m["fees"]
        print(r, flush=True)
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "data" / "more_trades_wf.csv", index=False)
pd.set_option("display.width", 250)
print(df.to_string(index=False))
