"""BTC alone vs BTC+ETH+SOL sharing one account, current trend_follow config (6h, funding filter, pyramiding).
Selection half 2021-24, unseen half 2024-26, plus the full 5 years and trades per month."""
import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.backtest import metrics
from binance_watcher.portfolio import build_frames, simulate_portfolio, DAY_MS
from binance_watcher.trading import Market
cfg = load_config(ROOT / "config.toml")
SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
end_ms = 1796256000000                       # same cache as the earlier research runs
start_ms = end_ms - (1825 + 120) * DAY_MS
frames = build_frames(cfg, SYMS, "6h", start_ms, end_ms)
t0, t1 = end_ms - 1825 * DAY_MS, end_ms
split = t0 + (t1 - t0) // 2
mk = Market.from_cfg("futures", cfg)
p = cfg["strategies"]["trend_follow"]
def run(name, syms, risk, max_open):
    r = {"danh mục": name, "rủi ro/lệnh": risk, "tối đa mở": max_open}
    for tag, a, b in (("21-24", t0, split), ("24-26", split, t1), ("5 năm", t0, t1)):
        tr, cv = simulate_portfolio({s: frames[s] for s in syms}, cfg, mk, p, risk, a, b, max_open)
        m = metrics(tr, cv, 1000)
        r[f"lãi% {tag}"], r[f"sụt% {tag}"] = m.get("return_pct"), m.get("max_dd_pct")
        if tag == "5 năm":
            r["lệnh/tháng"] = round(m.get("trades", 0) / 60, 1)
            r["thắng%"] = m.get("win_rate")
    r["điểm 21-24"] = round(r["lãi% 21-24"] / max(r["sụt% 21-24"], 5), 2)
    r["điểm 24-26"] = round(r["lãi% 24-26"] / max(r["sụt% 24-26"], 5), 2)
    print(r, flush=True)
    return r
rows = [run(s.replace("USDT", ""), [s], 3.0, 1) for s in SYMS]
rows += [run("BTC+ETH", SYMS[:2], risk, 2) for risk in (3.0, 2.0)]
rows += [run("BTC+ETH+SOL", SYMS, risk, mo) for risk, mo in ((3.0, 3), (3.0, 2), (2.0, 3), (1.5, 3), (1.0, 3))]
df = pd.DataFrame(rows)
df.to_csv(ROOT / "data" / "btc_eth_sol_wf.csv", index=False)
pd.set_option("display.width", 250)
print(df.to_string(index=False))
