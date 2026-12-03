import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.backtest import metrics
from binance_watcher.portfolio import build_frames, simulate_portfolio, DAY_MS
from binance_watcher.trading import Market
cfg = load_config(ROOT / "config.toml")
SYMS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT"]
end_ms = pd.Timestamp.now(tz="UTC").floor("D").value // 1_000_000
start_ms = end_ms - (1825 + 120) * DAY_MS
frames = build_frames(cfg, SYMS, "6h", start_ms, end_ms)
for s, f in frames.items():
    print(s, "từ", pd.Timestamp(f.close_time.iloc[0], unit="ms").strftime("%Y-%m-%d"), "funding có:", round(f.funding_3d.notna().mean(), 3), flush=True)
t0 = end_ms - 1825 * DAY_MS; t1 = end_ms; split = t0 + (t1 - t0) // 2
mk = Market.from_cfg("futures", cfg)
p = {**cfg["strategies"]["trend_follow"],
     "pyramid_max": 2, "pyramid_r": 1.0, "pyramid_frac": 0.5, "pyramid_risk_cap": 1.0}
def run(name, syms, risk, max_open):
    r = {"danh mục": name, "rủi ro/lệnh": risk, "tối đa lệnh mở": max_open}
    for tag, a, b in (("21-24", t0, split), ("24-26", split, t1)):
        m = metrics(*simulate_portfolio({s: frames[s] for s in syms}, cfg, mk, p, risk, a, b, max_open), 1000)
        if tag == "21-24": r["điểm 21-24"] = round(m["return_pct"] / max(m["max_dd_pct"], 5), 2)
        r[f"lệnh {tag}"] = m.get("trades", 0); r[f"lãi% {tag}"] = m.get("return_pct"); r[f"sụt% {tag}"] = m.get("max_dd_pct")
    print(r, flush=True)
    return r
rows = [run(s, [s], 3.0, 1) for s in SYMS]
rows += [run("7 coin", SYMS, risk, mo) for risk, mo in ((3.0, 7), (3.0, 3), (2.0, 7), (2.0, 4), (1.5, 7), (1.0, 7))]
rows += [run("BTC+ETH", ["BTCUSDT", "ETHUSDT"], risk, 2) for risk in (3.0, 2.0)]
df = pd.DataFrame(rows)
df.to_csv(ROOT / "data" / "multicoin_wf.csv", index=False)
pd.set_option("display.width", 250)
print(df.to_string(index=False))
