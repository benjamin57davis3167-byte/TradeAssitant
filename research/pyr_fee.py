import asyncio, copy, sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.backtest import load_history, simulate, metrics, HOUR_MS
from binance_watcher.strategy import prepare
from binance_watcher.sentiment import load_sync, attach
from binance_watcher.trading import Market
cfg = load_config(ROOT / "config.toml")
df1h, _ = asyncio.run(load_history(cfg, 1825))
s0, e0 = int(df1h.open_time.iloc[0]), int(df1h.close_time.iloc[-1]) + 1
df6 = pd.read_csv(next((ROOT / "data").glob("klines_BTCUSDT_6h_*.csv")))
fg, fu = load_sync("BTCUSDT", s0, e0)
frame = attach(prepare(df1h, df6, cfg["indicators"]), fg, fu)
end = int(frame["close_time"].iloc[-1]); start = end - 1825*24*HOUR_MS; split = start + (end-start)//2
base = cfg["strategies"]["trend_follow"]
def row(name, p, mk):
    r = {"phương án": name}
    for tag, a, b in (("21-24", start, split), ("24-26", split, end)):
        m = metrics(*simulate(frame, "trend_follow", cfg, mk, a, b, p), 1000)
        if tag == "21-24": r["điểm 21-24"] = round(m["return_pct"] / max(m["max_dd_pct"], 5), 2)
        r[f"lãi% {tag}"] = m["return_pct"]; r[f"sụt% {tag}"] = m["max_dd_pct"]
    r["PF 24-26"] = m["profit_factor"]
    return r
mk = Market.from_cfg("futures", cfg)
P = {
 "không thêm lệnh": {},
 "thêm 2 lần, mỗi 1R, 1/2 lệnh": {"pyramid_max": 2, "pyramid_r": 1.0, "pyramid_frac": 0.5, "pyramid_risk_cap": 1.0},
 "thêm 3 lần, mỗi 1R, 1/2 lệnh": {"pyramid_max": 3, "pyramid_r": 1.0, "pyramid_frac": 0.5, "pyramid_risk_cap": 1.0},
 "thêm 2 lần, mỗi 2R, cả lệnh": {"pyramid_max": 2, "pyramid_r": 2.0, "pyramid_frac": 1.0, "pyramid_risk_cap": 1.0},
 "thêm 3 lần, mỗi 1.5R, 1/2, chỉ khi stop đã khóa 1/2 rủi ro": {"pyramid_max": 3, "pyramid_r": 1.5, "pyramid_frac": 0.5, "pyramid_risk_cap": 0.5},
}
pd.set_option("display.width", 250)
print("=== Thêm vào lệnh thắng (6h, futures, rủi ro 3%, phí taker 0,05%)")
print(pd.DataFrame([row(n, {**base, **x}, mk) for n, x in P.items()]).to_string(index=False))
print("\n=== Phí (6h, không thêm lệnh)")
rows = []
for name, fee in (("taker 0,05% (đang giả định)", 0.0005), ("taker + giảm 10% nhờ BNB: 0,045%", 0.00045),
                  ("lệnh limit (maker) 0,02%, giả định luôn khớp", 0.0002), ("maker + BNB 0,018%", 0.00018)):
    m2 = copy.deepcopy(mk); m2.fee_rate = fee
    if "maker" in name: m2.slippage = 0.0
    rows.append(row(name, base, m2))
print(pd.DataFrame(rows).to_string(index=False))
