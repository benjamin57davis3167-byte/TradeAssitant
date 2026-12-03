import asyncio, sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.backtest import load_history, simulate, metrics, HOUR_MS
from binance_watcher.strategy import prepare
from binance_watcher.sentiment import load_sync, attach
from binance_watcher.trading import Market
cfg = load_config(ROOT / "config.toml")
frame = prepare(*asyncio.run(load_history(cfg, 1825)), cfg["indicators"])
fg, fu = load_sync("BTCUSDT", int(frame.open_time.iloc[0]), int(frame.close_time.iloc[-1]) + 1)
from binance_watcher.events import attach_events
frame = attach_events(attach(frame, fg, fu))
end = int(frame["close_time"].iloc[-1]); start = end - 1825*24*HOUR_MS; split = start + (end-start)//2
mk = Market.from_cfg("futures", cfg)
cur = cfg["strategies"]["trend_follow"]
BASES = {"stop kéo": {}, "đỉnh/đáy cũ 1/2 + kéo": {"tp_mode": "structure", "tp_min_r": 1.0, "tp_fracs": [0.5], "breakeven_after_tp1": True}}
RULES = {
 "—": {},
 "xu hướng A (ADX≥30 nới 6, <20 siết 2.5)": {"adx_strong": 30, "adx_weak": 20, "trail_atr_strong": 6.0, "trail_atr_weak": 2.5},
 "xu hướng B (ADX≥25 nới 5, <20 siết 3)": {"adx_strong": 25, "adx_weak": 20, "trail_atr_strong": 5.0, "trail_atr_weak": 3.0},
 "chạy xa A (3 ATR → chốt 1/2)": {"stretch_atr": 3.0, "stretch_frac": 0.5},
 "chạy xa B (4 ATR → chốt 1/3)": {"stretch_atr": 4.0, "stretch_frac": 1/3},
 "đám đông A (siết 2)": {"crowd_trail_atr": 2.0, "crowd_funding_long": 0.02, "crowd_fg_long": 80, "crowd_funding_short": -0.005, "crowd_fg_short": 20},
 "đám đông B (siết 2.5)": {"crowd_trail_atr": 2.5, "crowd_funding_long": 0.015, "crowd_fg_long": 75, "crowd_funding_short": 0.0, "crowd_fg_short": 25},
}
def run(p):
    out = {}
    for tag, a, b in (("21-24", start, split), ("24-26", split, end)):
        m = metrics(*simulate(frame, "trend_follow", cfg, mk, a, b, p), 1000)
        out[tag] = m
    return out
rows = []
for bname, b in BASES.items():
    for rname, r in RULES.items():
        res = run({**cur, **b, **r})
        i, o = res["21-24"], res["24-26"]
        rows.append({"nền": bname, "quy tắc": rname, "điểm 21-24": round(i["return_pct"] / max(i["max_dd_pct"], 5), 2),
                     "lãi% 21-24": i["return_pct"], "sụt% 21-24": i["max_dd_pct"],
                     "lãi% 24-26": o["return_pct"], "sụt% 24-26": o["max_dd_pct"], "PF 24-26": o["profit_factor"],
                     "thắng% 24-26": o["win_rate"]})
df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(df.to_string(index=False))
df.to_csv(ROOT / "data" / "adaptive_wf.csv", index=False)
