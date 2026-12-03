import asyncio, itertools, sys
import httpx, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.backtest import load_history, fetch_range, simulate, metrics, HOUR_MS
from binance_watcher.strategy import prepare
from binance_watcher.sentiment import load_sync, attach
from binance_watcher.trading import Market
cfg = load_config(ROOT / "config.toml")
df1h, df4h = asyncio.run(load_history(cfg, 1825))
s0, e0 = int(df1h.open_time.iloc[0]), int(df1h.close_time.iloc[-1]) + 1
async def get(iv):
    cache = ROOT / "data" / f"klines_BTCUSDT_{iv}_{s0}_{e0}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    async with httpx.AsyncClient(timeout=30) as c:
        df = await fetch_range(c, cfg["rest_base"], "BTCUSDT", iv, s0, e0)
    df.to_csv(cache, index=False); return df
htf = {"1h": df1h, "4h": df4h}
for iv in ("2h", "6h", "12h", "1d"):
    htf[iv] = asyncio.run(get(iv))
fg, fu = load_sync("BTCUSDT", s0, e0)
end = int(df1h["close_time"].iloc[-1]); start = end - 1825*24*HOUR_MS; split = start + (end-start)//2
mk = Market.from_cfg("futures", cfg)
base = cfg["strategies"]["trend_follow"]
rows = []
for iv in ("1h", "2h", "4h", "6h", "12h", "1d"):
    frame = attach(prepare(df1h, htf[iv], cfg["indicators"]), fg, fu)
    best = None
    for lb, tr in itertools.product((20, 40, 60, 100), (3.0, 4.0)):
        p = {**base, "lookback": lb, "trail_atr": tr}
        mi = metrics(*simulate(frame, "trend_follow", cfg, mk, start, split, p), 1000)
        mo = metrics(*simulate(frame, "trend_follow", cfg, mk, split, end, p), 1000)
        score = mi["return_pct"] / max(mi["max_dd_pct"], 5) if mi.get("trades", 0) >= 8 else -1e9
        r = {"khung": iv, "lookback": lb, "trail": tr, "điểm": round(score, 2),
             "lệnh 21-24": mi.get("trades", 0), "lãi% 21-24": mi.get("return_pct"), "sụt% 21-24": mi.get("max_dd_pct"),
             "lệnh 24-26": mo.get("trades", 0), "lãi% 24-26": mo.get("return_pct"), "sụt% 24-26": mo.get("max_dd_pct"),
             "PF 24-26": mo.get("profit_factor")}
        rows.append(r)
        print(iv, lb, tr, r["điểm"], r["lãi% 21-24"], r["lãi% 24-26"], flush=True)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "data" / "timeframe_wf.csv", index=False)
pd.set_option("display.width", 250)
print("\n=== Bộ tham số tốt nhất theo 2021-24 ở mỗi khung, rồi chạy trên 2024-26:")
print(df.loc[df.groupby("khung", sort=False)["điểm"].idxmax()].to_string(index=False))
print("\n=== Trung vị 8 bộ tham số mỗi khung (độ ổn định):")
print(df.groupby("khung", sort=False)[["lãi% 21-24", "sụt% 21-24", "lãi% 24-26", "sụt% 24-26"]].median().round(1).to_string())
