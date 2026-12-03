import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.backtest import metrics
from binance_watcher.portfolio import build_frames, simulate_portfolio, DAY_MS
from binance_watcher.trading import Market
cfg = load_config(ROOT / "config.toml")
end_ms = pd.Timestamp.now(tz="UTC").floor("D").value // 1_000_000
start_ms = end_ms - (1825 + 120) * DAY_MS
F = build_frames(cfg, ["BTCUSDT"], "6h", start_ms, end_ms)["BTCUSDT"]
t0 = end_ms - 1825 * DAY_MS; t1 = end_ms; split = t0 + (t1 - t0) // 2
mk = Market.from_cfg("futures", cfg)
risk = cfg["paper"]["risk_pct"]
T = cfg["strategies"]["trend_follow"]          # current live config: 6h, funding C, pyramiding
RNG = lambda adx: {"max_adx": adx, "rsi_lo": 35, "rsi_hi": 65, "stop_atr": 1.5}
def fade(hi, lo): return {"funding_hi": hi, "funding_lo": lo, "stop_atr": 1.5, "tp_r": 2.0, "range_max_bars": 72}
V = {
 "gốc (đang chạy)": {"x": (F, "trend_follow", T)},
 "A lọc: chỉ phá đỉnh khi ADX≥20": {"x": (F, "trend_follow", {**T, "regime_min_adx": 20})},
 "A lọc: chỉ phá đỉnh khi ADX≥25": {"x": (F, "trend_follow", {**T, "regime_min_adx": 25})},
 "A chuyển: ADX<20 đánh đi ngang": {"x": (F, "regime_switch", {**T, "regime_adx": 20, "range": RNG(20), "range_max_bars": 72})},
 "A chuyển: ADX<25 đánh đi ngang": {"x": (F, "regime_switch", {**T, "regime_adx": 25, "range": RNG(25), "range_max_bars": 72})},
 "A riêng chiến thuật đi ngang (ADX<25)": {"x": (F, "range_revert", {**RNG(25), "range_max_bars": 72})},
 "C rủi ro theo biến động 0.5-1.5x": {"x": (F, "trend_follow", {**T, "vol_target": True, "vol_min": 0.5, "vol_max": 1.5})},
 "C rủi ro theo biến động 0.5-2x": {"x": (F, "trend_follow", {**T, "vol_target": True, "vol_min": 0.5, "vol_max": 2.0})},
 "D riêng: funding ≥0.02 / ≤-0.005": {"x": (F, "crowd_fade", fade(0.02, -0.005))},
 "D riêng: funding ≥0.03 / ≤-0.01": {"x": (F, "crowd_fade", fade(0.03, -0.01))},
 "gốc + D (0.02/-0.005) chung vốn": {"x": (F, "trend_follow", T), "y": (F.copy(), "crowd_fade", fade(0.02, -0.005))},
 "gốc + D (0.03/-0.01) chung vốn": {"x": (F, "trend_follow", T), "y": (F.copy(), "crowd_fade", fade(0.03, -0.01))},
}
rows = []
for name, books in V.items():
    r = {"phương án": name}
    for tag, a, b in (("21-24", t0, split), ("24-26", split, t1)):
        m = metrics(*simulate_portfolio(books, cfg, mk, None, risk, a, b, max_open=len(books)), 1000)
        if tag == "21-24": r["điểm 21-24"] = round(m.get("return_pct", 0) / max(m.get("max_dd_pct", 0), 5), 2)
        r[f"lệnh {tag}"] = m.get("trades", 0); r[f"lãi% {tag}"] = m.get("return_pct", 0); r[f"sụt% {tag}"] = m.get("max_dd_pct", 0)
    print(r, flush=True); rows.append(r)
df = pd.DataFrame(rows); df.to_csv(ROOT / "data" / "acd_wf.csv", index=False)
pd.set_option("display.width", 250); print(df.to_string(index=False))
