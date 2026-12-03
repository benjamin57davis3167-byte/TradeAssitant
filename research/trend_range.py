"""Trend-following + a sideways-market (range) strategy on BTC+ETH, one shared account.

range_revert: only when the signal-TF ADX is low (no trend); fade a close outside the 2-sigma
Bollinger band back to the middle band, stop 1.5 ATR, max 72h.
Combos: trend alone | range alone | regime switch per coin (ADX>=x trend, else range) |
trend + range as separate books in the same account (both may be open), range at 1% or 2% risk."""
import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.backtest import metrics
from binance_watcher.portfolio import build_frames, simulate_portfolio, DAY_MS
from binance_watcher.trading import Market

cfg = load_config(ROOT / "config.toml")
end_ms = 1796256000000
start_ms = end_ms - (1825 + 120) * DAY_MS
t0, t1 = end_ms - 1825 * DAY_MS, end_ms
split = t0 + (t1 - t0) // 2
mk = Market.from_cfg("futures", cfg)
F = build_frames(cfg, ["BTCUSDT", "ETHUSDT"], "6h", start_ms, end_ms)
T = cfg["strategies"]["trend_follow"]
RISK = float(cfg["paper"]["risk_pct"])
RNG = lambda adx, lo=35, hi=65: {"max_adx": adx, "rsi_lo": lo, "rsi_hi": hi, "stop_atr": 1.5, "range_max_bars": 72}


def trend_books():
    return {s: (f, "trend_follow", T) for s, f in F.items()}


V = {"chỉ bắt sóng (đang chạy)": (trend_books(), 2)}
for adx in (20, 25):
    V[f"chỉ đánh đi ngang (ADX<{adx})"] = ({s: (f, "range_revert", RNG(adx)) for s, f in F.items()}, 2)
    V[f"tự chuyển: ADX<{adx} đi ngang, còn lại bắt sóng"] = (
        {s: (f, "regime_switch", {**T, "regime_adx": adx, "range": RNG(adx), "range_max_bars": 72}) for s, f in F.items()}, 2)
    for rr in (1.0, 2.0):
        b = trend_books()
        b.update({f"{s}_range": (f.copy(), "range_revert", RNG(adx), rr) for s, f in F.items()})
        V[f"bắt sóng + đi ngang (ADX<{adx}) song song, đi ngang {rr:g}%"] = (b, 4)
b = trend_books()
b.update({f"{s}_range": (f.copy(), "range_revert", RNG(20, 30, 70), 1.0) for s, f in F.items()})
V["bắt sóng + đi ngang chặt (ADX<20, RSI 30/70) song song, 1%"] = (b, 4)

rows = []
for name, (books, mo) in V.items():
    r = {"cách": name}
    for tag, a, bb in (("21-24", t0, split), ("24-26", split, t1), ("5 năm", t0, t1)):
        tr, cv = simulate_portfolio(books, cfg, mk, None, RISK, a, bb, mo)
        m = metrics(tr, cv, 1000)
        r[tag] = f"{m.get('return_pct', 0):+.0f}% / sụt {m.get('max_dd_pct', 0):.0f}%"
        if tag == "21-24":
            r["điểm 21-24"] = round(m.get("return_pct", 0) / max(m.get("max_dd_pct", 0), 5), 2)
        if tag == "5 năm":
            rng_tr = [t for t in tr if t.get("strategy") == "range_revert" or "_range" in t.get("symbol", "")]
            r["lệnh/tháng"] = round(m.get("trades", 0) / 60, 1)
            r["thắng%"] = m.get("win_rate")
            r["lãi từ đi ngang"] = round(sum(t["pnl"] for t in rng_tr))
    print(r, flush=True)
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "data" / "trend_range_wf.csv", index=False)
pd.set_option("display.width", 250)
print(df.to_string(index=False))
