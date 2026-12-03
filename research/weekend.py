"""Weekends and US market holidays are quieter (BTC daily range ~2.5% vs ~4.4% on weekdays) and
trend entries taken then lost on average. Test on BTC+ETH, one shared account:
- no new trend entries on weekends (and US holidays), UTC or Vietnam time (UTC+7);
- plus a sideways (range) strategy that trades ONLY on weekends/holidays, 1% risk.
Open positions are always managed (stops trail through the weekend)."""
import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.backtest import metrics
from binance_watcher.paper import variant_cfg
from binance_watcher.portfolio import build_frames, simulate_portfolio, DAY_MS
from binance_watcher.trading import Market

cfg = load_config(ROOT / "config.toml")
end_ms = 1796256000000
start_ms = end_ms - (1825 + 120) * DAY_MS
t0, t1 = end_ms - 1825 * DAY_MS, end_ms
split = t0 + (t1 - t0) // 2
mk = Market.from_cfg("futures", cfg)
WD = [0, 1, 2, 3, 4]
RNG = lambda adx, lo, hi: {"max_adx": adx, "rsi_lo": lo, "rsi_hi": hi, "stop_atr": 1.5, "range_max_bars": 72,
                           "entry_days": [5, 6], "holidays_as_weekend": True}
rows = []
for bot, c in (("6h/60 2%", cfg), ("4h/20 1.25%", variant_cfg(cfg, next(v for v in cfg["paper"]["variants"] if v["name"] == "4h_20")))):
    pc = c["paper"]
    F = build_frames(c, pc["symbols"], pc["signal_interval"], start_ms, end_ms)
    T = c["strategies"]["trend_follow"]
    risk = float(pc["risk_pct"])
    tb = lambda extra: {s: (f, "trend_follow", {**T, **extra}) for s, f in F.items()}
    V = {"gốc": tb({}),
         "bỏ vào lệnh cuối tuần (UTC)": tb({"entry_days": WD}),
         "bỏ vào lệnh cuối tuần (giờ VN)": tb({"entry_days": WD, "entry_utc_offset": 7}),
         "bỏ cuối tuần + lễ Mỹ (UTC)": tb({"entry_days": WD, "holidays_as_weekend": True}),
         "bỏ cuối tuần + lễ Mỹ (giờ VN)": tb({"entry_days": WD, "holidays_as_weekend": True, "entry_utc_offset": 7})}
    for name, rp in (("ADX<20 RSI 30/70", RNG(20, 30, 70)), ("ADX<25 RSI 35/65", RNG(25, 35, 65))):
        b = tb({"entry_days": WD, "holidays_as_weekend": True})
        b.update({f"{s}_range": (f.copy(), "range_revert", rp, 1.0) for s, f in F.items()})
        V[f"bỏ cuối tuần+lễ, cuối tuần+lễ đánh đi ngang ({name}) 1%"] = b
    for name, books in V.items():
        r = {"bot": bot, "cách": name}
        for tag, a, bb in (("21-24", t0, split), ("24-26", split, t1), ("5 năm", t0, t1)):
            tr, cv = simulate_portfolio(books, c, mk, None, risk, a, bb, len(books))
            m = metrics(tr, cv, 1000)
            r[tag] = f"{m['return_pct']:+.0f}% / sụt {m['max_dd_pct']:.0f}%"
            if tag == "21-24":
                r["điểm 21-24"] = round(m["return_pct"] / max(m["max_dd_pct"], 5), 2)
            if tag == "24-26":
                r["điểm 24-26"] = round(m["return_pct"] / max(m["max_dd_pct"], 5), 2)
            if tag == "5 năm":
                r["lệnh/tháng"] = round(m["trades"] / 60, 1)
                r["lãi đi ngang"] = round(sum(t["pnl"] for t in tr if t.get("strategy") == "range_revert"))
        print(r, flush=True)
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "data" / "weekend_wf.csv", index=False)
pd.set_option("display.width", 260)
print(df.to_string(index=False))
