"""Selective DCA on the trend bot (BTC+ETH, shared account, max 2 open): average down a losing
trade once, only on a 'good signal', then exit at +tp from the new average (or keep the
trailing exit). Compared with the same bot without DCA, on 6h/60 @2% and 4h/20 @1.25%."""
import itertools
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
T = cfg["strategies"]["trend_follow"]
VARIANTS = [("không DCA", {})]
for sig, trig, tp in itertools.product(("none", "rsi", "bounce", "rsi_trend"), (0.5, 0.75), (0.01, None)):
    VARIANTS.append((f"DCA {sig} khi lỗ {trig}R, " + (f"thoát +{tp:.0%}" if tp else "giữ trailing"),
                     {"dca_max": 1, "dca_signal": sig, "dca_trigger_r": trig, "dca_tp_pct": tp,
                      "dca_frac": 1.0, "dca_risk_cap": 1.5}))
rows = []
for sig_tf, lb, risk in (("6h", 60, 2.0), ("4h", 20, 1.25)):
    fr = build_frames(cfg, SYMS, sig_tf, start_ms, end_ms)
    for name, extra in VARIANTS:
        p = {**T, "lookback": lb, **extra}
        r = {"bot": f"{sig_tf}/{lb} {risk}%", "cách": name}
        for tag, a, b in (("21-24", t0, split), ("24-26", split, t1), ("5 năm", t0, t1)):
            m = metrics(*simulate_portfolio(fr, cfg, mk, p, risk, a, b, 2), 1000)
            r[f"lãi {tag}"], r[f"sụt {tag}"] = m["return_pct"], m["max_dd_pct"]
            if tag == "5 năm":
                r["thắng%"] = m["win_rate"]
        r["điểm 21-24"] = round(r["lãi 21-24"] / max(r["sụt 21-24"], 5), 2)
        print(r, flush=True)
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "data" / "dca_select_wf.csv", index=False)
pd.set_option("display.width", 250)
print(df.to_string(index=False))
