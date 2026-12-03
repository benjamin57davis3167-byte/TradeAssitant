"""Clean backtest of every paper book in config.toml (main + [[paper.variants]]), exactly as
configured, on fresh data up to today. BTC+ETH share one 1000 USDT account per book.

    uv run --no-sync python research/compare_books.py"""
import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.backtest import metrics
from binance_watcher.paper import variant_cfg
from binance_watcher.portfolio import build_frames, simulate_portfolio, DAY_MS
from binance_watcher.trading import Market

cfg = load_config(ROOT / "config.toml")
end_ms = pd.Timestamp.now(tz="UTC").floor("D").value // 1_000_000
start_ms = end_ms - (1825 + 120) * DAY_MS
t0 = end_ms - 1825 * DAY_MS
split = t0 + (end_ms - t0) // 2
SPANS = (("5 năm", t0, end_ms), ("nửa đầu", t0, split), ("nửa sau", split, end_ms),
         ("12 tháng qua", end_ms - 365 * DAY_MS, end_ms))
books = [("chính", cfg)] + [(v["name"], variant_cfg(cfg, v)) for v in cfg["paper"].get("variants", [])]
frames_by_sig = {}
summary, yearly = [], {}
for name, c in books:
    pc = c["paper"]
    sig, syms = pc["signal_interval"], pc["symbols"]
    key = (sig, tuple(syms))
    if key not in frames_by_sig:
        frames_by_sig[key] = build_frames(c, syms, sig, start_ms, end_ms)
    fr = frames_by_sig[key]
    p = c["strategies"][pc["strategy"]]
    mk = Market.from_cfg(pc["market"], c)
    risk, mo = float(pc["risk_pct"]), int(pc.get("max_open", len(syms)))
    row = {"bản": name, "cấu hình": f"{sig}/{p['lookback']} nến, {risk}%" + (", DCA" if p.get("dca_max") else "")}
    for tag, a, b in SPANS:
        tr, cv = simulate_portfolio(fr, c, mk, p, risk, a, b, mo)
        m = metrics(tr, cv, 1000)
        row[tag] = f"{m['return_pct']:+.0f}% / sụt {m['max_dd_pct']:.0f}%"
        if tag == "5 năm":
            row["lệnh/tháng"] = round(m["trades"] / 60, 1)
            row["thắng%"] = m["win_rate"]
            row["phí"] = round(m["fees"])
            eq, ys = 1000.0, {}
            for t in sorted(tr, key=lambda t: t["closed_at"]):
                y = pd.Timestamp(t["closed_at"], unit="ms").year
                ys.setdefault(y, [eq, eq])
                eq += t["pnl"]
                ys[y][1] = eq
            yearly[name] = {y: f"{(b / a - 1) * 100:+.0f}%" for y, (a, b) in sorted(ys.items())}
    print(row, flush=True)
    summary.append(row)

# buy & hold BTC+ETH 50/50 for reference
fr = frames_by_sig[next(iter(frames_by_sig))]
bh = {}
for tag, a, b in SPANS:
    v = 0.0
    for s, f in fr.items():
        w = f[(f.close_time >= a) & (f.close_time < b)]
        v += 500 * w.close.iloc[-1] / w.close.iloc[0]
    bh[tag] = f"{(v / 1000 - 1) * 100:+.0f}%"
summary.append({"bản": "mua & giữ", "cấu hình": "50% BTC + 50% ETH", **bh})
pd.set_option("display.width", 250)
print(f"\nDữ liệu {pd.Timestamp(t0, unit='ms').date()} → {pd.Timestamp(end_ms, unit='ms').date()}, vốn 1000 USDT mỗi bản")
print(pd.DataFrame(summary).astype(object).fillna("").to_string(index=False))
print("\nTheo năm (lãi trong năm, tính trên vốn đầu năm):")
print(pd.DataFrame(yearly).fillna("").to_string())
