"""Clean backtest of every paper book in config.toml (main + [[paper.variants]]), exactly as
configured, on fresh data up to today. BTC+ETH share one 1000 USDT account per book.

    uv run --no-sync python research/compare_books.py"""
import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.backtest import metrics, positions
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
summary, yearly, all_tr = [], {}, {}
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
        all_tr.setdefault(name, {})[tag] = tr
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


# ---- by coin -------------------------------------------------------------------------------
def coin_stats(pos):
    if not pos:
        return {}
    w = [t for t in pos if t["pnl"] > 0]
    l = [t for t in pos if t["pnl"] <= 0]
    best = max(pos, key=lambda t: t["pnl"])
    worst = min(pos, key=lambda t: t["pnl"])
    return {
        "lệnh": len(pos), "long/short": f"{sum(t['side'] == 'long' for t in pos)}/{sum(t['side'] == 'short' for t in pos)}",
        "thắng%": round(len(w) / len(pos) * 100, 1),
        "lãi/lỗ USDT": round(sum(t["pnl"] for t in pos)),
        "từ long": round(sum(t["pnl"] for t in pos if t["side"] == "long")),
        "từ short": round(sum(t["pnl"] for t in pos if t["side"] == "short")),
        "TB thắng R": round(sum(t["r"] for t in w) / len(w), 2) if w else None,
        "TB thua R": round(sum(t["r"] for t in l) / len(l), 2) if l else None,
        "lệnh tốt nhất": f"{best['pnl']:+.0f} ({best['r']:+.1f}R)",
        "lệnh tệ nhất": f"{worst['pnl']:+.0f} ({worst['r']:+.1f}R)",
        "giữ TB (ngày)": round(sum(t["hours"] for t in pos) / len(pos) / 24, 1),
        "phí": round(sum(t["fees"] for t in pos)),
    }


for name, _ in books:
    print(f"\n===== Bản {name}: chi tiết theo coin (5 năm, vốn chung 1000 USDT) =====")
    pos = positions(all_tr[name]["5 năm"])
    total = sum(t["pnl"] for t in pos)
    rows = {}
    for sym in sorted({t["symbol"] for t in pos}):
        st = coin_stats([t for t in pos if t["symbol"] == sym])
        st["% tổng lãi"] = f"{st['lãi/lỗ USDT'] / total * 100:.0f}%"
        for tag in ("nửa đầu", "nửa sau", "12 tháng qua"):
            st[f"USDT {tag}"] = round(sum(t["pnl"] for t in positions(all_tr[name][tag]) if t["symbol"] == sym))
        rows[sym.removesuffix("USDT")] = st
    print(pd.DataFrame(rows).to_string())
    yr = {}
    for t in pos:
        y = pd.Timestamp(t["closed_at"], unit="ms").year
        d = yr.setdefault(y, {})
        k = t["symbol"].removesuffix("USDT")
        d[k] = d.get(k, 0) + t["pnl"]
    print("Lãi/lỗ USDT theo năm:")
    print(pd.DataFrame(yr).T.sort_index().round(0).astype(int).to_string())
