"""How fragile are the backtest numbers? Main book and 4h_20 on BTC+ETH, 5 years.
1. Costs: more slippage per fill and higher funding than assumed.
2. Monte Carlo: resample the trades (each as % gain/loss of the account) 5000 times to see the
   range of outcomes and drawdowns that the same edge could have produced with other luck,
   and the odds of a losing 12 months."""
import copy
import sys
import numpy as np
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.backtest import metrics, positions
from binance_watcher.paper import variant_cfg
from binance_watcher.portfolio import build_frames, simulate_portfolio, DAY_MS
from binance_watcher.trading import Market

cfg = load_config(ROOT / "config.toml")
end_ms = 1796256000000
start_ms = end_ms - (1825 + 120) * DAY_MS
t0 = end_ms - 1825 * DAY_MS
books = [("chính", cfg)] + [(v["name"], variant_cfg(cfg, v)) for v in cfg["paper"]["variants"] if v["name"] == "4h_20"]
rng = np.random.default_rng(7)
for name, c in books:
    pc = c["paper"]
    fr = build_frames(c, pc["symbols"], pc["signal_interval"], start_ms, end_ms)
    p = c["strategies"]["trend_follow"]
    print(f"\n===== {name} =====")
    base_tr = None
    for label, slip, fund in (("giả định gốc (trượt 0,02%, funding 0,01%/8h)", 0.0002, 0.0001),
                              ("trượt 0,05%", 0.0005, 0.0001), ("trượt 0,10%", 0.001, 0.0001),
                              ("trượt 0,10% + funding 0,03%/8h", 0.001, 0.0003)):
            cc = copy.deepcopy(c)
            cc["markets"]["futures"].update(slippage=slip, funding_rate_8h=fund)
            mk = Market.from_cfg("futures", cc)
            tr, cv = simulate_portfolio(fr, cc, mk, p, float(pc["risk_pct"]), t0, end_ms, int(pc["max_open"]))
            m = metrics(tr, cv, 1000)
            print(f"  {label:45s} lãi {m['return_pct']:+7.0f}%  sụt {m['max_dd_pct']:4.0f}%", flush=True)
            if base_tr is None:
                base_tr = tr
    # Monte Carlo on per-trade account % change (sequence of closes, compounding)
    eq, rets = 1000.0, []
    for t in sorted(base_tr, key=lambda t: t["closed_at"]):
        rets.append(t["pnl"] / eq)
        eq += t["pnl"]
    rets = np.array(rets)
    n_year = int(len(rets) / 5)
    finals, dds, year_loss = [], [], 0
    for _ in range(5000):
        s = rng.choice(rets, size=len(rets), replace=True)
        curve = np.cumprod(1 + s)
        peak = np.maximum.accumulate(np.r_[1.0, curve])
        dds.append(((peak - np.r_[1.0, curve]) / peak).max() * 100)
        finals.append((curve[-1] - 1) * 100)
        year_loss += np.prod(1 + rng.choice(rets, size=n_year, replace=True)) < 1
    finals, dds = np.array(finals), np.array(dds)
    streak, cur = 0, 0
    for r in rets:
        cur = cur + 1 if r <= 0 else 0
        streak = max(streak, cur)
    print(f"  Monte Carlo 5000 lần (cùng các lệnh, xếp lại thứ tự/may rủi khác):")
    print(f"    lãi 5 năm: tệ 5% = {np.percentile(finals, 5):+.0f}% | giữa = {np.median(finals):+.0f}% | tốt 5% = {np.percentile(finals, 95):+.0f}%")
    print(f"    sụt tối đa: giữa = {np.median(dds):.0f}% | tệ 5% = {np.percentile(dds, 95):.0f}% | tệ nhất = {dds.max():.0f}%")
    print(f"    xác suất 12 tháng bất kỳ ({n_year} lệnh) bị lỗ: {year_loss / 50:.0f}%")
    print(f"    chuỗi thua liên tiếp dài nhất trong backtest: {streak} lệnh")
