"""Start with 1000 USDT, deposit 1000 USDT every month, every trade sized from the whole account
(profits compound). 3 paper books on BTC+ETH, 5 years, normal and cautious costs.
Compared with simply buying 500 BTC + 500 ETH (spot) every month."""
import copy
import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from binance_watcher import ROOT, load_config
from binance_watcher.paper import variant_cfg
from binance_watcher.portfolio import build_frames, simulate_portfolio, DAY_MS
from binance_watcher.trading import Market

START, MONTHLY = 1000.0, 1000.0
cfg = load_config(ROOT / "config.toml")
end_ms = 1796256000000
start_ms = end_ms - (1825 + 120) * DAY_MS
t0 = end_ms - 1825 * DAY_MS
books = [("chính", cfg)] + [(v["name"], variant_cfg(cfg, v)) for v in cfg["paper"]["variants"]]
COSTS = (("chi phí gốc", 0.0002, 0.0001), ("chi phí thận trọng", 0.001, 0.0003))
frames, out = {}, {}
for name, c in books:
    pc = c["paper"]
    key = pc["signal_interval"]
    if key not in frames:
        frames[key] = build_frames(c, pc["symbols"], key, start_ms, end_ms)
    for cname, slip, fund in COSTS:
        cc = copy.deepcopy(c)
        cc["markets"]["futures"].update(slippage=slip, funding_rate_8h=fund)
        led = []
        _, curve = simulate_portfolio(frames[key], cc, Market.from_cfg("futures", cc), cc["strategies"]["trend_follow"],
                                      float(pc["risk_pct"]), t0, end_ms, int(pc["max_open"]),
                                      equity0=START, deposit_monthly=MONTHLY, ledger=led)
        df = pd.DataFrame(led)
        df["year"] = df["month"].str[:4]
        # drawdown that is not hidden by deposits: equity vs (peak + deposits since the peak)
        worst, peak, dep_at_peak = 0.0, 0.0, 0.0
        for r in df.itertuples():
            if r.equity - r.deposited >= peak - dep_at_peak:
                peak, dep_at_peak = r.equity, r.deposited
            worst = min(worst, (r.equity - (peak + r.deposited - dep_at_peak)))
        out[(name, cname)] = (df.groupby("year").last(), worst)
        print(name, cname, "xong", flush=True)

# baseline: buy 500 BTC + 500 ETH spot at the first hour of every month (first month 1000)
f6 = frames["6h"]
spot_rows = []
units = {s: 0.0 for s in f6}
months = None
for s, f in f6.items():
    w = f[(f.close_time >= t0) & (f.close_time < end_ms)].copy()
    w["month"] = pd.to_datetime(w.close_time, unit="ms").dt.strftime("%Y-%m")
    firsts = w.groupby("month").first()
    lasts = w.groupby("month").last()
    u, rows = 0.0, []
    for m in firsts.index:
        u += 500 * (1 - 0.001) / firsts.loc[m, "close"]
        rows.append((m, u * lasts.loc[m, "close"]))
    units[s] = rows
spot = pd.DataFrame({"month": [m for m, _ in units["BTCUSDT"]],
                     "value": [a[1] + b[1] for a, b in zip(units["BTCUSDT"], units["ETHUSDT"])]})
spot["year"] = spot["month"].str[:4]
spot_y = spot.groupby("year").last()["value"]

for cname, *_ in COSTS:
    first = out[(books[0][0], cname)][0]
    tab = pd.DataFrame({"đã nạp (cộng dồn)": first["deposited"].round(0).astype(int)})
    for name, _ in books:
        tab[f"{name}: số dư"] = out[(name, cname)][0]["equity"].round(0).astype(int)
    tab["mua spot BTC+ETH mỗi tháng"] = spot_y.round(0).astype(int)
    print(f"\n=== {cname}: 1000 USDT ban đầu + 1000 USDT/tháng, số dư cuối mỗi năm (USDT) ===")
    print(tab.to_string())
    print("lỗ lớn nhất so với đỉnh, đã trừ tiền nạp thêm (USDT):",
          {name: round(out[(name, cname)][1]) for name, _ in books})
