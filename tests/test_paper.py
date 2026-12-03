import numpy as np
import pandas as pd
import pytest

from binance_watcher import backtest, strategy
from binance_watcher.paper import PaperTrader, format_event
from binance_watcher.trading import Market

H = 3_600_000
IND = {"ema_fast": 3, "ema_slow": 5, "ema_trend": 10, "rsi_period": 5, "rsi_overbought": 70,
       "rsi_oversold": 30, "atr_period": 5, "breakout_lookback": 5, "volume_window": 10,
       "volume_z_threshold": 3.0}


def cfg():
    return {
        "indicators": IND,
        "paper": {"enabled": True, "strategy": "trend_follow", "market": "futures", "equity": 1000,
                  "risk_pct": 3.0},
        "markets": {"futures": {"fee_rate": 0.0005, "slippage": 0.0002, "leverage": 3,
                                "funding_rate_8h": 0.0001}},
        "strategies": {"trend_follow": {"lookback": 20, "stop_atr": 2.0, "trail_atr": 4.0, "tp_r": 0,
                                        "max_bars": 2160, "trend_filter": True}},
    }


def klines(closes, step):
    closes = np.asarray(closes, float)
    opens = np.r_[closes[0], closes[:-1]]
    n = len(closes)
    return pd.DataFrame({"open_time": np.arange(n) * step, "open": opens,
                         "high": np.maximum(opens, closes) * 1.002, "low": np.minimum(opens, closes) * 0.998,
                         "close": closes, "volume": np.full(n, 10.0),
                         "close_time": np.arange(n) * step + step - 1})


def to_4h(df1):
    g = df1.groupby(df1["open_time"] // (4 * H))
    out = pd.DataFrame({"open_time": g["open_time"].first(), "open": g["open"].first(), "high": g["high"].max(),
                        "low": g["low"].min(), "close": g["close"].last(), "volume": g["volume"].sum(),
                        "close_time": g["close_time"].last()})
    return out[(out["close_time"] + 1) % (4 * H) == 0].reset_index(drop=True)  # complete bars only


def series(n=1600, seed=1):
    t = np.arange(n)
    rng = np.random.default_rng(seed)
    return 100 + 20 * np.sin(t / 180) + 8 * np.sin(t / 37) + np.cumsum(rng.normal(0, 0.3, n))


def test_paper_matches_backtest_bar_by_bar(tmp_path):
    c = cfg()
    df1 = klines(series(), H)
    df4 = to_4h(df1)
    expected, _ = backtest.simulate(strategy.prepare(df1, df4, IND), "trend_follow", c,
                                    Market.from_cfg("futures", c), start_ms=0)
    expected = [t for t in expected if t["reason"] != "end"]
    assert len(expected) >= 3  # the synthetic series must actually produce trades

    pt = PaperTrader(c, tmp_path)
    for k in range(5, len(df1) + 1):
        d1 = df1.iloc[:k]
        last = d1["close_time"].iloc[-1]
        pt.update({"BTCUSDT": (d1, df4[df4["close_time"] <= last])}, now_ms=last + 1000)
    got = pt.state["trades"]
    assert [(t["side"], t["opened_at"], t["closed_at"], t["reason"]) for t in got] == \
           [(t["side"], t["opened_at"], t["closed_at"], t["reason"]) for t in expected]
    assert [t["pnl"] for t in got] == pytest.approx([t["pnl"] for t in expected])


def test_waits_for_4h_bar_on_boundary_and_resumes_after_restart(tmp_path):
    c = cfg()
    df1 = klines(series(400), H)
    df4 = to_4h(df1)
    pt = PaperTrader(c, tmp_path)
    k = 4 * 60  # 1h bar #239 closes exactly on a 4h boundary
    d1 = df1.iloc[:k]
    last = int(d1["close_time"].iloc[-1])
    assert (last + 1) % (4 * H) == 0
    assert pt.update({"BTCUSDT": (d1, df4[df4["close_time"] < last])}, now_ms=last) == []
    assert pt.state["last_bar"] is None                       # nothing processed yet
    pt.update({"BTCUSDT": (d1, df4[df4["close_time"] <= last])}, now_ms=last)
    assert pt.state["last_bar"] == last
    # restart: state comes back from disk, including an open position if any
    pt2 = PaperTrader(c, tmp_path)
    assert pt2.state["last_bar"] == last and pt2.state["equity"] == pt.state["equity"]
    assert pt2.pos == pt.pos


def test_no_entry_on_stale_bar(tmp_path):
    c = cfg()
    df1 = klines(np.r_[np.full(300, 100.0), np.linspace(100, 130, 40)], H)
    df4 = to_4h(df1)
    frame = strategy.prepare(df1, df4, IND)
    rows = frame.to_dict("records")
    # find a bar where trend_follow would go long
    idx = next(i for i in range(1, len(rows)) if strategy.entry_signal(
        rows[i - 1], rows[i], "trend_follow", c["strategies"]["trend_follow"], IND, True))
    d1 = df1.iloc[:idx + 1]
    last = int(d1["close_time"].iloc[-1])
    stale = PaperTrader(c, tmp_path / "a")
    (tmp_path / "a").mkdir()
    assert stale.update({"BTCUSDT": (d1, df4[df4["close_time"] <= last])}, now_ms=last + 3 * H) == []
    fresh_dir = tmp_path / "b"
    fresh_dir.mkdir()
    ev = PaperTrader(c, fresh_dir).update({"BTCUSDT": (d1, df4[df4["close_time"] <= last])}, now_ms=last + 60_000)
    assert len(ev) == 1 and ev[0]["event"] == "OPEN" and ev[0]["side"] == "long"
    assert ev[0]["risk_usdt"] == pytest.approx(30.0, rel=0.01)  # 3% of 1000
    assert "PAPER mở lệnh MUA (long) BTC" in format_event(ev[0])


def test_funding_filter_blocks_crowded_long_live(tmp_path):
    c = cfg()
    c["strategies"]["trend_follow"].update(funding_long_max=0.015, funding_short_min=-0.002)
    df1 = klines(np.r_[np.full(300, 100.0), np.linspace(100, 130, 40)], H)
    df4 = to_4h(df1)
    rows = strategy.prepare(df1, df4, IND).to_dict("records")
    idx = next(i for i in range(1, len(rows)) if strategy.entry_signal(
        rows[i - 1], rows[i], "trend_follow", cfg()["strategies"]["trend_follow"], IND, True))
    d1 = df1.iloc[:idx + 1]
    last = int(d1["close_time"].iloc[-1])
    d4 = df4[df4["close_time"] <= last]
    fu = lambda rate: pd.DataFrame({"ts": [last - 9 * H], "funding": [rate], "funding_3d": [rate]})
    for sub, rate, opens in (("hot", 0.03, False), ("calm", 0.005, True)):
        (tmp_path / sub).mkdir()
        pt = PaperTrader(c, tmp_path / sub)
        assert pt.needs_sentiment
        ev = pt.update({"BTCUSDT": (d1, d4)}, now_ms=last + 60_000, sentiment={"BTCUSDT": (None, fu(rate))})
        assert (len(ev) == 1) == opens
    assert ev[0]["funding_3d"] == 0.005


def test_signal_interval_6h_waits_for_6h_bar(tmp_path):
    c = cfg()
    c["paper"]["signal_interval"] = "6h"
    pt = PaperTrader(c, tmp_path)
    df1 = klines(series(60), H)
    k = 36                                           # 1h bar #35 closes on a 6h boundary
    d1 = df1.iloc[:k]
    last = int(d1["close_time"].iloc[-1])
    assert (last + 1) % (6 * H) == 0
    g = d1.groupby(d1["open_time"] // (6 * H))
    d6 = pd.DataFrame({"open_time": g["open_time"].first(), "open": g["open"].first(), "high": g["high"].max(),
                       "low": g["low"].min(), "close": g["close"].last(), "volume": g["volume"].sum(),
                       "close_time": g["close_time"].last()}).reset_index(drop=True)
    assert not pt.pending({"BTCUSDT": (d1, d6.iloc[:-1])}) and pt.pending({"BTCUSDT": (d1, d6)})


def test_portfolio_single_symbol_matches_backtest():
    from binance_watcher.portfolio import simulate_portfolio
    c = cfg()
    df1 = klines(series(), H)
    frame = strategy.prepare(df1, to_4h(df1), IND)
    mk = Market.from_cfg("futures", c)
    p = c["strategies"]["trend_follow"]
    end = int(frame["close_time"].iloc[-1])
    a, _ = backtest.simulate(frame, "trend_follow", c, mk, 0, end)
    b, _ = simulate_portfolio({"X": frame}, c, mk, p, c["paper"]["risk_pct"], 0, end, max_open=1)
    assert [(t["opened_at"], t["reason"]) for t in a] == [(t["opened_at"], t["reason"]) for t in b]
    assert [t["pnl"] for t in a] == pytest.approx([t["pnl"] for t in b])


def test_portfolio_respects_max_open():
    from binance_watcher.portfolio import simulate_portfolio
    c = cfg()
    df1 = klines(series(), H)
    frame = strategy.prepare(df1, to_4h(df1), IND)
    mk = Market.from_cfg("futures", c)
    end = int(frame["close_time"].iloc[-1])
    two, _ = simulate_portfolio({"A": frame, "B": frame.copy()}, c, mk, c["strategies"]["trend_follow"],
                                3.0, 0, end, max_open=1)
    assert {t["symbol"] for t in two} == {"A"}   # identical signals: B never gets a slot


def two_coin_cfg():
    c = cfg()
    c["paper"].update(symbols=["AAA", "BBB"], max_open=1, risk_pct=2.0)
    return c


def test_multi_coin_paper_matches_portfolio_backtest(tmp_path):
    """Two coins, one shared account, max_open=1: the live paper book must reproduce
    portfolio.simulate_portfolio trade for trade (order, sizing from shared equity, slot limit)."""
    from binance_watcher.portfolio import simulate_portfolio
    c = two_coin_cfg()
    d = {"AAA": klines(series(seed=1), H), "BBB": klines(series(seed=7) * 0.03, H)}
    d4 = {k: to_4h(v) for k, v in d.items()}
    frames = {k: strategy.prepare(d[k], d4[k], IND) for k in d}
    end = int(d["AAA"]["close_time"].iloc[-1])
    mk = Market.from_cfg("futures", c)
    expected, _ = simulate_portfolio(frames, c, mk, c["strategies"]["trend_follow"], 2.0, 0, end + 1, max_open=1)
    expected = [t for t in expected if t["reason"] != "end"]
    assert {t["symbol"] for t in expected} == {"AAA", "BBB"}  # both coins must actually trade

    pt = PaperTrader(c, tmp_path)
    for k in range(5, len(d["AAA"]) + 1):
        last = d["AAA"]["close_time"].iloc[k - 1]
        book = {s: (d[s].iloc[:k], d4[s][d4[s]["close_time"] <= last]) for s in d}
        pt.update(book, now_ms=last + 1000)
    got = pt.state["trades"]
    key = lambda t: (t["symbol"], t["side"], t["opened_at"], t["closed_at"], t["reason"])
    assert [key(t) for t in got] == [key(t) for t in expected]
    assert [t["pnl"] for t in got] == pytest.approx([t["pnl"] for t in expected])
    assert sum(p is not None for p in pt.pos.values()) <= 1


def test_multi_coin_waits_for_the_slower_symbol(tmp_path):
    c = two_coin_cfg()
    d = {"AAA": klines(series(60, 1), H), "BBB": klines(series(60, 2), H)}
    pt = PaperTrader(c, tmp_path)
    k = 30
    lagging = {"AAA": (d["AAA"].iloc[:k], to_4h(d["AAA"].iloc[:k])),
               "BBB": (d["BBB"].iloc[:k - 1], to_4h(d["BBB"].iloc[:k - 1]))}
    pt.update(lagging, now_ms=10**13)
    assert pt.state["last_bar"] == d["BBB"]["close_time"].iloc[k - 2]   # common clock = slower coin
    caught_up = {s: (d[s].iloc[:k], to_4h(d[s].iloc[:k])) for s in d}
    assert pt.pending(caught_up)


def test_old_single_symbol_state_is_migrated(tmp_path):
    import json
    (tmp_path / "paper.json").write_text(json.dumps({
        "start_equity": 1000.0, "equity": 1012.5, "position": None,
        "trades": [{"pnl": 12.5}], "last_bar": 123}), encoding="utf-8")
    c = two_coin_cfg()
    c["paper"]["symbols"] = ["BTCUSDT", "ETHUSDT"]
    pt = PaperTrader(c, tmp_path)
    assert pt.state["equity"] == 1012.5 and pt.state["last_bar"] == 123
    assert pt.pos == {"BTCUSDT": None, "ETHUSDT": None}
    assert pt.state["trades"][0]["symbol"] == "BTCUSDT"


def test_paper_variants_have_own_state_and_params(tmp_path):
    from binance_watcher.paper import paper_books
    c = cfg()
    c["paper"]["variants"] = [{"name": "fast", "signal_interval": "4h", "risk_pct": 1.25, "params": {"lookback": 20}},
                              {"name": "dca", "params": {"dca_max": 1}}]
    books = paper_books(c, tmp_path)
    assert [b.label for b in books] == ["chính", "fast", "dca"]
    assert books[1].risk_pct == 1.25 and books[1].params["lookback"] == 20
    assert books[2].params["dca_max"] == 1 and "dca_max" not in books[0].params   # no leak into the main book
    assert books[1].path.name == "paper_fast.json"
    ev = {"event": "OPEN", "book": "fast", "symbol": "ETHUSDT", "side": "long", "entry": 1.0, "stop": 0.9,
          "qty": 1, "notional": 1, "leverage": 1, "risk_usdt": 1, "reason": "x", "equity": 1, "time": "t"}
    assert format_event(ev).startswith("📄 PAPER [fast] mở lệnh MUA (long) ETH")


def test_positions_keeps_two_coins_opened_on_the_same_bar_apart():
    trades = [{"symbol": "BTCUSDT", "opened_at": 5, "closed_at": 9, "side": "long", "pnl": 10.0, "risk": 5.0,
               "fees": 1.0, "reason": "stop"},
              {"symbol": "ETHUSDT", "opened_at": 5, "closed_at": 8, "side": "long", "pnl": -5.0, "risk": 5.0,
               "fees": 1.0, "reason": "stop"}]
    pos = backtest.positions(trades)
    assert len(pos) == 2 and {p["symbol"] for p in pos} == {"BTCUSDT", "ETHUSDT"}


def test_portfolio_monthly_deposits_grow_the_account_and_sizing():
    from binance_watcher.portfolio import simulate_portfolio
    c = cfg()
    df1 = klines(series(), H)
    frame = strategy.prepare(df1, to_4h(df1), IND)
    mk = Market.from_cfg("futures", c)
    end = int(frame["close_time"].iloc[-1]) + 1
    p = c["strategies"]["trend_follow"]
    plain, _ = simulate_portfolio({"A": frame}, c, mk, p, 3.0, 0, end, 1)
    led = []
    dep, _ = simulate_portfolio({"A": frame}, c, mk, p, 3.0, 0, end, 1, deposit_monthly=1000.0, ledger=led)
    months = len(led)
    assert months >= 2 and led[-1]["deposited"] == 1000.0 + 1000.0 * (months - 1)
    # same signals, but later trades are sized from the bigger account
    assert [t["opened_at"] for t in dep] == [t["opened_at"] for t in plain]
    late = [i for i, t in enumerate(dep) if t["opened_at"] > 40 * 24 * H]
    assert late and all(dep[i]["qty"] > plain[i]["qty"] for i in late)
