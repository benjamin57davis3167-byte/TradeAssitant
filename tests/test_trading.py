import numpy as np
import pandas as pd
import pytest

from binance_watcher import backtest, strategy
from binance_watcher.trading import Market, Position, check_exit, close_position, size_position

FUT = Market("futures", fee_rate=0.0005, slippage=0.0, leverage=3, funding_rate_8h=0.0001)
SPOT = Market("spot", fee_rate=0.001, slippage=0.0, leverage=1, funding_rate_8h=0.0)
H = 3_600_000


def pos(side="long", entry=100.0, stop=95.0, tp=110.0, qty=2.0, max_bars=48):
    return Position("t", side, 0, entry, stop, tp, qty, abs(entry - stop) * qty, max_bars)


def bar(o, h, l, c):
    return {"open": o, "high": h, "low": l, "close": c}


def test_stop_wins_when_both_levels_in_one_bar():
    assert check_exit(pos(), bar(100, 111, 94, 105), 1) == (95.0, "stop")


def test_gap_through_stop_fills_at_open():
    assert check_exit(pos(), bar(90, 92, 88, 91), 1) == (90.0, "stop")
    assert check_exit(pos("short", stop=105, tp=90), bar(108, 109, 104, 106), 1) == (108.0, "stop")


def test_take_profit_and_time_exit():
    assert check_exit(pos(), bar(101, 110.5, 99, 108), 1) == (110.0, "take_profit")
    assert check_exit(pos("short", stop=105, tp=90), bar(95, 96, 89, 91), 1) == (90.0, "take_profit")
    assert check_exit(pos(max_bars=3), bar(101, 102, 99, 101.5), 3) == (101.5, "time")
    assert check_exit(pos(max_bars=3), bar(101, 102, 99, 101.5), 2) is None


def test_pnl_includes_fees_and_funding():
    t = close_position(pos(), 110.0, "take_profit", 8 * H, FUT)
    gross = 2 * 10
    fees = 0.0005 * 2 * (100 + 110)
    funding = 2 * 100 * 0.0001 * 8 / 8  # long pays one 8h period
    assert t["pnl"] == pytest.approx(gross - fees - funding, abs=1e-4)
    assert t["r"] == pytest.approx(t["pnl"] / 10, abs=1e-3)
    s = close_position(pos("short", stop=105, tp=90), 90.0, "take_profit", 8 * H, FUT)
    assert s["funding"] < 0 and s["pnl"] > 20 - 0.0005 * 2 * 190  # short receives funding


def test_size_respects_risk_and_leverage_cap():
    qty, risk = size_position(1000, 1, 100, 99, FUT)       # wants 10 units = 1000 notional, cap 3000
    assert qty == pytest.approx(10) and risk == pytest.approx(10)
    qty, risk = size_position(1000, 1, 100, 99.9, SPOT)     # wants 100 units = 10000 notional, cap 1000
    assert qty == pytest.approx(10) and risk == pytest.approx(1)


def kl(closes, step_ms, start=0, spread=0.5, vol=None):
    closes = np.asarray(closes, float)
    opens = np.r_[closes[0], closes[:-1]]
    n = len(closes)
    return pd.DataFrame({
        "open_time": start + np.arange(n) * step_ms,
        "open": opens, "high": np.maximum(opens, closes) + spread, "low": np.minimum(opens, closes) - spread,
        "close": closes, "volume": np.full(n, 10.0) if vol is None else np.asarray(vol, float),
        "close_time": start + np.arange(n) * step_ms + step_ms - 1,
    })


IND = {"ema_fast": 3, "ema_slow": 5, "ema_trend": 10, "rsi_period": 5, "rsi_overbought": 70,
       "rsi_oversold": 30, "atr_period": 5, "breakout_lookback": 5, "volume_window": 10,
       "volume_z_threshold": 3.0}


def test_prepare_joins_only_closed_4h_bars():
    df1 = kl(np.linspace(100, 140, 48), H)
    df4 = kl(df1["close"].iloc[3::4].to_numpy(), 4 * H)
    f = strategy.prepare(df1, df4, IND)
    for _, r in f.iterrows():
        assert pd.isna(r["close_time_4h"]) or r["close_time_4h"] <= r["close_time"]
    # 1h bar #5 closes before the 2nd 4h bar (which closes with 1h bar #7): still sees the 1st.
    assert f.loc[5, "close_time_4h"] == df4.loc[0, "close_time"]
    assert f.loc[7, "close_time_4h"] == df4.loc[1, "close_time"]


def test_spot_never_shorts():
    prev = {"close": 100, "range_low": 99, "range_high": 110, "rsi": 75, "ema_fast": 101, "high": 102, "low": 99}
    cur = dict(prev, close=97, open=100, range_low=99, range_high=110, volume_z=5, atr=1.0,
               close_4h=90, ema_slow_4h=100, ema_trend_4h=100, rsi=60, ema_slow=102)
    p = {"stop_atr": 1.5, "tp_r": 2, "min_volume_z": 1.5}
    assert strategy.entry_signal(prev, cur, "breakout", p, IND, allow_short=False) is None
    e = strategy.entry_signal(prev, cur, "breakout", p, IND, allow_short=True)
    assert e.side == "short" and e.stop == pytest.approx(98.5) and e.take_profit == pytest.approx(94.0)


def test_simulate_breakout_trade_hits_take_profit():
    # Slow uptrend (keeps the 4h close above its slow EMA) with no breakouts, then a volume breakout.
    closes = list(np.linspace(90, 100, 260)) + [104, 106, 108, 112, 118, 125]
    vols = [10.0 + (i % 3) for i in range(260)] + [60, 20, 20, 20, 20, 20]
    df1 = kl(closes, H, vol=vols)
    df4 = kl(closes[3::4], 4 * H)
    cfg = {"indicators": IND, "paper": {"equity": 1000, "risk_pct": 1},
           "strategies": {"breakout": {"stop_atr": 1.5, "tp_r": 2.0, "max_bars": 48, "min_volume_z": 1.5}}}
    frame = strategy.prepare(df1, df4, IND)
    trades, curve = backtest.simulate(frame, "breakout", cfg, SPOT, start_ms=0)
    assert trades and trades[0]["side"] == "long" and trades[0]["reason"] == "take_profit"
    assert trades[0]["r"] > 1.5 and curve[-1] > 1000
    m = backtest.metrics(trades, curve, 1000)
    assert m["trades"] == len(trades) and m["win_rate"] == 100.0


def test_trailing_stop_only_ratchets_in_favour():
    from binance_watcher.trading import trail_stop
    p = pos(stop=90.0, tp=float("inf"))
    p.extra = {"trail_atr": 2.0, "best": 100.0}
    trail_stop(p, bar(100, 110, 99, 108), atr=3.0)
    assert p.stop == pytest.approx(104.0)          # 110 - 2*3
    trail_stop(p, bar(108, 109, 100, 101), atr=5.0)
    assert p.stop == pytest.approx(104.0)          # 110 - 10 = 100 would loosen: ignored
    s = pos("short", stop=110.0, tp=float("-inf"))
    s.extra = {"trail_atr": 2.0, "best": 100.0}
    trail_stop(s, bar(100, 101, 90, 92), atr=3.0)
    assert s.stop == pytest.approx(96.0)


def test_trend_follow_waits_for_new_4h_close_and_has_no_target():
    p = {"lookback": 20, "stop_atr": 2.0, "trend_filter": True}
    base = {"close": 120, "open": 118, "atr": 1.0, "close_4h": 120, "ema_trend_4h": 100,
            "dc_high_20": 115, "dc_low_20": 90, "atr_4h": 4.0}
    prev = dict(base, close_time_4h=1)
    assert strategy.entry_signal(prev, dict(base, close_time_4h=1), "trend_follow", p, IND, True) is None
    e = strategy.entry_signal(prev, dict(base, close_time_4h=2), "trend_follow", p, IND, True)
    assert e.side == "long" and e.stop == pytest.approx(112.0) and e.take_profit == float("inf")
    down = dict(base, close=80, close_4h=80, ema_trend_4h=70, close_time_4h=2)  # below channel, 4h trend still up
    assert strategy.entry_signal(prev, down, "trend_follow", p, IND, True) is None
    e = strategy.entry_signal(prev, down, "trend_follow", dict(p, trend_filter=False), IND, True)
    assert e.side == "short"


def test_sentiment_filters():
    ok = strategy.sentiment_ok
    cur = {"fg": 15, "funding_3d": 0.02}
    assert ok("short", cur, {}) and ok("long", cur, {})                     # all filters off by default
    assert not ok("short", cur, {"fg_short_min": 20})                       # no short into extreme fear
    assert ok("long", cur, {"fg_short_min": 20})
    assert not ok("long", {"fg": 85}, {"fg_long_max": 80})
    assert not ok("long", cur, {"fg_confirm": True}) and ok("short", cur, {"fg_confirm": True})
    assert not ok("long", cur, {"funding_long_max": 0.015})                 # crowded longs
    assert not ok("short", {"funding_3d": -0.01}, {"funding_short_min": -0.002})
    assert ok("short", {"fg": float("nan")}, {"fg_short_min": 20})          # missing data: let it through


def test_sentiment_join_has_no_lookahead():
    from binance_watcher.sentiment import attach
    D = 86_400_000
    frame = pd.DataFrame({"close_time": [D + H - 1, 2 * D + H - 1]})
    fg = pd.DataFrame({"ts": [D + D, 2 * D + D], "fg": [10, 90]})            # already lagged by one day
    fu = pd.DataFrame({"ts": [D, 2 * D + 2 * H], "funding": [0.01, 0.05], "funding_3d": [0.01, 0.05]})
    out = attach(frame, fg, fu)
    assert pd.isna(out.loc[0, "fg"]) and out.loc[1, "fg"] == 10              # day-1 value only from day 2
    assert out.loc[1, "funding_3d"] == 0.01                                  # 0.05 settles after this bar


def test_plan_targets_r_and_structure():
    from binance_watcher.trading import plan_targets
    p = {"tp_mode": "r", "tp_r_levels": [1, 2, 3], "tp_fracs": [0.3, 0.3, 0.4]}
    assert plan_targets("long", 100, 95, {}, p) == [[105, 0.3], [110, 0.3], [115, 0.4]]
    assert plan_targets("short", 100, 105, {}, p)[0] == [95, 0.3]
    s = {"tp_mode": "structure", "tp_min_r": 1.0, "tp_fracs": [0.5, 0.5]}
    bar = {"res1": 103.0, "res2": 108.0, "res3": 120.0, "sup1": 97.0, "sup2": float("nan")}
    assert plan_targets("long", 100, 95, bar, s) == [[108, 0.5], [120, 0.5]]   # 103 is under 1R: skipped
    assert plan_targets("short", 100, 104, bar, s) == []                        # 97 is under 1R
    assert plan_targets("long", 100, 95, bar, {"tp_mode": "none"}) == []


def test_ladder_partials_breakeven_and_stop_priority():
    from binance_watcher.trading import advance
    from binance_watcher.strategy import entry_signal  # noqa: F401  (advance imports it lazily)
    p = pos(stop=95.0, tp=float("inf"), qty=3.0)
    p.extra = {"tps": [[105, 1 / 3], [110, 1 / 3]], "qty0": 3.0, "risk0": 15.0, "be": True, "trail_atr": 0}
    cur = dict(bar(101, 111, 100, 109), close_time=H)
    pos2, eq, closed, _ = advance(p, 1000, {}, cur, "t", {}, IND, FUT, 1, allow_entry=False)
    assert [t["reason"] for t in closed] == ["tp1", "tp2"]
    assert pos2.qty == pytest.approx(1.0) and pos2.stop == 100.0                # breakeven after tp1
    assert closed[0]["risk"] == pytest.approx(5.0) and closed[0]["r"] == pytest.approx(
        closed[0]["pnl"] / 5.0, abs=1e-3)
    assert eq == pytest.approx(1000 + sum(t["pnl"] for t in closed))
    # stop and target inside the same bar: the stop wins, no partial
    q = pos(stop=95.0, tp=float("inf"), qty=3.0)
    q.extra = {"tps": [[105, 0.5]], "qty0": 3.0, "risk0": 15.0, "be": False}
    _, _, closed, _ = advance(q, 1000, {}, dict(bar(100, 106, 94, 100), close_time=H), "t", {}, IND, FUT, 1,
                              allow_entry=False)
    assert [t["reason"] for t in closed] == ["stop"] and closed[0]["qty"] == 3.0


def test_swing_levels_are_only_known_after_confirmation():
    k = 2
    highs = [10, 11, 12, 20, 12, 11, 10, 10]
    f4 = pd.DataFrame({"high": highs, "low": [h - 1 for h in highs], "close": [9.5] * len(highs)})
    lv = strategy.swing_levels(f4, k=k)
    assert lv["res1"].iloc[:3 + k].isna().all()        # the 20 swing high (bar 3) is unknown until bar 5
    assert lv["res1"].iloc[3 + k] == 20


def test_adapt_rules():
    from binance_watcher.trading import adapt, trail_stop
    prev = {"close_time_4h": 1}
    base = {"close_time_4h": 2, "close": 120.0, "close_4h": 120.0, "atr_4h": 2.0, "ema_fast_4h": 115.0,
            "adx_4h": 35.0, "close_time": 2 * H}

    def mk():
        q = pos(stop=95.0, tp=float("inf"), qty=2.0)
        q.extra = {"trail_atr": 4.0, "best": 100.0}
        return q

    p = {"adx_strong": 30, "adx_weak": 20, "trail_atr_strong": 6.0, "trail_atr_weak": 2.0}
    q = mk(); adapt(q, prev, base, p, FUT); assert q.extra["k_now"] == 6.0
    q = mk(); adapt(q, prev, dict(base, adx_4h=15.0), p, FUT); assert q.extra["k_now"] == 2.0
    q = mk(); adapt(q, prev, dict(base, adx_4h=25.0), p, FUT); assert q.extra["k_now"] == 4.0
    q = mk(); adapt(q, {"close_time_4h": 2}, base, p, FUT); assert "k_now" not in q.extra   # not a 4h close
    trail_stop(q := mk(), bar(100, 121, 99, 120), 2.0)
    q.extra["k_now"] = 2.0; trail_stop(q, bar(120, 121, 119, 120), 2.0); assert q.stop == pytest.approx(117.0)

    c = {"crowd_trail_atr": 2.0, "crowd_funding_long": 0.02, "crowd_fg_long": 80}
    q = mk(); adapt(q, prev, dict(base, fg=85), c, FUT); assert q.extra["k_now"] == 2.0
    q = mk(); adapt(q, prev, dict(base, fg=50, funding_3d=0.01), c, FUT); assert q.extra["k_now"] == 4.0

    s = {"stretch_atr": 2.0, "stretch_frac": 0.5}                    # (120-115)/2 = 2.5 ATR stretched
    q = mk(); out = adapt(q, prev, base, s, FUT)
    assert [t["reason"] for t in out] == ["stretch"] and q.qty == pytest.approx(1.0)
    assert adapt(q, {"close_time_4h": 2}, dict(base, close_time_4h=3), s, FUT) == []   # only once


def test_events_calendar_and_guards():
    from binance_watcher.events import attach_events, event_ok, event_times_ms
    from binance_watcher.trading import event_guard
    ev = event_times_ms()
    assert len(ev) == 48 + 71 and (np.diff(ev) > 0).all()
    cpi = pd.Timestamp("2024-06-12 12:30", tz="UTC").value // 1_000_000   # 08:30 New York (EDT)
    fomc = pd.Timestamp("2024-06-12 18:00", tz="UTC").value // 1_000_000  # 14:00 New York, same day
    assert cpi in ev and fomc in ev
    f = attach_events(pd.DataFrame({"close_time": [cpi - 3 * H - 1, cpi + H - 1]}))
    assert f.loc[0, "next_event_ms"] == cpi and f.loc[0, "hours_to_event"] == pytest.approx(3, abs=0.01)
    assert f.loc[1, "next_event_ms"] == fomc and f.loc[1, "hours_since_event"] == pytest.approx(1, abs=0.01)
    r0, r1 = f.iloc[0].to_dict(), f.iloc[1].to_dict()
    assert not event_ok(r0, {"event_block_before": 12}) and event_ok(r0, {"event_block_before": 2})
    assert not event_ok(r1, {"event_block_after": 2}) and event_ok(r1, {})
    q = pos(stop=95.0, tp=float("inf"), qty=2.0)
    cur = dict(r0, close=100.0)
    out = event_guard(q, cur, {"event_exit_before": 4, "event_exit_frac": 0.5}, FUT)
    assert [t["reason"] for t in out] == ["event"] and q.qty == pytest.approx(1.0)
    assert event_guard(q, cur, {"event_exit_before": 4, "event_exit_frac": 0.5}, FUT) == []  # once per event


def test_pyramid_adds_only_when_risk_allows():
    from binance_watcher.trading import pyramid
    p = {"pyramid_max": 2, "pyramid_r": 1.0, "pyramid_frac": 0.5, "pyramid_risk_cap": 1.0}
    prev, cur = {"close_time_4h": 1}, {"close_time_4h": 2, "close": 106.0}
    q = pos(stop=95.0, tp=float("inf"), qty=2.0)          # risk0 = 10 (2 x 5)
    q.extra = {"qty0": 2.0, "risk0": 10.0}
    pyramid(q, prev, cur, p, FUT, 1000)                     # moved 6 >= 1R but stop still at 95: too risky
    assert q.qty == 2.0
    q.stop = 101.0                                          # trailing stop has moved up
    pyramid(q, prev, cur, p, FUT, 1000)
    assert q.qty == pytest.approx(3.0) and q.entry == pytest.approx((200 + 106) / 3)
    pyramid(q, prev, dict(cur, close=108.0), p, FUT, 1000)  # only 2 beyond the last add (< 1R = 5)
    assert q.qty == pytest.approx(3.0)
    pyramid(q, {"close_time_4h": 2}, dict(cur, close=120.0), p, FUT, 1000)   # not a signal-bar close
    assert q.qty == pytest.approx(3.0)


def test_low_priced_coin_prices_are_not_rounded():
    p = {"lookback": 20, "stop_atr": 2.0, "trend_filter": True}
    base = {"close": 0.15337, "open": 0.15, "atr": 0.001, "close_4h": 0.15337, "ema_trend_4h": 0.12,
            "dc_high_20": 0.15, "dc_low_20": 0.11, "atr_4h": 0.0042}
    e = strategy.entry_signal(dict(base, close_time_4h=1), dict(base, close_time_4h=2), "trend_follow", p, IND, True)
    assert e.price == 0.15337 and e.stop == pytest.approx(0.15337 - 0.0084)
    from binance_watcher.trading import trail_stop
    q = pos(entry=0.15337, stop=0.14497, tp=float("inf"))
    q.extra = {"trail_atr": 2.0, "best": 0.15337}
    trail_stop(q, bar(0.154, 0.16123, 0.153, 0.16), atr=0.002)
    assert q.stop == pytest.approx(0.15723)


def _sig_bar(**kw):
    b = {"close": 100.0, "open": 100.0, "atr": 1.0, "close_4h": 100.0, "ema_trend_4h": 90.0, "atr_4h": 2.0,
         "close_time_4h": 2, "adx_4h": 15.0, "bb_lo_4h": 102.0, "bb_hi_4h": 120.0, "bb_mid_4h": 110.0,
         "rsi_4h": 25.0, "funding_3d": 0.0, "prev_high_4h": 101.0, "prev_low_4h": 99.0}
    b.update(kw)
    return b


def test_range_revert_and_regime_switch():
    rp = {"max_adx": 20, "rsi_lo": 30, "rsi_hi": 70, "stop_atr": 1.5}
    prev = {"close_time_4h": 1}
    e = strategy.entry_signal(prev, _sig_bar(), "range_revert", rp, IND, True)
    assert e.side == "long" and e.kind == "range" and e.take_profit == 110.0 and e.stop == pytest.approx(97.0)
    assert strategy.entry_signal(prev, _sig_bar(adx_4h=30.0), "range_revert", rp, IND, True) is None
    assert strategy.entry_signal({"close_time_4h": 2}, _sig_bar(), "range_revert", rp, IND, True) is None
    sw = {"regime_adx": 25, "range": rp, "lookback": 20, "stop_atr": 2.0, "dc_high_20": 0}
    assert strategy.entry_signal(prev, _sig_bar(), "regime_switch", sw, IND, True).kind == "range"
    trend_bar = _sig_bar(adx_4h=30.0, dc_high_20=99.0, dc_low_20=80.0)
    assert strategy.entry_signal(prev, trend_bar, "regime_switch", sw, IND, True).kind == "trend"
    # A as a filter on trend_follow
    tf = {"lookback": 20, "stop_atr": 2.0, "regime_min_adx": 25}
    assert strategy.entry_signal(prev, dict(trend_bar, adx_4h=20.0), "trend_follow", tf, IND, True) is None
    assert strategy.entry_signal(prev, trend_bar, "trend_follow", tf, IND, True) is not None


def test_crowd_fade():
    fp = {"funding_hi": 0.02, "funding_lo": -0.005, "stop_atr": 1.5, "tp_r": 2.0}
    prev = {"close_time_4h": 1}
    e = strategy.entry_signal(prev, _sig_bar(funding_3d=0.03, close_4h=98.0, close=98.0), "crowd_fade", fp, IND, True)
    assert e.side == "short" and e.kind == "range" and e.take_profit == pytest.approx(98.0 - 6.0)
    assert strategy.entry_signal(prev, _sig_bar(funding_3d=0.03), "crowd_fade", fp, IND, True) is None  # no reversal
    e = strategy.entry_signal(prev, _sig_bar(funding_3d=-0.01, close_4h=102.0, close=102.0), "crowd_fade", fp, IND, True)
    assert e.side == "long"


def test_vol_scaled_risk_and_range_positions_skip_trend_tools():
    from binance_watcher.trading import vol_scaled_risk, advance
    p = {"vol_target": True, "vol_min": 0.5, "vol_max": 1.5}
    assert vol_scaled_risk(3.0, {"atr_pct_4h": 0.02, "atr_pct_med_4h": 0.02}, p) == pytest.approx(3.0)
    assert vol_scaled_risk(3.0, {"atr_pct_4h": 0.04, "atr_pct_med_4h": 0.02}, p) == pytest.approx(1.5)
    assert vol_scaled_risk(3.0, {"atr_pct_4h": 0.005, "atr_pct_med_4h": 0.02}, p) == pytest.approx(4.5)
    assert vol_scaled_risk(3.0, {"atr_pct_4h": 0.04, "atr_pct_med_4h": 0.02}, {}) == 3.0
    rp = {"max_adx": 20, "rsi_lo": 30, "rsi_hi": 70, "stop_atr": 1.5, "trail_atr": 4.0, "pyramid_max": 2,
          "pyramid_r": 1.0, "pyramid_frac": 0.5, "range_max_bars": 72, "max_bars": 2160}
    q, _, _, opened = advance(None, 1000, {"close_time_4h": 1}, dict(_sig_bar(), high=100.5, low=99.5, close_time=H),
                              "range_revert", rp, IND, FUT, 3.0)
    assert opened and q.extra["trail_atr"] == 0 and q.extra["kind"] == "range" and q.max_bars == 72


def test_dca_averages_down_once_on_signal_and_sets_tp():
    from binance_watcher.trading import dca
    p = {"dca_max": 1, "dca_signal": "rsi", "dca_rsi": 30, "dca_trigger_r": 0.5, "dca_tp_pct": 0.01,
         "dca_frac": 1.0, "dca_risk_cap": 1.2}
    q = pos(stop=95.0, tp=float("inf"), qty=2.0)          # entry 100, risk0 = 10 (2 x 5)
    q.extra = {"qty0": 2.0, "risk0": 10.0}
    prev = {"high": 99.0, "low": 97.0}
    dca(q, prev, {"close": 98.5, "rsi": 20}, p, FUT, 1000)  # only 0.3R against: wait
    assert q.qty == 2.0
    dca(q, prev, {"close": 97.0, "rsi": 45}, p, FUT, 1000)  # 0.6R against but no signal
    assert q.qty == 2.0
    dca(q, prev, {"close": 97.0, "rsi": 25}, p, FUT, 1000)
    fill = 97.0 * (1 + FUT.slippage)
    # room = 1.2 x 10 - 2 x 5 = 2; extra loss per unit at the stop = fill - 95 = 2 -> add 1.0 (< planned 2.0)
    add = 2.0 / (fill - 95.0)
    assert q.qty == pytest.approx(2.0 + add)
    assert q.qty * (q.entry - q.stop) == pytest.approx(12.0)          # total risk capped at 1.2R
    assert q.take_profit == pytest.approx(q.entry * 1.01)
    n = q.qty
    dca(q, prev, {"close": 96.0, "rsi": 10}, p, FUT, 1000)            # only once
    assert q.qty == n


def test_dca_skips_winners_and_short_mirror():
    from binance_watcher.trading import dca
    p = {"dca_max": 1, "dca_signal": "none", "dca_trigger_r": 0.5, "dca_tp_pct": 0.01, "dca_risk_cap": 2.0}
    w = pos(stop=95.0, tp=float("inf"), qty=2.0)
    w.extra = {"qty0": 2.0, "risk0": 10.0, "adds": 1}                  # already pyramided: a winner
    dca(w, {}, {"close": 97.0}, p, FUT, 1000)
    assert w.qty == 2.0
    s = Position("trend_follow", "short", 0, 100.0, 105.0, float("-inf"), 2.0, 10.0, 2160)
    s.extra = {"qty0": 2.0, "risk0": 10.0}
    dca(s, {}, {"close": 103.0}, p, FUT, 1000)
    assert s.qty == pytest.approx(4.0) and s.entry > 100.0
    assert s.take_profit == pytest.approx(s.entry * 0.99)


def test_dca_take_profit_closes_whole_position_through_advance():
    from binance_watcher.trading import check_exit
    q = pos(stop=95.0, tp=float("inf"), qty=2.0)
    q.take_profit = 99.5
    ex = check_exit(q, {"open": 98.0, "high": 99.6, "low": 97.5, "close": 99.0}, 5)
    assert ex == (99.5, "take_profit")


def test_entry_day_filter_weekends_and_us_holidays():
    from binance_watcher.trading import entry_day_ok, us_market_holidays
    import datetime as dt
    ms = lambda y, m, d, h=0: int(dt.datetime(y, m, d, h, tzinfo=dt.timezone.utc).timestamp() * 1000) - 1
    weekdays = {"entry_days": [0, 1, 2, 3, 4], "holidays_as_weekend": True}
    assert entry_day_ok(ms(2026, 12, 2, 12), weekdays)            # Wednesday
    assert not entry_day_ok(ms(2026, 12, 5, 12), weekdays)        # Saturday
    assert not entry_day_ok(ms(2026, 11, 26, 12), weekdays)       # Thanksgiving (Thursday)
    assert not entry_day_ok(ms(2026, 12, 25, 6), weekdays)        # Christmas (Friday)
    assert entry_day_ok(ms(2026, 12, 25, 6), {"entry_days": [0, 1, 2, 3, 4]})   # holidays not counted
    # a bar closing at Saturday 00:00 UTC is a Saturday entry; +7h it is Saturday 07:00 in Vietnam
    assert not entry_day_ok(ms(2026, 12, 5, 0), weekdays)
    # Friday 18:00 UTC = Saturday 01:00 in Vietnam
    assert entry_day_ok(ms(2026, 12, 4, 18), weekdays)
    assert not entry_day_ok(ms(2026, 12, 4, 18), {**weekdays, "entry_utc_offset": 7})
    weekend_only = {"entry_days": [5, 6], "holidays_as_weekend": True}
    assert entry_day_ok(ms(2026, 11, 26, 12), weekend_only) and not entry_day_ok(ms(2026, 12, 2, 12), weekend_only)
    assert dt.date(2025, 4, 18) in us_market_holidays()           # Good Friday 2025
    assert entry_day_ok(ms(2026, 12, 5, 12), {})                   # no filter configured
