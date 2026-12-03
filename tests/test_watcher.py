import numpy as np
import pandas as pd
import pytest

from binance_watcher import indicators, merge_bar, signals

CFG = {
    "ema_fast": 3, "ema_slow": 5, "ema_trend": 10, "rsi_period": 14,
    "rsi_overbought": 70, "rsi_oversold": 30, "atr_period": 3,
    "breakout_lookback": 5, "volume_window": 10, "volume_z_threshold": 3.0,
}


def frame(closes, volumes=None, spread=1.0):
    closes = np.asarray(closes, dtype=float)
    n = len(closes)
    opens = np.r_[closes[0], closes[:-1]]
    return pd.DataFrame({
        "open_time": np.arange(n) * 60_000,
        "open": opens,
        "high": np.maximum(opens, closes) + spread,
        "low": np.minimum(opens, closes) - spread,
        "close": closes,
        "volume": np.ones(n) * 10 if volumes is None else np.asarray(volumes, dtype=float),
        "close_time": np.arange(n) * 60_000 + 59_999,
    })


def types(df):
    return {s.type for s in signals.detect(indicators.compute(df, CFG), "BTCUSDT", "1m", CFG)}


def test_rsi_matches_wilder_reference():
    # Classic Wilder example series. The first RSI(14) needs 14 price changes (15 closes);
    # 70.46 is the hand-computed SMA-seeded value.
    closes = [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08,
              45.89, 46.03, 45.61, 46.28, 46.28, 46.00]
    r = indicators.rsi(pd.Series(closes), 14)
    assert r.iloc[14] == pytest.approx(70.46, abs=0.01)
    assert r.iloc[:14].isna().all()
    # Next bar uses Wilder smoothing: (prev_avg * 13 + x) / 14.
    d = np.diff(closes)
    g, l = d[:14].clip(min=0).mean(), (-d[:14]).clip(min=0).mean()
    g, l = (g * 13 + max(d[14], 0)) / 14, (l * 13 + max(-d[14], 0)) / 14
    assert r.iloc[15] == pytest.approx(100 - 100 / (1 + g / l), abs=1e-9)


def test_rsi_bounds_on_monotonic_series():
    assert indicators.rsi(pd.Series(range(1, 40), dtype=float), 14).iloc[-1] == 100
    assert indicators.rsi(pd.Series(range(40, 1, -1), dtype=float), 14).iloc[-1] == 0


def test_breakout_up_fires_only_on_first_close_above_range():
    closes = [100] * 20 + [110]
    assert "BREAKOUT_UP" in types(frame(closes))
    assert "BREAKOUT_UP" not in types(frame(closes + [112]))  # already above on the previous bar


def test_breakout_down():
    assert "BREAKOUT_DOWN" in types(frame([100] * 20 + [90]))


def test_ema_cross_up_and_down():
    down_then_up = list(np.linspace(120, 100, 15)) + [104, 108]
    sigs = set()
    df = frame(down_then_up)
    for end in range(3, len(df) + 1):
        sigs |= types(df.iloc[:end])
    assert "EMA_CROSS_UP" in sigs
    up_then_down = list(np.linspace(100, 120, 15)) + [116, 112]
    sigs = set()
    df = frame(up_then_down)
    for end in range(3, len(df) + 1):
        sigs |= types(df.iloc[:end])
    assert "EMA_CROSS_DOWN" in sigs


def test_volume_spike():
    vols = [10, 11, 9, 10, 12, 8, 10, 11, 9, 10, 10, 60]
    assert "VOLUME_SPIKE" in types(frame([100] * 11 + [101], vols))
    assert "VOLUME_SPIKE" not in types(frame([100] * 12, [10] * 11 + [11]))


def test_flat_market_has_no_signals():
    assert types(frame([100.0] * 40)) == set()


def test_cooldown():
    cd = signals.Cooldown(3)
    assert cd.allow("1h", "X", 10)
    assert not cd.allow("1h", "X", 12)
    assert cd.allow("1h", "Y", 12)       # other type unaffected
    assert cd.allow("4h", "X", 12)       # other interval unaffected
    assert cd.allow("1h", "X", 13)


def test_merge_bar_appends_replaces_and_trims():
    df = frame([1, 2, 3])
    new = {"open_time": 3 * 60_000, "open": 3, "high": 5, "low": 2, "close": 4, "volume": 1,
           "close_time": 3 * 60_000 + 59_999}
    out = merge_bar(df, new, keep=3)
    assert list(out["close"]) == [2, 3, 4]
    dup = dict(new, close=9)
    out2 = merge_bar(out, dup, keep=3)
    assert list(out2["close"]) == [2, 3, 9]
