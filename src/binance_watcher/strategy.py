"""Rule-based entry strategies on 1h bars with a 4h trend filter.

Every rule only looks at the current closed bar and the one before it, plus the most
recent *closed* 4h bar, so the same code drives the backtest and the live paper trader
without look-ahead.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import indicators

STRATEGIES = ("trend_pullback", "breakout", "mean_reversion", "trend_follow",
              "range_revert", "regime_switch", "crowd_fade")
DONCHIAN = (20, 40, 60, 100)   # 4h channel lengths available to trend_follow


@dataclass
class Entry:
    strategy: str
    side: str          # long | short
    price: float       # reference price: close of the signal bar
    stop: float
    take_profit: float
    reason: str
    kind: str = "trend"  # "trend": trailing stop / ladder / pyramiding apply; "range": fixed stop + target only


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Wilder's ADX (trend strength, 0-100; above ~25 = strong trend)."""
    h, l, c = df["high"], df["low"], df["close"]
    up, down = h.diff(), -l.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    a = 1 / n
    atr_ = tr.ewm(alpha=a, adjust=False, min_periods=n).mean()
    plus_di = 100 * plus_dm.ewm(alpha=a, adjust=False, min_periods=n).mean() / atr_
    minus_di = 100 * minus_dm.ewm(alpha=a, adjust=False, min_periods=n).mean() / atr_
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return dx.ewm(alpha=a, adjust=False, min_periods=n).mean()


def swing_levels(f4: pd.DataFrame, k: int = 5, keep: int = 3) -> pd.DataFrame:
    """For each 4h bar: the `keep` nearest confirmed swing highs above its close (res1..) and
    swing lows below it (sup1..). A swing high at bar j (highest of j-k..j+k) only becomes known
    at bar j+k, so nothing here uses future data."""
    hi, lo, cl = f4["high"].to_numpy(), f4["low"].to_numpy(), f4["close"].to_numpy()
    highs: list[float] = []
    lows: list[float] = []
    res = [[float("nan")] * keep for _ in range(len(f4))]
    sup = [[float("nan")] * keep for _ in range(len(f4))]
    for t in range(len(f4)):
        j = t - k
        if j >= k:
            if hi[j] == hi[j - k:t + 1].max():
                highs.append(hi[j])
            if lo[j] == lo[j - k:t + 1].min():
                lows.append(lo[j])
            highs, lows = highs[-200:], lows[-200:]
        above = sorted({h for h in highs if h > cl[t]})[:keep]
        below = sorted({x for x in lows if x < cl[t]}, reverse=True)[:keep]
        res[t][:len(above)] = above
        sup[t][:len(below)] = below
    out = pd.DataFrame(res, columns=[f"res{i + 1}" for i in range(keep)], index=f4.index)
    return out.join(pd.DataFrame(sup, columns=[f"sup{i + 1}" for i in range(keep)], index=f4.index))


def prepare(df1h: pd.DataFrame, df4h: pd.DataFrame, ind_cfg: dict) -> pd.DataFrame:
    """1h indicator frame with the latest closed 4h bar's values joined as *_4h columns."""
    f1 = indicators.compute(df1h, ind_cfg).sort_values("close_time")
    f4 = indicators.compute(df4h, ind_cfg)
    for n in DONCHIAN:  # channel of the n 4h bars *before* the current one
        f4[f"dc_high_{n}"] = f4["high"].shift(1).rolling(n).max()
        f4[f"dc_low_{n}"] = f4["low"].shift(1).rolling(n).min()
    f4 = f4.join(swing_levels(f4))
    f4["adx"] = adx(f4)
    mid, sd = f4["close"].rolling(20).mean(), f4["close"].rolling(20).std(ddof=0)
    f4["bb_mid"], f4["bb_lo"], f4["bb_hi"] = mid, mid - 2 * sd, mid + 2 * sd
    f4["atr_pct"] = f4["atr"] / f4["close"]
    f4["atr_pct_med"] = f4["atr_pct"].rolling(180, min_periods=60).median()
    f4["prev_high"], f4["prev_low"] = f4["high"].shift(1), f4["low"].shift(1)
    f4 = f4[["close_time", "close", "ema_fast", "ema_slow", "ema_trend", "atr", "adx", "rsi",
             "bb_mid", "bb_lo", "bb_hi", "atr_pct", "atr_pct_med", "prev_high", "prev_low"]
            + [f"dc_{k}_{n}" for n in DONCHIAN for k in ("high", "low")]
            + [f"{k}{i}" for k in ("res", "sup") for i in (1, 2, 3)]]
    f4 = f4.rename(columns={"close_time": "close_time_4h", "close": "close_4h", "atr": "atr_4h",
                            "ema_fast": "ema_fast_4h", "ema_slow": "ema_slow_4h",
                            "ema_trend": "ema_trend_4h", "adx": "adx_4h", "rsi": "rsi_4h",
                            "bb_mid": "bb_mid_4h", "bb_lo": "bb_lo_4h", "bb_hi": "bb_hi_4h",
                            "atr_pct": "atr_pct_4h", "atr_pct_med": "atr_pct_med_4h",
                            "prev_high": "prev_high_4h", "prev_low": "prev_low_4h"})
    # A 4h bar is usable once it has closed, i.e. its close_time <= the 1h bar's close_time.
    return pd.merge_asof(f1, f4.sort_values("close_time_4h"), left_on="close_time",
                         right_on="close_time_4h", direction="backward").reset_index(drop=True)


def _ok(*vals) -> bool:
    return all(v is not None and not pd.isna(v) for v in vals)


def _levels(side: str, price: float, atr: float, p: dict) -> tuple[float, float]:
    risk = p["stop_atr"] * atr
    if side == "long":
        return price - risk, price + p["tp_r"] * risk
    return price + risk, price - p["tp_r"] * risk


def _num(v) -> float | None:
    return None if v is None or pd.isna(v) else float(v)


def sentiment_ok(side: str, cur: dict, p: dict) -> bool:
    from .events import event_ok
    if not event_ok(cur, p):
        return False
    return _sentiment_ok(side, cur, p)


def _sentiment_ok(side: str, cur: dict, p: dict) -> bool:
    """Optional sentiment filters. Each is off unless its key is set in the strategy params;
    a filter whose data is missing on this bar lets the trade through.

    fg_long_max / fg_short_min     : no long above / no short below this Fear & Greed value
    fg_confirm                     : long only if F&G >= 50, short only if F&G <= 50
    funding_long_max / funding_short_min : no long / short when the 3-day avg funding (%/8h)
                                     is above / below this (the crowd is already on that side)
    """
    fg, fund = _num(cur.get("fg")), _num(cur.get("funding_3d"))
    long = side == "long"
    if fg is not None:
        if long and p.get("fg_long_max") is not None and fg > p["fg_long_max"]:
            return False
        if not long and p.get("fg_short_min") is not None and fg < p["fg_short_min"]:
            return False
        if p.get("fg_confirm") and ((long and fg < 50) or (not long and fg > 50)):
            return False
    if fund is not None:
        if long and p.get("funding_long_max") is not None and fund > p["funding_long_max"]:
            return False
        if not long and p.get("funding_short_min") is not None and fund < p["funding_short_min"]:
            return False
    return True


def entry_signal(prev: dict, cur: dict, name: str, p: dict, ind_cfg: dict,
                 allow_short: bool) -> Entry | None:
    """Entry for the bar `cur` (a closed 1h row from prepare()), or None."""
    c, o = cur["close"], cur["open"]
    if not _ok(c, cur["atr"], cur["close_4h"], cur["ema_trend_4h"]) or cur["atr"] <= 0:
        return None
    up_4h = cur["close_4h"] > cur["ema_trend_4h"]
    side = reason = None

    if name == "trend_pullback":
        if not _ok(cur["ema_fast"], cur["ema_slow"], cur["rsi"], prev.get("ema_fast")):
            return None
        if (up_4h and cur["ema_fast"] > cur["ema_slow"] and prev["low"] <= prev["ema_fast"]
                and c > cur["ema_fast"] and c > o and p["rsi_min_long"] <= cur["rsi"] <= p["rsi_max_long"]):
            side, reason = "long", "Xu hướng 4h tăng, giá chỉnh về EMA nhanh rồi đóng nến bật lên"
        elif (allow_short and not up_4h and cur["ema_fast"] < cur["ema_slow"]
              and prev["high"] >= prev["ema_fast"] and c < cur["ema_fast"] and c < o
              and p["rsi_min_short"] <= cur["rsi"] <= p["rsi_max_short"]):
            side, reason = "short", "Xu hướng 4h giảm, giá hồi lên EMA nhanh rồi đóng nến quay xuống"

    elif name == "breakout":
        if not _ok(cur["range_high"], cur["range_low"], cur["volume_z"], cur["ema_slow_4h"],
                   prev.get("range_high"), prev.get("range_low")):
            return None
        vol_ok = cur["volume_z"] >= p["min_volume_z"]
        if vol_ok and c > cur["range_high"] and prev["close"] <= prev["range_high"] and cur["close_4h"] > cur["ema_slow_4h"]:
            side, reason = "long", "Phá đỉnh biên độ kèm khối lượng lớn, 4h trên EMA chậm"
        elif (allow_short and vol_ok and c < cur["range_low"] and prev["close"] >= prev["range_low"]
              and cur["close_4h"] < cur["ema_slow_4h"]):
            side, reason = "short", "Phá đáy biên độ kèm khối lượng lớn, 4h dưới EMA chậm"

    elif name == "mean_reversion":
        if not _ok(cur["rsi"], prev.get("rsi")):
            return None
        os_, ob = ind_cfg["rsi_oversold"], ind_cfg["rsi_overbought"]
        trend_ok_long = up_4h or not p["require_trend"]
        trend_ok_short = (not up_4h) or not p["require_trend"]
        if trend_ok_long and prev["rsi"] < os_ <= cur["rsi"]:
            side, reason = "long", "RSI thoát vùng quá bán"
        elif allow_short and trend_ok_short and prev["rsi"] > ob >= cur["rsi"]:
            side, reason = "short", "RSI thoát vùng quá mua"
    elif name == "regime_switch":
        # Trend regime (signal-TF ADX >= regime_adx): trend_follow. Otherwise: range_revert.
        a = cur.get("adx_4h")
        if not _ok(a):
            return None
        if a >= p["regime_adx"]:
            return entry_signal(prev, cur, "trend_follow", p, ind_cfg, allow_short)
        return entry_signal(prev, cur, "range_revert", p["range"], ind_cfg, allow_short)
    elif name in ("range_revert", "crowd_fade"):
        atr4 = cur.get("atr_4h")
        if cur["close_time_4h"] == prev.get("close_time_4h") or not _ok(atr4) or atr4 <= 0:
            return None
        c4 = cur["close_4h"]
        if name == "range_revert":
            # Sideways market (low ADX): fade a close outside the 2-sigma band back to its middle.
            a, lo_, hi_, mid, r = (cur.get(k) for k in ("adx_4h", "bb_lo_4h", "bb_hi_4h", "bb_mid_4h", "rsi_4h"))
            if not _ok(a, lo_, hi_, mid, r) or a >= p["max_adx"]:
                return None
            if c4 < lo_ and r <= p["rsi_lo"]:
                side, reason, tp = "long", "Đi ngang: đóng dưới dải Bollinger, kỳ vọng về giữa", mid
            elif allow_short and c4 > hi_ and r >= p["rsi_hi"]:
                side, reason, tp = "short", "Đi ngang: đóng trên dải Bollinger, kỳ vọng về giữa", mid
        else:
            # Crowd fade: funding very one-sided and the bar closes back through the previous bar.
            f, ph, pl = cur.get("funding_3d"), cur.get("prev_high_4h"), cur.get("prev_low_4h")
            if not _ok(f, ph, pl):
                return None
            risk = p["stop_atr"] * atr4
            if allow_short and f >= p["funding_hi"] and c4 < pl:
                side, reason, tp = "short", f"Phe long quá đông (funding {f:.4f}%), giá quay đầu", c4 - p["tp_r"] * risk
            elif f <= p["funding_lo"] and c4 > ph:
                side, reason, tp = "long", f"Phe short quá đông (funding {f:.4f}%), giá quay đầu", c4 + p["tp_r"] * risk
        if side is None:
            return None
        risk = p["stop_atr"] * atr4
        stop = c - risk if side == "long" else c + risk
        if (side == "long" and tp <= c) or (side == "short" and tp >= c):
            return None
        return Entry(name, side, float(c), float(stop), float(tp), reason, kind="range")
    elif name == "trend_follow":
        # Acts only on the 1h bar where a new 4h bar has just closed (its close == this close).
        n = int(p["lookback"])
        hi, lo, atr4 = cur.get(f"dc_high_{n}"), cur.get(f"dc_low_{n}"), cur.get("atr_4h")
        if cur["close_time_4h"] == prev.get("close_time_4h") or not _ok(hi, lo, atr4) or atr4 <= 0:
            return None
        if p.get("regime_min_adx") is not None and not (_ok(cur.get("adx_4h")) and cur["adx_4h"] >= p["regime_min_adx"]):
            return None  # A (filter form): skip breakouts while the market is not trending
        trend = p.get("trend_filter", True)
        if cur["close_4h"] > hi and (up_4h or not trend):
            side, reason = "long", f"4h đóng trên đỉnh {n} nến (theo xu hướng)"
        elif allow_short and cur["close_4h"] < lo and ((not up_4h) or not trend):
            side, reason = "short", f"4h đóng dưới đáy {n} nến (theo xu hướng)"
        if side is None or not sentiment_ok(side, cur, p):
            return None
        risk = p["stop_atr"] * atr4
        stop = c - risk if side == "long" else c + risk
        tp = float("inf") if side == "long" else float("-inf")  # no target: the trailing stop exits
        return Entry(name, side, float(c), float(stop), tp, reason)
    else:
        raise ValueError(f"unknown strategy {name!r}")

    if side is None or not sentiment_ok(side, cur, p):
        return None
    stop, tp = _levels(side, c, cur["atr"], p)
    return Entry(name, side, float(c), float(stop), float(tp), reason)  # no rounding: coins under $1 need every digit
