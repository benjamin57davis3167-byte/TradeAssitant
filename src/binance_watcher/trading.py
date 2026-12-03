"""Position sizing, fills and exits shared by the backtest and the paper trader."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache

HOUR_MS = 3_600_000


@dataclass
class Market:
    name: str              # spot | futures
    fee_rate: float        # per side, on notional
    slippage: float        # fraction of price, applied against us on market fills
    leverage: float        # spot is 1
    funding_rate_8h: float # assumed average funding; longs pay, shorts receive (futures only)

    @property
    def allow_short(self) -> bool:
        return self.name == "futures"

    @classmethod
    def from_cfg(cls, name: str, cfg: dict) -> "Market":
        m = cfg["markets"][name]
        return cls(name, m["fee_rate"], m["slippage"], 1.0 if name == "spot" else m["leverage"],
                   m.get("funding_rate_8h", 0.0) if name == "futures" else 0.0)


@dataclass
class Position:
    strategy: str
    side: str
    opened_at: int         # close_time (ms) of the signal bar
    entry: float           # fill price
    stop: float
    take_profit: float
    qty: float
    risk_usdt: float       # planned loss if the stop fills at its price
    max_bars: int          # time stop, counted in signal-timeframe hours
    reason: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def size_position(equity: float, risk_pct: float, entry: float, stop: float,
                  market: Market) -> tuple[float, float]:
    """(qty, risk_usdt). Quantity risks `risk_pct` of equity, capped by available notional."""
    dist = abs(entry - stop)
    if dist <= 0 or equity <= 0:
        return 0.0, 0.0
    qty = equity * risk_pct / 100 / dist
    max_qty = equity * market.leverage / entry
    qty = min(qty, max_qty)
    return qty, qty * dist


def entry_fill(side: str, price: float, market: Market) -> float:
    return price * (1 + market.slippage) if side == "long" else price * (1 - market.slippage)


def check_exit(pos: Position, bar: dict, hours_held: float) -> tuple[float, str] | None:
    """Exit (price, reason) for one bar after entry. Stop wins if both levels are inside the bar."""
    long = pos.side == "long"
    o, h, l = bar["open"], bar["high"], bar["low"]
    if long and l <= pos.stop:
        return (min(o, pos.stop), "stop")      # gap below the stop fills at the open
    if not long and h >= pos.stop:
        return (max(o, pos.stop), "stop")
    if long and h >= pos.take_profit:
        return (pos.take_profit, "take_profit")
    if not long and l <= pos.take_profit:
        return (pos.take_profit, "take_profit")
    if hours_held >= pos.max_bars:
        return (bar["close"], "time")
    return None


def trail_stop(pos: Position, bar: dict, atr: float | None) -> None:
    """Chandelier trailing stop, updated after a bar closes: best extreme since entry -/+ k*ATR.

    Only ratchets in the trade's favour. No-op unless the position carries extra['trail_atr'].
    """
    k = pos.extra.get("k_now") or pos.extra.get("trail_atr")
    if not k or atr is None or not atr > 0:
        return
    if pos.side == "long":
        pos.extra["best"] = max(pos.extra.get("best", pos.entry), bar["high"])
        pos.stop = max(pos.stop, pos.extra["best"] - k * atr)
    else:
        pos.extra["best"] = min(pos.extra.get("best", pos.entry), bar["low"])
        pos.stop = min(pos.stop, pos.extra["best"] + k * atr)


def _valid(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def plan_targets(side: str, entry: float, stop: float, bar: dict, p: dict) -> list[list[float]]:
    """Take-profit ladder [[price, fraction_of_original_qty], ...], nearest first.

    tp_mode = "none"      : no ladder (exit by stop / trailing stop only)
            = "r"         : targets at entry +/- k*R for k in tp_r_levels (R = entry-stop distance)
            = "structure" : targets at the nearest 4h swing highs (long) / swing lows (short)
                            at least tp_min_r*R away; levels that do not exist are skipped and
                            their share stays on the runner.
    tp_fracs: share of the original quantity closed at each target; the rest (if any) rides on
    the stop / trailing stop.
    """
    mode = p.get("tp_mode", "none")
    fracs = list(p.get("tp_fracs") or [])
    r = abs(entry - stop)
    sgn = 1 if side == "long" else -1
    if mode == "r":
        levels = [entry + sgn * k * r for k in p["tp_r_levels"]]
    elif mode == "structure":
        keys = ("res1", "res2", "res3") if side == "long" else ("sup1", "sup2", "sup3")
        vals = [float(bar[k]) for k in keys if _valid(bar.get(k))]
        levels = sorted({v for v in vals if sgn * (v - entry) >= p.get("tp_min_r", 1.0) * r},
                        key=lambda v: sgn * (v - entry))
    else:
        return []
    return [[float(lv), f] for lv, f in zip(levels, fracs)]


def take_partials(pos: Position, bar: dict, market: Market) -> list[dict]:
    """Fill every ladder target the bar reached (limit orders, no slippage). Mutates pos."""
    out = []
    tps = pos.extra.get("tps") or []
    long = pos.side == "long"
    for i, tp in enumerate(tps):
        price, frac = tp[0], tp[1]
        if len(tp) > 2 or pos.qty <= 0:        # already filled
            continue
        if not ((long and bar["high"] >= price) or (not long and bar["low"] <= price)):
            break                               # targets are ordered: farther ones not reached either
        qty = min(pos.extra["qty0"] * frac, pos.qty)
        risk = pos.extra["risk0"] * qty / pos.extra["qty0"]
        out.append(close_position(replace(pos, qty=qty, risk_usdt=risk), price, f"tp{i + 1}",
                                  bar["close_time"], market))
        pos.qty -= qty
        pos.risk_usdt -= risk
        tp.append(1)                            # mark filled
        if i == 0 and pos.extra.get("be"):
            pos.stop = max(pos.stop, pos.entry) if long else min(pos.stop, pos.entry)
    return out


def adapt(pos: Position, prev: dict, cur: dict, p: dict, market: Market) -> list[dict]:
    """Flexible exit management, re-evaluated each time a 4h bar closes. Each rule is off unless
    its key is set. Sets pos.extra['k_now'] (the trailing-stop width used until the next 4h close)
    and may close part of the position at market. Returns the closed slices.

    adx_strong / adx_weak  : 4h ADX at/above adx_strong -> trail with trail_atr_strong (let it run);
                             below adx_weak -> trail with trail_atr_weak (trend fading, protect profit)
    stretch_atr            : price this many 4h ATRs beyond the 4h fast EMA in the trade's direction
                             -> close stretch_frac of what is left (once per position)
    crowd_trail_atr        : the crowd is already on our side -> trail with this (tighter) width.
                             long:  funding_3d > crowd_funding_long  or F&G > crowd_fg_long
                             short: funding_3d < crowd_funding_short or F&G < crowd_fg_short
    """
    if cur.get("close_time_4h") == prev.get("close_time_4h"):
        return []
    long = pos.side == "long"
    sgn = 1 if long else -1
    base = pos.extra.get("trail_atr") or 0
    k = base
    adx_ = cur.get("adx_4h")
    if p.get("adx_strong") is not None and _valid(adx_) and base:
        if adx_ >= p["adx_strong"]:
            k = p["trail_atr_strong"]
        elif adx_ < p["adx_weak"]:
            k = p["trail_atr_weak"]
    if p.get("crowd_trail_atr") and base:
        fund, fg = cur.get("funding_3d"), cur.get("fg")
        if long:
            crowded = ((_valid(fund) and fund > p.get("crowd_funding_long", math.inf))
                       or (_valid(fg) and fg > p.get("crowd_fg_long", math.inf)))
        else:
            crowded = ((_valid(fund) and fund < p.get("crowd_funding_short", -math.inf))
                       or (_valid(fg) and fg < p.get("crowd_fg_short", -math.inf)))
        if crowded:
            k = min(k, p["crowd_trail_atr"])
    pos.extra["k_now"] = k
    out = []
    atr4, ema4 = cur.get("atr_4h"), cur.get("ema_fast_4h")
    if (p.get("stretch_atr") and not pos.extra.get("stretch_done") and _valid(atr4) and _valid(ema4)
            and atr4 > 0 and sgn * (cur["close_4h"] - ema4) / atr4 >= p["stretch_atr"]):
        qty = pos.qty * p["stretch_frac"]
        risk = pos.risk_usdt * p["stretch_frac"]
        out.append(close_position(replace(pos, qty=qty, risk_usdt=risk), cur["close"], "stretch",
                                  cur["close_time"], market))
        pos.qty -= qty
        pos.risk_usdt -= risk
        pos.extra["stretch_done"] = True
    return out


def event_guard(pos: Position, cur: dict, p: dict, market: Market) -> list[dict]:
    """Before a scheduled macro event: close event_exit_frac of the position at market once,
    on the last bar that closes within event_exit_before hours of the event."""
    h = p.get("event_exit_before")
    ev = cur.get("next_event_ms")
    if not h or cur.get("hours_to_event", math.inf) > h or pos.extra.get("event_done") == ev:
        return []
    pos.extra["event_done"] = ev
    frac = p.get("event_exit_frac", 1.0)
    qty, risk = pos.qty * frac, pos.risk_usdt * frac
    t = close_position(replace(pos, qty=qty, risk_usdt=risk), cur["close"], "event", cur["close_time"], market)
    pos.qty -= qty
    pos.risk_usdt -= risk
    return [t]


def pyramid(pos: Position, prev: dict, cur: dict, p: dict, market: Market, equity: float) -> None:
    """Add to a winning position at a signal-bar close (off unless pyramid_max is set).

    Adds pyramid_frac x the initial quantity each time the close has moved pyramid_r x the
    initial stop distance beyond the last fill, up to pyramid_max adds, and only if the total
    loss at the current stop would stay <= pyramid_risk_cap x the initial risk (the trailing stop
    has to have moved first). Total notional stays under equity x leverage.
    """
    if not p.get("pyramid_max") or cur.get("close_time_4h") == prev.get("close_time_4h"):
        return
    ex = pos.extra
    if ex.get("kind") == "range":
        return
    if ex.get("adds", 0) >= p["pyramid_max"] or not ex.get("qty0") or ex.get("dcas"):
        return
    long = pos.side == "long"
    sgn = 1 if long else -1
    r0 = ex["risk0"] / ex["qty0"]                     # initial stop distance in price
    last = ex.get("last_add", pos.entry)
    if sgn * (cur["close"] - last) < p["pyramid_r"] * r0:
        return
    fill = entry_fill(pos.side, cur["close"], market)
    add = ex["qty0"] * p["pyramid_frac"]
    qty = pos.qty + add
    avg = (pos.entry * pos.qty + fill * add) / qty
    risk_at_stop = qty * sgn * (avg - pos.stop)       # <= 0 means the stop already locks profit
    if risk_at_stop > p.get("pyramid_risk_cap", 1.0) * ex["risk0"]:
        return
    if qty * fill > equity * market.leverage:
        return
    pos.entry, pos.qty = avg, qty
    ex["adds"] = ex.get("adds", 0) + 1
    ex["last_add"] = fill


def _dca_signal(side: str, prev: dict, cur: dict, p: dict) -> bool:
    """'Good signal' to average down. Rules (dca_signal):
    none       always
    rsi        1h RSI <= dca_rsi (long) / >= 100 - dca_rsi (short)
    bounce     signal-TF trend still intact (close vs EMA200) and the 1h bar closes beyond the
               previous 1h high (long) / low (short)
    rsi_trend  rsi rule and trend still intact"""
    rule = p.get("dca_signal", "none")
    long = side == "long"
    lvl = p.get("dca_rsi", 30)
    rsi_ok = _valid(cur.get("rsi")) and (cur["rsi"] <= lvl if long else cur["rsi"] >= 100 - lvl)
    c4, e4 = cur.get("close_4h"), cur.get("ema_trend_4h")
    trend_ok = _valid(c4) and _valid(e4) and (c4 > e4 if long else c4 < e4)
    if rule == "none":
        return True
    if rule == "rsi":
        return rsi_ok
    if rule == "bounce":
        return trend_ok and (cur["close"] > prev["high"] if long else cur["close"] < prev["low"])
    if rule == "rsi_trend":
        return rsi_ok and trend_ok
    raise ValueError(f"dca_signal không hợp lệ: {rule}")


def dca(pos: Position, prev: dict, cur: dict, p: dict, market: Market, equity: float) -> None:
    """Average down a losing position once, only on a 'good signal' (off unless dca_max is set).

    At a 1h close, if price is >= dca_trigger_r x the initial stop distance against the entry,
    the stop has not been hit and _dca_signal agrees, add dca_frac x the initial quantity. The
    stop does not move; the add is shrunk so the total loss at the stop stays <= dca_risk_cap x
    the initial risk (skipped if less than a quarter of the planned add fits). Afterwards the
    whole position takes profit at dca_tp_pct above (long) / below (short) the new average
    price, if set; otherwise the normal trailing exit applies. No pyramiding after a DCA.
    """
    if not p.get("dca_max"):
        return
    ex = pos.extra
    if ex.get("kind") == "range" or ex.get("dcas", 0) >= p["dca_max"] or not ex.get("qty0") or ex.get("adds"):
        return
    long = pos.side == "long"
    sgn = 1 if long else -1
    r0 = ex["risk0"] / ex["qty0"]
    if sgn * (pos.entry - cur["close"]) < p.get("dca_trigger_r", 0.5) * r0:
        return
    if not _dca_signal(pos.side, prev, cur, p):
        return
    fill = entry_fill(pos.side, cur["close"], market)
    per_unit = sgn * (fill - pos.stop)                 # extra loss per unit added if the stop hits
    if per_unit <= 0:
        return
    room = p.get("dca_risk_cap", 1.5) * ex["risk0"] - pos.qty * sgn * (pos.entry - pos.stop)
    planned = ex["qty0"] * p.get("dca_frac", 1.0)
    add = min(planned, room / per_unit, equity * market.leverage / fill - pos.qty)
    if add < 0.25 * planned:
        return
    qty = pos.qty + add
    pos.entry = (pos.entry * pos.qty + fill * add) / qty
    pos.qty = qty
    ex["dcas"] = ex.get("dcas", 0) + 1
    if p.get("dca_tp_pct"):
        pos.take_profit = pos.entry * (1 + sgn * p["dca_tp_pct"])


@lru_cache(maxsize=1)
def us_market_holidays() -> frozenset[date]:
    """US stock-market holidays (NYSE-style) 2015-2035: New Year, MLK, Presidents, Good Friday,
    Memorial, Juneteenth (from 2022), Independence, Labor, Thanksgiving, Christmas."""
    import pandas as pd
    from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                        USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
                                        USThanksgivingDay, nearest_workday)

    class Cal(AbstractHolidayCalendar):
        rules = [Holiday("NewYear", month=1, day=1, observance=nearest_workday), USMartinLutherKingJr,
                 USPresidentsDay, GoodFriday, USMemorialDay,
                 Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
                 Holiday("July4", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
                 Holiday("Christmas", month=12, day=25, observance=nearest_workday)]

    return frozenset(d.date() for d in Cal().holidays(pd.Timestamp("2015-01-01"), pd.Timestamp("2035-12-31")))


def entry_day_ok(close_time: int, p: dict) -> bool:
    """Calendar filter for NEW entries (open positions are always managed).
    entry_days: allowed weekdays (0 = Monday ... 6 = Sunday) of the moment the signal bar closes,
    in UTC + entry_utc_offset hours. holidays_as_weekend: a US market holiday counts as a Saturday."""
    days = p.get("entry_days")
    if days is None:
        return True
    t = datetime.fromtimestamp((close_time + 1) / 1000, tz=timezone.utc) + timedelta(hours=p.get("entry_utc_offset", 0))
    wd = t.weekday()
    if p.get("holidays_as_weekend") and t.date() in us_market_holidays():
        wd = 5
    return wd in days


def vol_scaled_risk(risk_pct: float, cur: dict, p: dict) -> float:
    """C: scale risk by (typical volatility / current volatility), clipped to [vol_min, vol_max].
    Off unless p['vol_target'] is true. Calm market -> bigger, wild market -> smaller."""
    if not p.get("vol_target"):
        return risk_pct
    now, med = cur.get("atr_pct_4h"), cur.get("atr_pct_med_4h")
    if not (_valid(now) and _valid(med)) or now <= 0:
        return risk_pct
    return risk_pct * min(max(med / now, p.get("vol_min", 0.5)), p.get("vol_max", 1.5))


def advance(pos: Position | None, equity: float, prev: dict, cur: dict, name: str, p: dict,
            ind_cfg: dict, market: Market, risk_pct: float,
            allow_entry: bool = True) -> tuple[Position | None, float, list[dict], Position | None]:
    """Process one closed 1h bar: exit / take partials / trail an open position, then maybe open one.

    Shared by the backtest and the live paper trader so both follow exactly the same rules.
    Order inside a bar is conservative: the stop is checked first, then ladder targets.
    Returns (position, equity, closed trade slices, newly_opened_position or None).
    """
    from .strategy import entry_signal  # local import: strategy does not depend on trading

    closed: list[dict] = []
    opened = None
    if pos is not None:
        ex = check_exit(pos, cur, (cur["close_time"] - pos.opened_at) / HOUR_MS)
        if ex:
            closed.append(close_position(pos, ex[0], ex[1], cur["close_time"], market))
            pos = None
        else:
            closed += take_partials(pos, cur, market)
            if pos.qty > 1e-12:
                closed += adapt(pos, prev, cur, p, market)
            if pos.qty > 1e-12:
                closed += event_guard(pos, cur, p, market)
            if pos.qty <= 1e-12:
                pos = None
            else:
                trail_stop(pos, cur, cur.get("atr_4h"))
                pyramid(pos, prev, cur, p, market, equity + sum(t["pnl"] for t in closed))
                dca(pos, prev, cur, p, market, equity + sum(t["pnl"] for t in closed))
        equity += sum(t["pnl"] for t in closed)
    if pos is None and allow_entry and equity > 0 and entry_day_ok(cur["close_time"], p):
        e = entry_signal(prev, cur, name, p, ind_cfg, market.allow_short)
        if e:
            fill = entry_fill(e.side, e.price, market)
            qty, risk = size_position(equity, vol_scaled_risk(risk_pct, cur, p), fill, e.stop, market)
            if qty > 0:
                pos = opened = Position(name, e.side, cur["close_time"], fill, e.stop, e.take_profit,
                                        qty, risk, p.get("max_bars", 2160), e.reason)
                trend = e.kind == "trend"
                pos.extra = {"trail_atr": (p.get("trail_atr") or 0) if trend else 0, "best": fill,
                             "tps": plan_targets(e.side, fill, e.stop, cur, p) if trend else [],
                             "qty0": qty, "risk0": risk, "be": bool(p.get("breakeven_after_tp1")) and trend,
                             "kind": e.kind}
                if not trend:
                    pos.max_bars = p.get("range_max_bars", 72)
    return pos, equity, closed, opened


def close_position(pos: Position, exit_price: float, reason: str, closed_at: int,
                   market: Market) -> dict:
    """Realised trade record. Stop and time exits are market orders and pay slippage."""
    long = pos.side == "long"
    if reason in ("stop", "time", "manual", "stretch", "event"):
        exit_price = exit_price * (1 - market.slippage) if long else exit_price * (1 + market.slippage)
    direction = 1 if long else -1
    gross = direction * pos.qty * (exit_price - pos.entry)
    fees = market.fee_rate * pos.qty * (pos.entry + exit_price)
    hours = max(0.0, (closed_at - pos.opened_at) / HOUR_MS)
    funding = direction * pos.qty * pos.entry * market.funding_rate_8h * hours / 8
    pnl = gross - fees - funding
    return {
        "strategy": pos.strategy, "side": pos.side, "opened_at": pos.opened_at, "closed_at": closed_at,
        "entry": float(f"{pos.entry:.6g}"), "exit": float(f"{exit_price:.6g}"), "stop": float(f"{pos.stop:.6g}"),
        "take_profit": pos.take_profit, "qty": round(pos.qty, 6), "reason": reason,
        "pnl": round(pnl, 4), "fees": round(fees, 4), "funding": round(funding, 4),
        "r": round(pnl / pos.risk_usdt, 3) if pos.risk_usdt else 0.0,
        "risk": round(pos.risk_usdt, 4),
        "hours": round(hours, 2),
    }
