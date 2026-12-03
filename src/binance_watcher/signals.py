"""Turn the latest closed bar of an indicator frame into discrete signals."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import pandas as pd


@dataclass
class Signal:
    time: str          # close time of the bar, ISO-8601 UTC
    symbol: str
    interval: str
    type: str
    direction: str     # bull | bear | neutral
    close: float
    detail: str
    rsi: float | None
    ema_fast: float | None
    ema_slow: float | None
    ema_trend: float | None
    atr: float | None
    trend: str         # close vs ema_trend: up | down | unknown
    context: dict | None = None  # Fear & Greed, funding, open interest at signal time

    def to_dict(self) -> dict:
        return asdict(self)


def _num(v) -> float | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return round(float(v), 2)


def _crossed_above(prev_a, prev_b, a, b) -> bool:
    return all(pd.notna(x) for x in (prev_a, prev_b, a, b)) and prev_a <= prev_b and a > b


def detect(frame: pd.DataFrame, symbol: str, interval: str, cfg: dict) -> list[Signal]:
    """Signals for the last row of `frame` (an indicators.compute() output)."""
    if len(frame) < 2:
        return []
    prev, cur = frame.iloc[-2], frame.iloc[-1]
    close = float(cur["close"])
    trend = "unknown"
    if pd.notna(cur["ema_trend"]):
        trend = "up" if close > cur["ema_trend"] else "down"

    def make(type_: str, direction: str, detail: str) -> Signal:
        return Signal(
            time=pd.Timestamp(cur["close_time"], unit="ms", tz="UTC").isoformat(),
            symbol=symbol,
            interval=interval,
            type=type_,
            direction=direction,
            close=round(close, 2),
            detail=detail,
            rsi=_num(cur["rsi"]),
            ema_fast=_num(cur["ema_fast"]),
            ema_slow=_num(cur["ema_slow"]),
            ema_trend=_num(cur["ema_trend"]),
            atr=_num(cur["atr"]),
            trend=trend,
        )

    out: list[Signal] = []
    f, s = cfg["ema_fast"], cfg["ema_slow"]
    if _crossed_above(prev["ema_fast"], prev["ema_slow"], cur["ema_fast"], cur["ema_slow"]):
        out.append(make("EMA_CROSS_UP", "bull", f"EMA{f} cắt lên EMA{s}"))
    if _crossed_above(prev["ema_slow"], prev["ema_fast"], cur["ema_slow"], cur["ema_fast"]):
        out.append(make("EMA_CROSS_DOWN", "bear", f"EMA{f} cắt xuống EMA{s}"))

    ob, os_ = cfg["rsi_overbought"], cfg["rsi_oversold"]
    if pd.notna(prev["rsi"]) and pd.notna(cur["rsi"]):
        if prev["rsi"] < ob <= cur["rsi"]:
            out.append(make("RSI_OVERBOUGHT", "bear", f"RSI vào vùng quá mua ({cur['rsi']:.1f} ≥ {ob})"))
        if prev["rsi"] > os_ >= cur["rsi"]:
            out.append(make("RSI_OVERSOLD", "bull", f"RSI vào vùng quá bán ({cur['rsi']:.1f} ≤ {os_})"))

    n = cfg["breakout_lookback"]
    if pd.notna(cur["range_high"]) and close > cur["range_high"] and not (
        pd.notna(prev["range_high"]) and prev["close"] > prev["range_high"]
    ):
        out.append(make("BREAKOUT_UP", "bull", f"Đóng cửa trên đỉnh {n} nến ({cur['range_high']:.2f})"))
    if pd.notna(cur["range_low"]) and close < cur["range_low"] and not (
        pd.notna(prev["range_low"]) and prev["close"] < prev["range_low"]
    ):
        out.append(make("BREAKOUT_DOWN", "bear", f"Đóng cửa dưới đáy {n} nến ({cur['range_low']:.2f})"))

    z = cur["volume_z"]
    if pd.notna(z) and z >= cfg["volume_z_threshold"]:
        direction = "bull" if close > cur["open"] else "bear" if close < cur["open"] else "neutral"
        out.append(make("VOLUME_SPIKE", direction, f"Khối lượng đột biến (z={z:.1f})"))

    return out


class Cooldown:
    """Suppress the same (interval, type) signal for N bars after it fires."""

    def __init__(self, bars: int):
        self.bars = bars
        self._last: dict[tuple[str, str], int] = {}

    def allow(self, interval: str, type_: str, bar_index: int) -> bool:
        key = (interval, type_)
        last = self._last.get(key)
        if last is not None and bar_index - last < self.bars:
            return False
        self._last[key] = bar_index
        return True
