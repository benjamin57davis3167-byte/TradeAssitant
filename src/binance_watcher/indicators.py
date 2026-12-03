"""Technical indicators computed on a DataFrame with open/high/low/close/volume columns."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def wilder(series: pd.Series, period: int) -> pd.Series:
    """Wilder smoothing: seed with the SMA of the first `period` values, then
    avg = (prev_avg * (period - 1) + x) / period. Leading NaNs are skipped."""
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    valid = np.flatnonzero(~np.isnan(values))
    if len(valid) < period:
        return pd.Series(out, index=series.index)
    start = valid[0]
    seed_end = start + period  # first `period` values after the leading NaNs
    if np.isnan(values[start:seed_end]).any():
        raise ValueError("wilder(): NaN inside the series")
    avg = values[start:seed_end].mean()
    out[seed_end - 1] = avg
    for i in range(seed_end, len(values)):
        avg = (avg * (period - 1) + values[i]) / period
        out[i] = avg
    return pd.Series(out, index=series.index)


def rsi(close: pd.Series, period: int) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = wilder(delta.clip(lower=0), period)
    loss = wilder(-delta.clip(upper=0), period)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100 - 100 / (1 + gain / loss)
    # No losses in the window -> RSI 100; no movement at all -> 50.
    out = out.where(loss != 0, np.where(gain > 0, 100.0, 50.0))
    return out.where(gain.notna())


def atr(df: pd.DataFrame, period: int) -> pd.Series:
    """Wilder's Average True Range."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return wilder(tr, period)


def compute(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return a copy of df with all indicator columns added."""
    out = df.copy()
    c = out["close"]
    out["ema_fast"] = ema(c, cfg["ema_fast"])
    out["ema_slow"] = ema(c, cfg["ema_slow"])
    out["ema_trend"] = ema(c, cfg["ema_trend"])
    out["rsi"] = rsi(c, cfg["rsi_period"])
    out["atr"] = atr(out, cfg["atr_period"])
    n = cfg["breakout_lookback"]
    # Range of the N bars *before* the current one, so the current bar can break it.
    out["range_high"] = out["high"].shift(1).rolling(n).max()
    out["range_low"] = out["low"].shift(1).rolling(n).min()
    w = cfg["volume_window"]
    prev_vol = out["volume"].shift(1)
    std = prev_vol.rolling(w).std().replace(0, np.nan)  # perfectly flat volume: no z-score
    out["volume_z"] = (out["volume"] - prev_vol.rolling(w).mean()) / std
    return out
