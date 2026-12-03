"""Scheduled US macro events (FOMC statements, CPI releases) and their distance from each bar.

Dates come from the official calendars (federalreserve.gov FOMC calendar; bls.gov CPI release
archive), fetched 2026-12-04. FOMC 2021 dates were not readable verbatim from the Fed page and
match the published 2021 calendar. Add new dates here as the agencies publish them.
Times: CPI at 08:30 New York time, FOMC statement at 14:00 New York time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FOMC = """
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09
""".split()

CPI = """
2021-01-13 2021-02-10 2021-03-10 2021-04-13 2021-05-12 2021-06-10 2021-07-13 2021-08-11
2021-09-14 2021-10-13 2021-11-10 2021-12-10 2022-01-12 2022-02-10 2022-03-10 2022-04-12
2022-05-11 2022-06-10 2022-07-13 2022-08-10 2022-09-13 2022-10-13 2022-11-10 2022-12-13
2023-01-12 2023-02-14 2023-03-14 2023-04-12 2023-05-10 2023-06-13 2023-07-12 2023-08-10
2023-09-13 2023-10-12 2023-11-14 2023-12-12 2024-01-11 2024-02-13 2024-03-12 2024-04-10
2024-05-15 2024-06-12 2024-07-11 2024-08-14 2024-09-11 2024-10-10 2024-11-13 2024-12-11
2025-01-15 2025-02-12 2025-03-12 2025-04-10 2025-05-13 2025-06-11 2025-07-15 2025-08-12
2025-09-11 2025-10-24 2025-12-18 2026-01-13 2026-02-13 2026-03-11 2026-04-10 2026-05-12
2026-06-10 2026-07-14 2026-08-12 2026-09-11 2026-10-14 2026-11-10 2026-12-10
""".split()

EVENT_KEYS = ("event_block_before", "event_block_after", "event_exit_before")


def uses_events(params: dict) -> bool:
    return any(params.get(k) for k in EVENT_KEYS)


def event_times_ms() -> np.ndarray:
    ny = "America/New_York"
    ts = [pd.Timestamp(f"{d} 08:30", tz=ny) for d in CPI] + [pd.Timestamp(f"{d} 14:00", tz=ny) for d in FOMC]
    return np.array(sorted(t.tz_convert("UTC").value // 1_000_000 for t in ts), dtype="int64")


def attach_events(frame: pd.DataFrame) -> pd.DataFrame:
    """Add next_event_ms / prev_event_ms and hours_to_event / hours_since_event for each bar close."""
    ev = event_times_ms()
    t = frame["close_time"].to_numpy(dtype="int64")
    i = np.searchsorted(ev, t, side="right")          # first event strictly after the bar close
    nxt = np.where(i < len(ev), ev[np.minimum(i, len(ev) - 1)], np.iinfo("int64").max)
    prv = np.where(i > 0, ev[np.maximum(i - 1, 0)], np.iinfo("int64").min)
    out = frame.copy()
    out["next_event_ms"] = nxt
    out["hours_to_event"] = np.where(i < len(ev), (nxt - t) / 3_600_000, np.inf)
    out["hours_since_event"] = np.where(i > 0, (t - prv) / 3_600_000, np.inf)
    return out


def event_ok(cur: dict, p: dict) -> bool:
    """No new entry within event_block_before hours before / event_block_after hours after an event."""
    b, a = p.get("event_block_before"), p.get("event_block_after")
    if b and cur.get("hours_to_event", np.inf) <= b:
        return False
    if a and cur.get("hours_since_event", np.inf) <= a:
        return False
    return True
