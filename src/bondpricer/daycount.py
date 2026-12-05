"""Day-count conventions for fixed-rate bullet bonds."""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal, localcontext
from enum import Enum

DECIMAL_PREC = 50


class DayCount(str, Enum):
    THIRTY_U_360 = "30U/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def days_30u_360(start: date, end: date) -> int:
    """Compute day count under 30U/360 (US/NASD rules, not ISDA Bond Basis).

    Rules applied sequentially in order:
      1. If d1 and d2 are both the last day of February, d2 = 30.
      2. If d1 is the last day of February, d1 = 30.
      3. If d2 == 31 and d1 >= 30, d2 = 30.
      4. If d1 == 31, d1 = 30.

    Note: The sequential rules above are authoritative. Spreadsheet
    `DAYS360(start, end, FALSE)` can differ when `end` is the last day of
    February and `start` is not in February (for example, 2022-08-31 to
    2023-02-28 gives 178 days under rules 1-4, whereas Excel DAYS360 adjusts
    2023-02-28 to 30 and returns 180).
    """
    if end < start:
        raise ValueError(f"end date {end} must be >= start date {start}")

    y1, m1, d1 = start.year, start.month, start.day
    y2, m2, d2 = end.year, end.month, end.day

    d1_last_feb = _is_last_day_of_feb(start)
    d2_last_feb = _is_last_day_of_feb(end)

    if d1_last_feb and d2_last_feb:
        d2 = 30
    if d1_last_feb:
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def year_fraction(
    start: date,
    end: date,
    convention: DayCount,
    *,
    frequency: int | None = None,
    ref_start: date | None = None,
    ref_end: date | None = None,
) -> Decimal:
    """Return exact Decimal year fraction for [start, end] under convention."""
    if end < start:
        raise ValueError(f"end date {end} must be >= start date {start}")
    if start == end:
        return Decimal(0)

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        if convention == DayCount.THIRTY_U_360:
            return Decimal(days_30u_360(start, end)) / Decimal(360)

        actual_days = (end - start).days
        if convention == DayCount.ACT_360:
            return Decimal(actual_days) / Decimal(360)
        if convention == DayCount.ACT_365F:
            return Decimal(actual_days) / Decimal(365)

        if convention == DayCount.ACT_ACT_ICMA:
            if frequency not in (1, 2, 4, 12):
                raise ValueError(
                    f"ACT/ACT ICMA requires frequency in {{1,2,4,12}}, got {frequency}"
                )
            if ref_start is None or ref_end is None:
                raise ValueError("ACT/ACT ICMA requires ref_start and ref_end")
            if ref_end <= ref_start:
                raise ValueError(f"ref_end {ref_end} must be > ref_start {ref_start}")
            if start < ref_start or end > ref_end:
                raise ValueError(
                    f"Interval [{start}, {end}] must lie within reference period [{ref_start}, {ref_end}]"
                )
            ref_days = (ref_end - ref_start).days
            return Decimal(actual_days) / (Decimal(frequency) * Decimal(ref_days))

    raise ValueError(f"Unsupported day count convention: {convention}")
