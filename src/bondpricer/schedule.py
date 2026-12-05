"""Weekend calendar, business-day adjustments, and backward coupon schedules."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, localcontext
from enum import Enum

from bondpricer.daycount import DECIMAL_PREC, DayCount, year_fraction


class Adjustment(str, Enum):
    NONE = "NONE"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"


@dataclass(frozen=True)
class CouponPeriod:
    """One coupon period with unadjusted accrual bounds and adjusted payment date."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    is_stub: bool


@dataclass(frozen=True)
class BondSchedule:
    """Complete backward-generated schedule from issue_date to maturity_date."""

    periods: tuple[CouponPeriod, ...]
    notional_first_start: date
    has_short_first_stub: bool


def is_business_day(d: date) -> bool:
    """Return True for Monday-Friday; Saturday and Sunday are non-business days."""
    return d.weekday() < 5


def adjust_date(d: date, adjustment: Adjustment) -> date:
    """Adjust a date for Saturday/Sunday according to the business-day convention."""
    if adjustment == Adjustment.NONE:
        return d

    if adjustment == Adjustment.FOLLOWING:
        cur = d
        while not is_business_day(cur):
            cur += timedelta(days=1)
        return cur

    if adjustment == Adjustment.MODIFIED_FOLLOWING:
        cur = d
        while not is_business_day(cur):
            cur += timedelta(days=1)
        if cur.month != d.month:
            cur = d
            while not is_business_day(cur):
                cur -= timedelta(days=1)
        return cur

    raise ValueError(f"Unsupported adjustment: {adjustment}")


def _is_month_end(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def subtract_months(anchor: date, months: int, snap_eom: bool) -> date:
    """Subtract `months` directly from `anchor` with month-end clipping or EOM snap."""
    total_months = anchor.year * 12 + (anchor.month - 1) - months
    year, month0 = divmod(total_months, 12)
    month = month0 + 1
    last_day = calendar.monthrange(year, month)[1]
    day = last_day if snap_eom else min(anchor.day, last_day)
    return date(year, month, day)


def generate_schedule(
    issue_date: date,
    maturity_date: date,
    frequency: int,
    *,
    eom: bool = False,
    adjustment: Adjustment = Adjustment.NONE,
) -> BondSchedule:
    """Generate coupon periods backward from maturity_date.

    Each grid date is computed directly as `maturity - k * (12 / frequency)` months
    (never chained), ensuring no month-end drift. Grid dates <= issue_date are dropped
    and the first accrual starts at issue_date (producing a short first stub when
    issue_date is off-grid).
    """
    if maturity_date <= issue_date:
        raise ValueError(f"maturity_date {maturity_date} must be > issue_date {issue_date}")
    if frequency not in (1, 2, 4, 12):
        raise ValueError(f"frequency must be in {{1,2,4,12}}, got {frequency}")

    months_step = 12 // frequency
    snap_eom = bool(eom and _is_month_end(maturity_date))

    desc_dates = [maturity_date]
    k = 1
    while True:
        candidate = subtract_months(maturity_date, k * months_step, snap_eom)
        if candidate <= issue_date:
            notional_first_start = candidate
            break
        desc_dates.append(candidate)
        k += 1

    coupon_dates = list(reversed(desc_dates))
    has_stub = notional_first_start < issue_date

    periods: list[CouponPeriod] = []
    for idx, accrual_end in enumerate(coupon_dates):
        is_first = idx == 0
        accrual_start = issue_date if is_first else coupon_dates[idx - 1]
        ref_start = notional_first_start if is_first else accrual_start
        ref_end = accrual_end
        payment_date = adjust_date(accrual_end, adjustment)
        periods.append(
            CouponPeriod(
                accrual_start=accrual_start,
                accrual_end=accrual_end,
                payment_date=payment_date,
                ref_start=ref_start,
                ref_end=ref_end,
                is_stub=(is_first and has_stub),
            )
        )

    return BondSchedule(
        periods=tuple(periods),
        notional_first_start=notional_first_start,
        has_short_first_stub=has_stub,
    )


def period_coupon(
    period: CouponPeriod,
    coupon_rate: Decimal,
    frequency: int,
    day_count: DayCount,
) -> Decimal:
    """Compute coupon cash flow per 100 face for a single period.

    Regular periods pay exactly 100 * coupon_rate / frequency regardless of day count;
    only a short first stub is prorated via the day-count year fraction.
    """
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        if not period.is_stub:
            return Decimal(100) * coupon_rate / Decimal(frequency)
        yf = year_fraction(
            period.accrual_start,
            period.accrual_end,
            day_count,
            frequency=frequency,
            ref_start=period.ref_start,
            ref_end=period.ref_end,
        )
        return Decimal(100) * coupon_rate * yf
