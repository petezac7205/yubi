"""Hand-derived unit tests for day-count conventions."""

from datetime import date
from decimal import Decimal, localcontext

import pytest

from bondpricer.daycount import DECIMAL_PREC, DayCount, days_30u_360, year_fraction


@pytest.mark.parametrize(
    ("start", "end", "expected_days"),
    [
        # Hand-derived via the four sequential 30U/360 rules (source of truth):
        #
        # 2023-02-28 to 2023-08-31:
        #   2023 is non-leap, so 2023-02-28 is last day of Feb.
        #   Rule 1: m2=8 != 2 -> skip.
        #   Rule 2: d1 is last day of Feb -> d1 = 30.
        #   Rule 3: d2 == 31 and d1 == 30 >= 30 -> d2 = 30.
        #   Rule 4: d1 == 30 != 31 -> skip.
        #   Days = 360*0 + 30*(8-2) + (30-30) = 180.
        (date(2023, 2, 28), date(2023, 8, 31), 180),
        # 2023-08-31 to 2024-02-28:
        #   2024 is a leap year (Feb has 29 days), so 2024-02-28 is NOT last day of Feb.
        #   Rule 1: m1=8 != 2 -> skip.
        #   Rule 2: m1=8 != 2 -> skip.
        #   Rule 3: d2=28 != 31 -> skip.
        #   Rule 4: d1=31 -> d1 = 30; d2 remains 28.
        #   Days = 360*(2024-2023) + 30*(2-8) + (28-30) = 360 - 180 - 2 = 178.
        (date(2023, 8, 31), date(2024, 2, 28), 178),
        # 2024-02-29 to 2025-02-28:
        #   Both d1 (leap Feb 29) and d2 (non-leap Feb 28) are last day of Feb.
        #   Rule 1: both last day of Feb -> d2 = 30.
        #   Rule 2: d1 is last day of Feb -> d1 = 30.
        #   Rule 3 & 4: no change.
        #   Days = 360*(2025-2024) + 30*(2-2) + (30-30) = 360.
        (date(2024, 2, 29), date(2025, 2, 28), 360),
        # 2024-02-28 to 2024-03-31:
        #   2024-02-28 is NOT last day of Feb (2024 leap), so d1 stays 28.
        #   Rule 1 & 2: skip.
        #   Rule 3: d2=31, but d1=28 < 30 -> d2 stays 31.
        #   Rule 4: d1=28 != 31 -> skip.
        #   Days = 360*0 + 30*(3-2) + (31-28) = 33.
        (date(2024, 2, 28), date(2024, 3, 31), 33),
        # 2024-01-31 to 2024-03-31:
        #   Rule 1 & 2: skip.
        #   Rule 3: d2=31 and d1=31 >= 30 -> d2 = 30.
        #   Rule 4: d1=31 -> d1 = 30.
        #   Days = 360*0 + 30*(3-1) + (30-30) = 60.
        (date(2024, 1, 31), date(2024, 3, 31), 60),
        # 2024-01-30 to 2024-03-31:
        #   Rule 3: d2=31 and d1=30 >= 30 -> d2 = 30.
        #   Rule 4: d1=30 -> unchanged.
        #   Days = 30*(3-1) + (30-30) = 60.
        (date(2024, 1, 30), date(2024, 3, 31), 60),
        # 2024-01-29 to 2024-03-31:
        #   Rule 3: d2=31, d1=29 < 30 -> d2 remains 31.
        #   Days = 30*(3-1) + (31-29) = 62.
        (date(2024, 1, 29), date(2024, 3, 31), 62),
        # 2022-08-31 to 2023-02-28 (strict 30U/360 Rules 1-4):
        #   Rule 1 & 2: m1=8 != 2 -> skip (even though 2023-02-28 is last day of Feb).
        #   Rule 3: d2=28 != 31 -> skip.
        #   Rule 4: d1=31 -> d1 = 30; d2 remains 28.
        #   Days = 360*(2023-2022) + 30*(2-8) + (28-30) = 178.
        #   Excel discrepancy note: Excel DAYS360(DATE(2022,8,31), DATE(2023,2,28), FALSE)
        #   treats any month-end d2 as 30 when d1 >= 30 and returns 180; our implementation
        #   follows the exact four sequential rules above and returns 178.
        (date(2022, 8, 31), date(2023, 2, 28), 178),
    ],
)
def test_30u_360_hand_derived(start: date, end: date, expected_days: int) -> None:
    assert days_30u_360(start, end) == expected_days
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        assert year_fraction(start, end, DayCount.THIRTY_U_360) == Decimal(expected_days) / Decimal(360)


def test_act_360_leap_year_hand_derived() -> None:
    # 2024-01-01 to 2024-07-01:
    # Jan(31) + Feb(29, leap) + Mar(31) + Apr(30) + May(31) + Jun(30) = 182 days.
    start, end = date(2024, 1, 1), date(2024, 7, 1)
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        assert year_fraction(start, end, DayCount.ACT_360) == Decimal(182) / Decimal(360)


def test_act_365f_leap_year_hand_derived() -> None:
    # 2024-01-01 to 2025-01-01 spans Feb 29, 2024 -> 366 actual days -> 366 / 365.
    start, end = date(2024, 1, 1), date(2025, 1, 1)
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        assert year_fraction(start, end, DayCount.ACT_365F) == Decimal(366) / Decimal(365)


def test_act_act_icma_regular_and_stub_hand_derived() -> None:
    # Regular semi-annual period 2024-01-15 to 2024-07-15:
    # Days = (31-15) + 29 + 31 + 30 + 31 + 30 + 15 = 16 + 29 + 31 + 30 + 31 + 30 + 15 = 182.
    ref_start, ref_end = date(2024, 1, 15), date(2024, 7, 15)
    assert year_fraction(
        ref_start,
        ref_end,
        DayCount.ACT_ACT_ICMA,
        frequency=2,
        ref_start=ref_start,
        ref_end=ref_end,
    ) == Decimal("0.5")

    # Sub-interval 2024-01-15 to 2024-04-15:
    # Days = 16 + 29 + 31 + 15 = 91 -> 91 / (2 * 182) = 0.25.
    assert year_fraction(
        date(2024, 1, 15),
        date(2024, 4, 15),
        DayCount.ACT_ACT_ICMA,
        frequency=2,
        ref_start=ref_start,
        ref_end=ref_end,
    ) == Decimal("0.25")

    # Short first stub 2024-04-01 to 2024-07-15 (notional ref [2024-01-15, 2024-07-15], 182 days):
    # Days = (30-1) + 31 + 30 + 15 = 29 + 31 + 30 + 15 = 105 -> 105 / (2 * 182) = 15 / 52.
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        assert year_fraction(
            date(2024, 4, 1),
            date(2024, 7, 15),
            DayCount.ACT_ACT_ICMA,
            frequency=2,
            ref_start=ref_start,
            ref_end=ref_end,
        ) == Decimal(105) / Decimal(364)


def test_daycount_zero_length_and_invalid_order() -> None:
    d = date(2024, 5, 1)
    for dc in (DayCount.THIRTY_U_360, DayCount.ACT_360, DayCount.ACT_365F):
        assert year_fraction(d, d, dc) == Decimal(0)
    assert (
        year_fraction(
            d,
            d,
            DayCount.ACT_ACT_ICMA,
            frequency=2,
            ref_start=date(2024, 1, 1),
            ref_end=date(2024, 7, 1),
        )
        == Decimal(0)
    )
    with pytest.raises(ValueError):
        year_fraction(date(2024, 5, 2), d, DayCount.ACT_365F)


def test_year_fraction_returns_50_digit_precision_and_requires_caller_context_for_chaining() -> None:
    yf1 = year_fraction(date(2024, 1, 1), date(2024, 1, 2), DayCount.ACT_365F)
    yf2 = year_fraction(date(2024, 1, 2), date(2024, 1, 3), DayCount.ACT_365F)
    yf_total = year_fraction(date(2024, 1, 1), date(2024, 1, 3), DayCount.ACT_365F)

    # Returned Decimal values themselves hold 50 significant digits.
    assert len(yf1.as_tuple().digits) == DECIMAL_PREC

    # Outside localcontext(prec=50), chained arithmetic falls back to default prec=28
    # and rounds 1/365 + 1/365 to 28 digits, differing from 50-digit yf_total.
    assert (yf1 + yf2) != yf_total

    # Inside one localcontext(prec=50), intermediate operations retain full 50-digit precision.
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        assert abs((yf1 + yf2) - yf_total) <= Decimal("1e-49")
