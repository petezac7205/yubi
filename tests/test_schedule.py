"""Unit tests for calendar adjustments, backward schedules, and bond validation."""

from datetime import date
from decimal import Decimal, localcontext

from bondpricer.bond import BondSpec, BondValidationError, parse_bond_row
from bondpricer.daycount import DECIMAL_PREC, DayCount, days_30u_360
from bondpricer.errors import ErrorCode
from bondpricer.schedule import Adjustment, adjust_date, generate_schedule, period_coupon


def test_weekend_adjustments() -> None:
    # 2024-08-31 is Saturday; 2024-09-01 is Sunday; 2024-09-02 is Monday.
    sat_month_end = date(2024, 8, 31)
    assert adjust_date(sat_month_end, Adjustment.NONE) == sat_month_end
    assert adjust_date(sat_month_end, Adjustment.FOLLOWING) == date(2024, 9, 2)
    # Modified Following rolls back to Friday 2024-08-30 to stay in August.
    assert adjust_date(sat_month_end, Adjustment.MODIFIED_FOLLOWING) == date(2024, 8, 30)

    # Mid-month Saturday 2024-06-15 rolls forward to Monday 2024-06-17 under both.
    sat_mid = date(2024, 6, 15)
    assert adjust_date(sat_mid, Adjustment.FOLLOWING) == date(2024, 6, 17)
    assert adjust_date(sat_mid, Adjustment.MODIFIED_FOLLOWING) == date(2024, 6, 17)


def test_backward_schedule_day31_no_chaining_drift() -> None:
    # Semi-annual maturity on 2026-03-31 with eom=False:
    # Sep dates clip to Sep 30, while Mar dates stay Mar 31 (never drift to 30).
    sched = generate_schedule(
        issue_date=date(2024, 3, 31),
        maturity_date=date(2026, 3, 31),
        frequency=2,
        eom=False,
    )
    assert not sched.has_short_first_stub
    ends = [p.accrual_end for p in sched.periods]
    assert ends == [
        date(2024, 9, 30),
        date(2025, 3, 31),
        date(2025, 9, 30),
        date(2026, 3, 31),
    ]


def test_backward_schedule_eom_feb_and_non_eom_maturity() -> None:
    # EOM=True with maturity 2026-02-28 (month end) snaps Aug to 31 and Feb 2024 to 29.
    sched_eom = generate_schedule(
        issue_date=date(2024, 2, 29),
        maturity_date=date(2026, 2, 28),
        frequency=2,
        eom=True,
    )
    assert not sched_eom.has_short_first_stub
    assert [p.accrual_end for p in sched_eom.periods] == [
        date(2024, 8, 31),
        date(2025, 2, 28),
        date(2025, 8, 31),
        date(2026, 2, 28),
    ]

    # EOM=True only applies when maturity itself is a month end.
    sched_mid = generate_schedule(
        issue_date=date(2025, 2, 15),
        maturity_date=date(2026, 2, 15),
        frequency=2,
        eom=True,
    )
    assert [p.accrual_end for p in sched_mid.periods] == [
        date(2025, 8, 15),
        date(2026, 2, 15),
    ]


def test_short_first_stub_and_icma_reference_period() -> None:
    # Off-grid issue 2024-04-01, semi-annual maturity 2025-07-15:
    # Grid dates backward: 2025-07-15, 2025-01-15, 2024-07-15; next step 2024-01-15 < issue.
    sched = generate_schedule(
        issue_date=date(2024, 4, 1),
        maturity_date=date(2025, 7, 15),
        frequency=2,
    )
    assert sched.has_short_first_stub
    assert sched.notional_first_start == date(2024, 1, 15)
    p0 = sched.periods[0]
    assert p0.is_stub
    assert p0.accrual_start == date(2024, 4, 1)
    assert p0.accrual_end == date(2024, 7, 15)
    assert p0.ref_start == date(2024, 1, 15)
    assert p0.ref_end == date(2024, 7, 15)

    # Stub coupon under ACT/ACT ICMA: 100 * 0.06 * (105 / (2 * 182)) = 6 * 105 / 364 = 45 / 26.
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        cpn = period_coupon(p0, Decimal("0.06"), 2, DayCount.ACT_ACT_ICMA)
        assert cpn == Decimal(6) * Decimal(105) / Decimal(364)


def test_regular_coupon_unaffected_by_178_day_30u_360_quirk() -> None:
    # Regular semi-annual schedule 2022-08-31 to 2023-08-31 (maturity 2023-08-31, eom=False):
    # Period 1 is 2022-08-31 to 2023-02-28, which counts 178 days under 30U/360 Rules 1-4.
    sched = generate_schedule(
        issue_date=date(2022, 8, 31),
        maturity_date=date(2023, 8, 31),
        frequency=2,
        eom=False,
    )
    p0 = sched.periods[0]
    assert not p0.is_stub
    assert p0.accrual_start == date(2022, 8, 31)
    assert p0.accrual_end == date(2023, 2, 28)
    assert days_30u_360(p0.accrual_start, p0.accrual_end) == 178
    # Regular coupon must remain exact 100 * rate / f = 100 * 0.06 / 2 = 3.
    assert period_coupon(p0, Decimal("0.06"), 2, DayCount.THIRTY_U_360) == Decimal("3")

    # Leap-year counterpart 2023-08-31 to 2024-08-31 has 2024-02-29 (179 days under 30U/360)
    # and also pays exact 100 * rate / f = 3.
    sched_leap = generate_schedule(
        issue_date=date(2023, 8, 31),
        maturity_date=date(2024, 8, 31),
        frequency=2,
        eom=False,
    )
    p0_leap = sched_leap.periods[0]
    assert not p0_leap.is_stub
    assert p0_leap.accrual_end == date(2024, 2, 29)
    assert days_30u_360(p0_leap.accrual_start, p0_leap.accrual_end) == 179
    assert period_coupon(p0_leap, Decimal("0.06"), 2, DayCount.THIRTY_U_360) == Decimal("3")


def test_bond_validation_errors() -> None:
    base = {
        "bond_id": "B1",
        "issue_date": "2023-01-15",
        "maturity_date": "2028-01-15",
        "coupon_rate": "0.05",
        "frequency": "2",
        "day_count": "30U/360",
        "settlement_date": "2025-07-15",
        "eom": "false",
        "adjustment": "NONE",
        "quote_yield": "0.05",
        "quote_clean_price": "",
    }
    spec = parse_bond_row(base)
    assert isinstance(spec, BondSpec)

    bad_cases = [
        ({**base, "day_count": "30/360 BOND"}, ErrorCode.UNSUPPORTED_CONVENTION),
        ({**base, "adjustment": "PRECEDING"}, ErrorCode.UNSUPPORTED_CONVENTION),
        ({**base, "stub_type": "LONG_FIRST"}, ErrorCode.UNSUPPORTED_CONVENTION),
        ({**base, "settlement_date": "2028-01-15"}, ErrorCode.MATURED),
        ({**base, "settlement_date": "2023-01-14"}, ErrorCode.SETTLE_BEFORE_ISSUE),
        ({**base, "quote_clean_price": "100.0"}, ErrorCode.AMBIGUOUS_QUOTE),
        ({**base, "quote_yield": "", "quote_clean_price": "0"}, ErrorCode.NONPOSITIVE_PRICE),
        ({**base, "coupon_rate": "-0.01"}, ErrorCode.INVALID_FIELD),
        ({**base, "frequency": "3"}, ErrorCode.INVALID_FIELD),
        ({**base, "issue_date": "20230115"}, ErrorCode.INVALID_FIELD),
    ]
    for row, expected_code in bad_cases:
        try:
            parse_bond_row(row)
        except BondValidationError as exc:
            assert exc.code == expected_code
        else:
            raise AssertionError(f"Expected {expected_code} for {row}")
