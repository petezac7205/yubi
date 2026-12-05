"""System invariants verified with derandomized Hypothesis property tests."""

from datetime import date, timedelta
from decimal import Decimal, localcontext

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from bondpricer.bond import BondSpec
from bondpricer.curve import CurvePillar, ZeroCurve
from bondpricer.daycount import DECIMAL_PREC, DayCount, year_fraction
from bondpricer.engine import price_batch_rows
from bondpricer.reference import price_bond_reference
from bondpricer.schedule import Adjustment, adjust_date, generate_schedule, is_business_day, period_coupon

_DATES = st.dates(min_value=date(2000, 1, 1), max_value=date(2040, 12, 31))
_FREQS = st.sampled_from([1, 2, 4, 12])
_DCS = st.sampled_from(list(DayCount))
_DEFAULT_CURVE = ZeroCurve([
    CurvePillar(Decimal("0.5"), Decimal("0.035")),
    CurvePillar(Decimal("2.0"), Decimal("0.042")),
    CurvePillar(Decimal("5.0"), Decimal("0.048")),
    CurvePillar(Decimal("10.0"), Decimal("0.052")),
])


@settings(derandomize=True, max_examples=100)
@given(a=_DATES, delta1=st.integers(min_value=0, max_value=800), delta2=st.integers(min_value=0, max_value=800))
def test_daycount_invariants(a: date, delta1: int, delta2: int) -> None:
    b = a + timedelta(days=delta1)
    c = b + timedelta(days=delta2)

    for dc in (DayCount.THIRTY_U_360, DayCount.ACT_360, DayCount.ACT_365F):
        assert year_fraction(a, a, dc) == Decimal(0)
        yf_ab = year_fraction(a, b, dc)
        yf_ac = year_fraction(a, c, dc)
        assert yf_ab >= Decimal(0)
        assert yf_ac >= yf_ab

    # Additivity holds for ACT/360 and ACT/365F (not asserted for 30U/360 or ICMA).
    with localcontext() as ctx:
        ctx.prec = 50
        for dc in (DayCount.ACT_360, DayCount.ACT_365F):
            diff = abs(year_fraction(a, b, dc) + year_fraction(b, c, dc) - year_fraction(a, c, dc))
            assert diff <= Decimal("1e-48")


@settings(derandomize=True, max_examples=100)
@given(
    issue=_DATES,
    days_to_mat=st.integers(min_value=1, max_value=3650),
    freq=_FREQS,
    eom=st.booleans(),
    adj=st.sampled_from(list(Adjustment)),
)
def test_schedule_invariants(
    issue: date,
    days_to_mat: int,
    freq: int,
    eom: bool,
    adj: Adjustment,
) -> None:
    maturity = issue + timedelta(days=days_to_mat)
    sched = generate_schedule(issue, maturity, freq, eom=eom, adjustment=adj)

    assert len(sched.periods) >= 1
    assert sched.periods[0].accrual_start == issue
    assert sched.periods[-1].accrual_end == maturity

    ends = [p.accrual_end for p in sched.periods]
    assert all(ends[i] < ends[i + 1] for i in range(len(ends) - 1))

    for idx, period in enumerate(sched.periods):
        assert period.accrual_start < period.accrual_end
        if idx > 0:
            assert period.accrual_start == sched.periods[idx - 1].accrual_end
        if adj != Adjustment.NONE:
            assert is_business_day(period.payment_date)
        if adj == Adjustment.MODIFIED_FOLLOWING:
            assert period.payment_date.month == period.accrual_end.month


@settings(derandomize=True, max_examples=100)
@given(d=_DATES)
def test_modified_following_stays_in_month(d: date) -> None:
    adj = adjust_date(d, Adjustment.MODIFIED_FOLLOWING)
    assert is_business_day(adj)
    assert adj.month == d.month


@settings(derandomize=True, max_examples=50, deadline=None)
@given(
    issue=st.dates(min_value=date(2015, 1, 1), max_value=date(2025, 12, 31)),
    months_to_mat=st.integers(min_value=6, max_value=120),
    settle_frac=st.floats(min_value=0.0, max_value=0.95),
    coupon_bps=st.integers(min_value=0, max_value=1500),
    yield_bps=st.integers(min_value=-200, max_value=1500),
    freq=_FREQS,
    dc=_DCS,
)
def test_round_trip_monotonicity_and_risk_invariants(
    issue: date,
    months_to_mat: int,
    settle_frac: float,
    coupon_bps: int,
    yield_bps: int,
    freq: int,
    dc: DayCount,
) -> None:
    maturity = issue + timedelta(days=months_to_mat * 30)
    total_days = (maturity - issue).days
    assume(total_days >= 10)
    settle = issue + timedelta(days=int(total_days * settle_frac))
    assume(issue <= settle < maturity)

    y = Decimal(yield_bps) / Decimal(10000)
    assume(y > Decimal(-freq))
    coupon = Decimal(coupon_bps) / Decimal(10000)

    spec = BondSpec(
        bond_id="INV",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=freq,
        day_count=dc,
        settlement_date=settle,
        quote_yield=y,
    )
    res = price_bond_reference(spec, _DEFAULT_CURVE)
    assert res.status == "OK"

    # Yield -> Price -> Yield round trip (including negative yields down to -2%).
    spec_px = BondSpec(**{**spec.__dict__, "quote_yield": None, "quote_clean_price": res.clean_price})
    res_rt = price_bond_reference(spec_px, _DEFAULT_CURVE)
    assert res_rt.status == "OK"
    assert abs(res_rt.yield_rate - y) <= Decimal("1e-11")

    # Monotonicity in yield.
    spec_hi = BondSpec(**{**spec.__dict__, "quote_yield": y + Decimal("0.005")})
    res_hi = price_bond_reference(spec_hi, _DEFAULT_CURVE)
    assert res_hi.dirty_price < res.dirty_price
    assert res_hi.clean_price < res.clean_price

    # Risk identities and bounds.
    sched = generate_schedule(issue, maturity, freq)
    rem = [p for p in sched.periods if p.accrual_end > settle]
    first_rem = rem[0]
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        yf_s = year_fraction(first_rem.accrual_start, settle, dc, frequency=freq, ref_start=first_rem.ref_start, ref_end=first_rem.ref_end)
        yf_t1 = year_fraction(first_rem.accrual_start, first_rem.accrual_end, dc, frequency=freq, ref_start=first_rem.ref_start, ref_end=first_rem.ref_end)
        w = Decimal(1) - (yf_s / yf_t1 if yf_t1 != 0 else Decimal(0))
        t_n = w + Decimal(len(rem) - 1)
        assert res.macaulay_duration <= t_n / Decimal(freq) + Decimal("1e-12")
        assert abs(res.modified_duration - res.macaulay_duration / (Decimal(1) + y / Decimal(freq))) <= Decimal("1e-40")
        assert res.convexity > Decimal(0)


def test_par_identity_on_coupon_date_all_day_counts() -> None:
    for dc in DayCount:
        for freq in (1, 2, 4, 12):
            spec = BondSpec(
                bond_id=f"PAR_{dc.name}_{freq}",
                issue_date=date(2022, 1, 15),
                maturity_date=date(2027, 1, 15),
                coupon_rate=Decimal("0.055"),
                frequency=freq,
                day_count=dc,
                settlement_date=date(2024, 1, 15),
                quote_yield=Decimal("0.055"),
            )
            res = price_bond_reference(spec, _DEFAULT_CURVE)
            assert res.accrued == Decimal(0)
            assert abs(res.clean_price - Decimal(100)) <= Decimal("1e-44")
            assert abs(res.dirty_price - Decimal(100)) <= Decimal("1e-44")


def test_accrued_bounds_and_act_exceeds_coupon_edge_case() -> None:
    # For ICMA and 30U/360, accrued is always <= regular period coupon.
    for dc in (DayCount.ACT_ACT_ICMA, DayCount.THIRTY_U_360):
        spec = BondSpec(
            bond_id="ACC_BOUND",
            issue_date=date(2024, 1, 1),
            maturity_date=date(2025, 1, 1),
            coupon_rate=Decimal("0.06"),
            frequency=1,
            day_count=dc,
            settlement_date=date(2024, 12, 31),
            quote_yield=Decimal("0.05"),
        )
        res = price_bond_reference(spec, _DEFAULT_CURVE)
        assert Decimal(0) <= res.accrued <= Decimal("6")

    # Documented ACT/365F behavior: in a 366-day leap period (2024-01-01 to 2025-01-01),
    # accrued on 2024-12-31 is 365/365 * 6 = 6.0, and on a 184-day ACT/360 semi-annual
    # period (2024-07-01 to 2025-01-01), accrued 1 day before coupon exceeds coupon (3.0)!
    spec_act360 = BondSpec(
        bond_id="ACT360_EXCEEDS",
        issue_date=date(2024, 7, 1),
        maturity_date=date(2025, 1, 1),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCount.ACT_360,
        settlement_date=date(2024, 12, 31),
        quote_yield=Decimal("0.05"),
    )
    res_act = price_bond_reference(spec_act360, _DEFAULT_CURVE)
    # 183 days / 360 * 6 = 3.05 > 3.0 (coupon = 100 * 0.06 / 2).
    assert res_act.accrued > Decimal("3.0")


def test_pull_to_redemption_one_day_before_maturity() -> None:
    for coupon_rate in (Decimal("0"), Decimal("0.08"), Decimal("0.15")):
        for y in (Decimal("-0.10"), Decimal("0.0"), Decimal("0.10")):
            spec = BondSpec(
                bond_id="PULL",
                issue_date=date(2023, 1, 15),
                maturity_date=date(2025, 1, 15),
                coupon_rate=coupon_rate,
                frequency=2,
                day_count=DayCount.ACT_ACT_ICMA,
                settlement_date=date(2025, 1, 14),
                quote_yield=y,
            )
            res = price_bond_reference(spec, _DEFAULT_CURVE)
            assert abs(res.clean_price - Decimal(100)) <= Decimal("0.1")


def test_curve_invariants_and_monotonicity_in_z_spread() -> None:
    curve = ZeroCurve([
        CurvePillar(Decimal("0.5"), Decimal("-0.01")),
        CurvePillar(Decimal("2.0"), Decimal("0.03")),
        CurvePillar(Decimal("5.0"), Decimal("0.05")),
    ])
    for pillar in curve.pillars:
        z, extrap = curve.zero_rate(pillar.tenor_years)
        assert z == pillar.zero_rate
        assert extrap is False
        df, _ = curve.discount_factor(pillar.tenor_years)
        assert df > Decimal(0)
    assert curve.discount_factor(Decimal(0)) == (Decimal(1), False)

    # Curve dirty price strictly decreases as Z-spread rises.
    spec = BondSpec(
        bond_id="ZMON",
        issue_date=date(2023, 1, 15),
        maturity_date=date(2027, 1, 15),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        day_count=DayCount.THIRTY_U_360,
        settlement_date=date(2025, 4, 15),
        quote_yield=Decimal("0.05"),
    )
    res_low = price_bond_reference(spec, ZeroCurve([CurvePillar(Decimal("1"), Decimal("0.03"))]))
    res_high = price_bond_reference(spec, ZeroCurve([CurvePillar(Decimal("1"), Decimal("0.06"))]))
    # Same market dirty price against a higher zero curve requires a lower Z-spread.
    assert res_high.z_spread < res_low.z_spread
    assert res_high.curve_dirty_price < res_low.curve_dirty_price


def test_engine_repeated_run_determinism_and_isolation() -> None:
    rows = [
        {
            "bond_id": "D1",
            "issue_date": "2022-01-15",
            "maturity_date": "2027-01-15",
            "coupon_rate": "0.05",
            "frequency": "2",
            "day_count": "30U/360",
            "settlement_date": "2024-07-15",
            "quote_yield": "0.048",
        },
        {
            "bond_id": "BAD",
            "issue_date": "2022-01-15",
            "maturity_date": "2027-01-15",
            "coupon_rate": "bad",
            "frequency": "2",
            "day_count": "30U/360",
            "settlement_date": "2024-07-15",
        },
        {
            "bond_id": "D2",
            "issue_date": "2023-03-01",
            "maturity_date": "2028-03-01",
            "coupon_rate": "0.062",
            "frequency": "4",
            "day_count": "ACT/ACT ICMA",
            "settlement_date": "2025-05-01",
            "quote_clean_price": "101.25",
        },
    ]
    run1, _ = price_batch_rows(rows, _DEFAULT_CURVE)
    run2, _ = price_batch_rows(rows, _DEFAULT_CURVE)
    assert run1 == run2
    assert [r.bond_id for r in run1] == ["D1", "BAD", "D2"]

    # Removing BAD row must leave D1 and D2 bit-for-bit identical.
    clean_run, _ = price_batch_rows([rows[0], rows[2]], _DEFAULT_CURVE)
    assert clean_run == [run1[0], run1[2]]

