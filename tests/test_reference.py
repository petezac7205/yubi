"""Hand-derived unit tests for the Decimal(50) reference pricer."""

from datetime import date
from decimal import Decimal, localcontext

from bondpricer.bond import BondSpec
from bondpricer.curve import CurvePillar, ZeroCurve
from bondpricer.daycount import DECIMAL_PREC, DayCount
from bondpricer.errors import ErrorCode
from bondpricer.reference import price_bond_reference
from bondpricer.schedule import Adjustment


def _flat_curve(rate: str = "0.05") -> ZeroCurve:
    r = Decimal(rate)
    return ZeroCurve([
        CurvePillar(Decimal("0.5"), r),
        CurvePillar(Decimal("5.0"), r),
    ])


def test_hand_derived_30u_360_mid_period() -> None:
    # Semi-annual 6% bond: issue=2024-01-15, maturity=2025-01-15, settle=2024-04-15, y=8%.
    # 30U/360(2024-01-15, 2024-04-15) = 90 days -> yf = 90/360 = 0.25.
    # 30U/360(2024-01-15, 2024-07-15) = 180 days -> yf = 0.5 -> a = 0.5, w = 0.5.
    # Accrued = 100 * 0.06 * 0.25 = 1.5.
    # CF1 = 3 at t1 = 0.5; CF2 = 103 at t2 = 1.5; base = 1 + 0.08/2 = 1.04.
    spec = BondSpec(
        bond_id="T_30U",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 1, 15),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCount.THIRTY_U_360,
        settlement_date=date(2024, 4, 15),
        quote_yield=Decimal("0.08"),
    )
    res = price_bond_reference(spec, _flat_curve("0.05"))
    assert res.status == "OK"

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        base = Decimal("1.04")
        expected_dirty = Decimal(3) / (base ** Decimal("0.5")) + Decimal(103) / (base ** Decimal("1.5"))
        expected_accrued = Decimal("1.5")
        expected_clean = expected_dirty - expected_accrued

        assert res.accrued == expected_accrued
        assert abs(res.dirty_price - expected_dirty) <= Decimal("1e-47")
        assert abs(res.clean_price - expected_clean) <= Decimal("1e-47")
        assert len(res.dirty_price.as_tuple().digits) == DECIMAL_PREC


def test_hand_derived_act_360_mid_period() -> None:
    # Semi-annual 6% bond: issue=2024-01-01, maturity=2025-01-01, settle=2024-04-01, y=5%.
    # Actual days [2024-01-01, 2024-04-01] = 31 + 29 + 31 = 91 -> yf_P0_S = 91/360.
    # Actual days [2024-01-01, 2024-07-01] = 182 -> yf_P0_T1 = 182/360 -> a = 0.5, w = 0.5.
    # Accrued = 100 * 0.06 * 91 / 360 = 91 / 60.
    # base = 1.025; Dirty = 3 / 1.025^0.5 + 103 / 1.025^1.5.
    spec = BondSpec(
        bond_id="T_ACT360",
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCount.ACT_360,
        settlement_date=date(2024, 4, 1),
        quote_yield=Decimal("0.05"),
    )
    res = price_bond_reference(spec, _flat_curve("0.05"))
    assert res.status == "OK"

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        expected_accrued = Decimal(100) * Decimal("0.06") * (Decimal(91) / Decimal(360))
        base = Decimal("1.025")
        expected_dirty = Decimal(3) / (base ** Decimal("0.5")) + Decimal(103) / (base ** Decimal("1.5"))

        assert abs(res.accrued - expected_accrued) <= Decimal("1e-48")
        assert abs(res.dirty_price - expected_dirty) <= Decimal("1e-47")
        assert len(res.accrued.as_tuple().digits) == DECIMAL_PREC


def test_hand_derived_act_365f_one_remaining_period() -> None:
    # Annual 5% bond, one period remaining (verifies no money-market special case):
    # issue=2024-01-01, maturity=2025-01-01 (366 days), settle=2024-07-01 (182 days).
    # a = 182/366 = 91/183, w = 92/183.
    # Accrued = 100 * 0.05 * 182 / 365 = 182 / 73.
    # Dirty = 105 / 1.05^(92/183) (compound discounting, not simple 1 + y*w).
    spec = BondSpec(
        bond_id="T_ACT365F",
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        coupon_rate=Decimal("0.05"),
        frequency=1,
        day_count=DayCount.ACT_365F,
        settlement_date=date(2024, 7, 1),
        quote_yield=Decimal("0.05"),
    )
    res = price_bond_reference(spec, _flat_curve("0.05"))
    assert res.status == "OK"

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        expected_accrued = Decimal(100) * Decimal("0.05") * (Decimal(182) / Decimal(365))
        w = Decimal(1) - (Decimal(182) / Decimal(365)) / (Decimal(366) / Decimal(365))
        expected_dirty = Decimal(105) / (Decimal("1.05") ** w)
        simple_mm_dirty = Decimal(105) / (Decimal(1) + Decimal("0.05") * w)

        assert abs(res.accrued - expected_accrued) <= Decimal("1e-48")
        assert abs(res.dirty_price - expected_dirty) <= Decimal("1e-47")
        assert abs(res.dirty_price - simple_mm_dirty) > Decimal("1e-4")


def test_hand_derived_act_act_icma_and_stub() -> None:
    # Short first stub: issue=2024-04-01, maturity=2025-07-15, f=2, rate=6%, settle=2024-05-01, y=6%.
    # Notional ref [2024-01-15, 2024-07-15] = 182 days (q0 = 2024-01-15, T1 = 2024-07-15).
    # Stub [2024-04-01, 2024-07-15] = 105 days -> yf(P0, T1) = 105/364.
    # Accrued [2024-04-01, 2024-05-01] = 30 days -> yf(P0, S) = 30/364 -> accrued = 100 * 0.06 * 30/364.
    # Discount exponent uses notional full period [q0, T1]:
    #   [2024-01-15, 2024-05-01] = 16 + 29 + 31 + 30 + 1 = 107 days -> a = 107/182, w = 75/182.
    # First stub coupon CF1 = 100 * 0.06 * (105/364).
    # Dirty = 100.49912099790512, Clean = 100.00461550339963.
    spec = BondSpec(
        bond_id="T_ICMA_STUB",
        issue_date=date(2024, 4, 1),
        maturity_date=date(2025, 7, 15),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        settlement_date=date(2024, 5, 1),
        quote_yield=Decimal("0.06"),
    )
    res = price_bond_reference(spec, _flat_curve("0.05"))
    assert res.status == "OK"

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        yf_p0_s = Decimal(30) / Decimal(364)
        yf_p0_t1 = Decimal(105) / Decimal(364)
        w = Decimal(75) / Decimal(182)
        expected_accrued = Decimal(100) * Decimal("0.06") * yf_p0_s
        cf1 = Decimal(100) * Decimal("0.06") * yf_p0_t1
        cf2 = Decimal(3)
        cf3 = Decimal(103)
        base = Decimal("1.03")
        expected_dirty = (
            cf1 / (base ** w)
            + cf2 / (base ** (w + Decimal(1)))
            + cf3 / (base ** (w + Decimal(2)))
        )
        expected_clean = expected_dirty - expected_accrued

        assert abs(res.accrued - expected_accrued) <= Decimal("1e-48")
        assert abs(res.dirty_price - expected_dirty) <= Decimal("1e-46")
        assert abs(res.clean_price - expected_clean) <= Decimal("1e-46")
        assert abs(res.dirty_price - Decimal("100.49912099790512")) <= Decimal("1e-14")
        assert abs(res.clean_price - Decimal("100.00461550339963")) <= Decimal("1e-14")


def test_short_first_stub_settlement_regression_ref_and_batch() -> None:
    from bondpricer.engine import price_batch_specs

    # Regression: settlement inside a short first stub must measure discount exponent w
    # from notional ref_start (2024-01-15), while accrued measures from issue_date (2024-04-01).
    curve = _flat_curve("0.05")
    spec_y = BondSpec(
        bond_id="STUB_REG_Y",
        issue_date=date(2024, 4, 1),
        maturity_date=date(2025, 7, 15),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        settlement_date=date(2024, 5, 1),
        quote_yield=Decimal("0.06"),
    )
    spec_p = BondSpec(
        bond_id="STUB_REG_P",
        issue_date=date(2024, 4, 1),
        maturity_date=date(2025, 7, 15),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        settlement_date=date(2024, 5, 1),
        quote_clean_price=Decimal("100.00461550339963"),
    )
    ref_y = price_bond_reference(spec_y, curve)
    ref_p = price_bond_reference(spec_p, curve)
    batch_rows = price_batch_specs([spec_y, spec_p], curve)

    assert abs(ref_y.dirty_price - Decimal("100.49912099790512")) <= Decimal("1e-14")
    assert abs(ref_p.yield_rate - Decimal("0.06")) <= Decimal("1e-11")
    assert abs(batch_rows[0].dirty_price - float(ref_y.dirty_price)) <= 1e-12
    assert abs(batch_rows[0].clean_price - float(ref_y.clean_price)) <= 1e-12
    assert abs(batch_rows[1].yield_rate - 0.06) <= 1e-11


def test_zero_coupon_settlement_on_coupon_date_and_negative_yield() -> None:
    # Zero-coupon semi-annual bond settled mid-period -> accrued == 0, w = 0.5.
    zc = BondSpec(
        bond_id="ZC",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 1, 15),
        coupon_rate=Decimal("0"),
        frequency=2,
        day_count=DayCount.THIRTY_U_360,
        settlement_date=date(2024, 4, 15),
        quote_yield=Decimal("-0.02"),
    )
    res_zc = price_bond_reference(zc, _flat_curve("0.03"))
    assert res_zc.status == "OK"
    assert res_zc.accrued == Decimal(0)
    assert res_zc.dirty_price == res_zc.clean_price
    assert res_zc.dirty_price > Decimal(100)

    # Price-to-yield round trip on negative yield.
    zc_from_px = BondSpec(
        bond_id="ZC_PX",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 1, 15),
        coupon_rate=Decimal("0"),
        frequency=2,
        day_count=DayCount.THIRTY_U_360,
        settlement_date=date(2024, 4, 15),
        quote_clean_price=res_zc.clean_price,
    )
    res_rt = price_bond_reference(zc_from_px, _flat_curve("0.03"))
    assert abs(res_rt.yield_rate - Decimal("-0.02")) <= Decimal("1e-12")

    # Settlement on a coupon date: accrued == 0, par yield == coupon -> clean == dirty == 100.
    par = BondSpec(
        bond_id="PAR_CPN_DATE",
        issue_date=date(2023, 1, 15),
        maturity_date=date(2026, 1, 15),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        settlement_date=date(2024, 1, 15),
        quote_yield=Decimal("0.05"),
    )
    res_par = price_bond_reference(par, _flat_curve("0.05"))
    assert res_par.accrued == Decimal(0)
    assert abs(res_par.clean_price - Decimal(100)) <= Decimal("1e-47")
    assert abs(res_par.dirty_price - Decimal(100)) <= Decimal("1e-47")


def test_risk_measures_match_finite_differences() -> None:
    spec = BondSpec(
        bond_id="RISK",
        issue_date=date(2023, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        day_count=DayCount.THIRTY_U_360,
        settlement_date=date(2025, 4, 15),
        quote_yield=Decimal("0.06"),
    )
    curve = _flat_curve("0.05")
    res = price_bond_reference(spec, curve)

    dy = Decimal("1e-6")
    res_up = price_bond_reference(BondSpec(**{**spec.__dict__, "quote_yield": spec.quote_yield + dy}), curve)
    res_dn = price_bond_reference(BondSpec(**{**spec.__dict__, "quote_yield": spec.quote_yield - dy}), curve)

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        p0 = res.dirty_price
        p_up = res_up.dirty_price
        p_dn = res_dn.dirty_price
        fd_mod = -(p_up - p_dn) / (Decimal(2) * dy * p0)
        fd_dv01 = -(p_up - p_dn) / (Decimal(2) * dy) * Decimal("1e-4")
        fd_conv = (p_up - Decimal(2) * p0 + p_dn) / (p0 * dy * dy)

        assert abs(res.modified_duration - fd_mod) <= Decimal("1e-9")
        assert abs(res.dv01 - fd_dv01) <= Decimal("1e-11")
        assert abs(res.convexity - fd_conv) <= Decimal("1e-7")


def test_curve_z_spread_extrapolation_and_no_quote() -> None:
    curve = ZeroCurve([
        CurvePillar(Decimal("0.5"), Decimal("0.04")),
        CurvePillar(Decimal("2.0"), Decimal("0.05")),
    ])
    # Maturity 2028-01-15 from settle 2025-01-15 -> 3.0Y > max pillar 2.0Y.
    spec = BondSpec(
        bond_id="EXTRAP",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        day_count=DayCount.ACT_365F,
        settlement_date=date(2025, 1, 15),
        quote_clean_price=Decimal("99.50"),
    )
    res = price_bond_reference(spec, curve, strict_curve=False)
    assert res.status == "OK"
    assert res.warnings == ("CURVE_EXTRAPOLATED",)
    assert res.z_spread_status == "OK"

    # Z-spread round trip: curve dirty at z_spread matches market dirty price.
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        assert abs(res.clean_price - Decimal("99.50")) <= Decimal("1e-9")
        assert res.z_spread is not None
        from bondpricer.schedule import generate_schedule, period_coupon

        sched = generate_schedule(
            spec.issue_date, spec.maturity_date, spec.frequency, eom=spec.eom, adjustment=spec.adjustment
        )
        rem = [p for p in sched.periods if p.accrual_end > spec.settlement_date]
        recomputed_dirty = Decimal(0)
        for idx, period in enumerate(rem):
            cf = period_coupon(period, spec.coupon_rate, spec.frequency, spec.day_count)
            if idx == len(rem) - 1:
                cf += Decimal(100)
            tau = Decimal(max(0, (period.payment_date - spec.settlement_date).days)) / Decimal(365)
            df, _ = curve.discount_factor(tau, spread=res.z_spread)
            recomputed_dirty += cf * df
        assert abs(recomputed_dirty - res.dirty_price) <= Decimal("1e-9")

    # Strict mode turns extrapolation into CURVE_RANGE_EXCEEDED error.
    res_strict = price_bond_reference(spec, curve, strict_curve=True)
    assert res_strict.status == "ERROR"
    assert res_strict.error_code == ErrorCode.CURVE_RANGE_EXCEEDED

    # No quote -> curve prices filled, yield columns blank, UNAVAILABLE_NO_QUOTE.
    no_quote = BondSpec(**{**spec.__dict__, "quote_clean_price": None})
    res_nq = price_bond_reference(no_quote, curve, strict_curve=False)
    assert res_nq.status == "OK"
    assert res_nq.clean_price is None
    assert res_nq.dirty_price is None
    assert res_nq.yield_rate is None
    assert res_nq.curve_dirty_price is not None
    assert res_nq.curve_clean_price is not None
    assert res_nq.z_spread is None
    assert res_nq.z_spread_status == "UNAVAILABLE_NO_QUOTE"


def test_z_spread_zero_tau_precondition_and_1day_30u_360_stub() -> None:
    curve = _flat_curve("0.05")
    # Settlement Fri 2024-08-30, maturity Sat 2024-08-31 with MODIFIED_FOLLOWING:
    # adjusted payment_date rolls back to Fri 2024-08-30 -> tau = 0 -> cannot solve Z-spread.
    zero_tau = BondSpec(
        bond_id="ZERO_TAU",
        issue_date=date(2024, 2, 29),
        maturity_date=date(2024, 8, 31),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        day_count=DayCount.ACT_365F,
        settlement_date=date(2024, 8, 30),
        adjustment=Adjustment.MODIFIED_FOLLOWING,
        quote_yield=Decimal("0.05"),
    )
    res_zt = price_bond_reference(zero_tau, curve)
    assert res_zt.status == "ERROR"
    assert res_zt.error_code == ErrorCode.SOLVER_NOT_BRACKETED

    # 1-day 30th-to-31st 30U/360 stub must not divide by zero when settlement == issue.
    one_day = BondSpec(
        bond_id="ONE_DAY_30U",
        issue_date=date(2024, 3, 30),
        maturity_date=date(2024, 3, 31),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        day_count=DayCount.THIRTY_U_360,
        settlement_date=date(2024, 3, 30),
        quote_yield=Decimal("0.05"),
    )
    res_od = price_bond_reference(one_day, curve)
    assert res_od.status == "OK"
    assert res_od.accrued == Decimal(0)


def test_reference_retains_50_digit_precision_end_to_end() -> None:
    # Non-terminating ACT/365F fractions + non-integer exponents + exp() curve discounting:
    # verifies the entire pipeline executes inside a single 50-digit Decimal context.
    spec = BondSpec(
        bond_id="PREC50",
        issue_date=date(2024, 1, 1),
        maturity_date=date(2027, 1, 1),
        coupon_rate=Decimal("0.0525"),
        frequency=2,
        day_count=DayCount.ACT_365F,
        settlement_date=date(2024, 4, 10),
        quote_yield=Decimal("0.06125"),
    )
    curve = ZeroCurve([
        CurvePillar(Decimal("0.5"), Decimal("0.041")),
        CurvePillar(Decimal("3.0"), Decimal("0.053")),
    ])
    res = price_bond_reference(spec, curve)
    assert res.status == "OK"

    for field_val in (
        res.accrued,
        res.clean_price,
        res.dirty_price,
        res.macaulay_duration,
        res.modified_duration,
        res.convexity,
        res.dv01,
        res.curve_clean_price,
        res.curve_dirty_price,
    ):
        assert field_val is not None
        assert len(field_val.as_tuple().digits) == DECIMAL_PREC

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        assert abs((res.clean_price + res.accrued) - res.dirty_price) <= Decimal("1e-47")
        assert abs((res.curve_clean_price + res.accrued) - res.curve_dirty_price) <= Decimal("1e-47")
        base = Decimal(1) + spec.quote_yield / Decimal(spec.frequency)
        assert abs(res.modified_duration - res.macaulay_duration / base) <= Decimal("1e-47")
        assert abs(res.dv01 - res.modified_duration * res.dirty_price * Decimal("1e-4")) <= Decimal("1e-47")
