"""Decimal(50) single-bond reference pricing oracle."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext

from bondpricer.bond import BondSpec
from bondpricer.curve import ZeroCurve
from bondpricer.daycount import DECIMAL_PREC, year_fraction
from bondpricer.errors import ErrorCode
from bondpricer.schedule import generate_schedule, period_coupon
from bondpricer.solver import SolverError, bisect_decimal


@dataclass(frozen=True)
class ReferenceResult:
    """Full-precision Decimal pricing, risk, and Z-spread output for one bond."""

    bond_id: str
    status: str
    error_code: ErrorCode | None = None
    error_message: str = ""
    warnings: tuple[str, ...] = ()
    accrued: Decimal | None = None
    clean_price: Decimal | None = None
    dirty_price: Decimal | None = None
    yield_rate: Decimal | None = None
    macaulay_duration: Decimal | None = None
    modified_duration: Decimal | None = None
    convexity: Decimal | None = None
    dv01: Decimal | None = None
    curve_clean_price: Decimal | None = None
    curve_dirty_price: Decimal | None = None
    z_spread: Decimal | None = None
    z_spread_status: str = ""


def _error_result(bond_id: str, code: ErrorCode, message: str) -> ReferenceResult:
    return ReferenceResult(
        bond_id=bond_id,
        status="ERROR",
        error_code=code,
        error_message=message,
    )


def price_bond_reference(
    spec: BondSpec,
    curve: ZeroCurve,
    *,
    strict_curve: bool = False,
) -> ReferenceResult:
    """Price one validated BondSpec using 50-digit Decimal precision throughout."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC

        # Preconditions (Section 4.5): coupon_rate in [0, 1], settlement < maturity.
        if spec.coupon_rate < Decimal(0) or spec.coupon_rate > Decimal(1):
            return _error_result(
                spec.bond_id,
                ErrorCode.INVALID_FIELD,
                f"coupon_rate must be in [0, 1], got {spec.coupon_rate}",
            )
        if spec.settlement_date < spec.issue_date:
            return _error_result(
                spec.bond_id,
                ErrorCode.SETTLE_BEFORE_ISSUE,
                f"settlement_date {spec.settlement_date} < issue_date {spec.issue_date}",
            )
        if spec.settlement_date >= spec.maturity_date:
            return _error_result(
                spec.bond_id,
                ErrorCode.MATURED,
                f"settlement_date {spec.settlement_date} >= maturity_date {spec.maturity_date}",
            )
        if spec.quote_yield is not None and spec.quote_clean_price is not None:
            return _error_result(
                spec.bond_id,
                ErrorCode.AMBIGUOUS_QUOTE,
                "At most one of quote_yield and quote_clean_price may be provided",
            )
        if spec.quote_clean_price is not None and spec.quote_clean_price <= Decimal(0):
            return _error_result(
                spec.bond_id,
                ErrorCode.NONPOSITIVE_PRICE,
                f"quote_clean_price must be > 0, got {spec.quote_clean_price}",
            )
        if spec.quote_yield is not None and spec.quote_yield <= Decimal(-spec.frequency):
            return _error_result(
                spec.bond_id,
                ErrorCode.INVALID_FIELD,
                f"quote_yield {spec.quote_yield} must be > -frequency ({-spec.frequency})",
            )

        sched = generate_schedule(
            spec.issue_date,
            spec.maturity_date,
            spec.frequency,
            eom=spec.eom,
            adjustment=spec.adjustment,
        )
        remaining = [p for p in sched.periods if p.accrual_end > spec.settlement_date]
        first_rem = remaining[0]
        p0 = first_rem.accrual_start
        q0 = first_rem.ref_start
        t1 = first_rem.accrual_end

        yf_p0_s = year_fraction(
            p0,
            spec.settlement_date,
            spec.day_count,
            frequency=spec.frequency,
            ref_start=first_rem.ref_start,
            ref_end=first_rem.ref_end,
        )
        yf_q0_s = year_fraction(
            q0,
            spec.settlement_date,
            spec.day_count,
            frequency=spec.frequency,
            ref_start=first_rem.ref_start,
            ref_end=first_rem.ref_end,
        )
        yf_q0_t1 = year_fraction(
            q0,
            t1,
            spec.day_count,
            frequency=spec.frequency,
            ref_start=first_rem.ref_start,
            ref_end=first_rem.ref_end,
        )

        # Guard a degenerate 30U/360 span where yf_q0_t1 == 0.
        if yf_q0_t1 == Decimal(0):
            a_frac = Decimal((spec.settlement_date - q0).days) / Decimal((t1 - q0).days)
        else:
            a_frac = yf_q0_s / yf_q0_t1
        w_frac = Decimal(1) - a_frac

        accrued = Decimal(100) * spec.coupon_rate * yf_p0_s

        cash_flows: list[Decimal] = []
        exponents: list[Decimal] = []
        taus: list[Decimal] = []
        for idx, period in enumerate(remaining, start=1):
            cf = period_coupon(period, spec.coupon_rate, spec.frequency, spec.day_count)
            if idx == len(remaining):
                cf += Decimal(100)
            cash_flows.append(cf)
            exponents.append(w_frac + Decimal(idx - 1))
            pay_days = max(0, (period.payment_date - spec.settlement_date).days)
            taus.append(Decimal(pay_days) / Decimal(365))

        freq_dec = Decimal(spec.frequency)

        def dirty_from_yield(y: Decimal) -> Decimal:
            base = Decimal(1) + y / freq_dec
            return sum((cf * (base ** (-t)) for cf, t in zip(cash_flows, exponents)), Decimal(0))

        # Curve zero rates & extrapolation check before Z-spread solve.
        extrapolated_any = False
        zero_rates: list[Decimal] = []
        for tau in taus:
            z_rate, is_extrap = curve.zero_rate(tau)
            zero_rates.append(z_rate)
            if is_extrap:
                extrapolated_any = True

        if extrapolated_any and strict_curve:
            return _error_result(
                spec.bond_id,
                ErrorCode.CURVE_RANGE_EXCEEDED,
                f"Payment tenor {max(taus)} exceeds max curve pillar {curve.max_tenor}",
            )

        def curve_dirty_from_spread(spread: Decimal) -> Decimal:
            total = Decimal(0)
            for cf, tau, z_rate in zip(cash_flows, taus, zero_rates):
                if tau <= Decimal(0):
                    total += cf
                else:
                    total += cf * (-(z_rate + spread) * tau).exp()
            return total

        curve_dirty = curve_dirty_from_spread(Decimal(0))
        curve_clean = curve_dirty - accrued
        warnings: tuple[str, ...] = ("CURVE_EXTRAPOLATED",) if extrapolated_any else ()

        # Yield-based pricing, risk, and Z-spread.
        clean_price: Decimal | None = None
        dirty_price: Decimal | None = None
        yield_rate: Decimal | None = None
        mac_dur: Decimal | None = None
        mod_dur: Decimal | None = None
        convexity: Decimal | None = None
        dv01: Decimal | None = None
        z_spread: Decimal | None = None

        if spec.quote_yield is not None:
            yield_rate = spec.quote_yield
            dirty_price = dirty_from_yield(yield_rate)
            clean_price = dirty_price - accrued
        elif spec.quote_clean_price is not None:
            target_dirty = spec.quote_clean_price + accrued
            if target_dirty <= Decimal(0):
                return _error_result(
                    spec.bond_id,
                    ErrorCode.NONPOSITIVE_PRICE,
                    f"Implied dirty price must be > 0, got {target_dirty}",
                )
            try:
                yield_rate = bisect_decimal(dirty_from_yield, target_dirty)
            except SolverError as exc:
                return _error_result(spec.bond_id, exc.code, exc.message)
            dirty_price = dirty_from_yield(yield_rate)
            clean_price = dirty_price - accrued

        if yield_rate is not None and dirty_price is not None:
            base = Decimal(1) + yield_rate / freq_dec
            weighted_pv = Decimal(0)
            conv_sum = Decimal(0)
            for cf, t in zip(cash_flows, exponents):
                pv = cf * (base ** (-t))
                weighted_pv += (t / freq_dec) * pv
                conv_sum += (
                    (t * (t + Decimal(1)) / (freq_dec * freq_dec))
                    * cf
                    * (base ** (-(t + Decimal(2))))
                )
            mac_dur = weighted_pv / dirty_price
            mod_dur = mac_dur / base
            convexity = conv_sum / dirty_price
            dv01 = mod_dur * dirty_price * Decimal("1e-4")

            if not any(tau > Decimal(0) for tau in taus):
                return _error_result(
                    spec.bond_id,
                    ErrorCode.SOLVER_NOT_BRACKETED,
                    "Cannot solve Z-spread: all adjusted payment dates have tau_i <= 0",
                )
            try:
                z_spread = bisect_decimal(curve_dirty_from_spread, dirty_price)
            except SolverError as exc:
                return _error_result(spec.bond_id, exc.code, exc.message)
            z_spread_status = "OK"
        else:
            z_spread_status = "UNAVAILABLE_NO_QUOTE"

        return ReferenceResult(
            bond_id=spec.bond_id,
            status="OK",
            warnings=warnings,
            accrued=accrued,
            clean_price=clean_price,
            dirty_price=dirty_price,
            yield_rate=yield_rate,
            macaulay_duration=mac_dur,
            modified_duration=mod_dur,
            convexity=convexity,
            dv01=dv01,
            curve_clean_price=curve_clean,
            curve_dirty_price=curve_dirty,
            z_spread=z_spread,
            z_spread_status=z_spread_status,
        )
