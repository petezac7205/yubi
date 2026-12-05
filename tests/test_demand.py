"""Unit tests for synthetic order-book demand fitting and elasticity."""

from datetime import date
from decimal import Decimal

import pytest

from bondpricer.bond import BondSpec
from bondpricer.curve import CurvePillar, ZeroCurve
from bondpricer.daycount import DayCount
from bondpricer.demand import (
    DemandModelError,
    OrderBookPoint,
    analyze_bond_demand,
    fit_log_linear_demand,
    generate_synthetic_order_book,
    price_and_spread_duration,
    extract_bond_curve_cashflows,
)


def _sample_spec_and_curve() -> tuple[BondSpec, ZeroCurve]:
    spec = BondSpec(
        bond_id="DEM_REF",
        issue_date=date(2023, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        day_count=DayCount.THIRTY_U_360,
        settlement_date=date(2025, 7, 15),
        quote_yield=Decimal("0.048"),
    )
    curve = ZeroCurve([
        CurvePillar(Decimal("0.5"), Decimal("0.035")),
        CurvePillar(Decimal("2.0"), Decimal("0.042")),
        CurvePillar(Decimal("5.0"), Decimal("0.048")),
    ])
    return spec, curve


def test_noiseless_fit_recovers_exact_parameters() -> None:
    book = generate_synthetic_order_book(
        seed=1,
        n=40,
        true_a=125.0,
        true_beta=75.0,
        noise_sigma=0.0,
    )
    fit = fit_log_linear_demand(book)
    assert fit.n == 40
    assert abs(fit.amplitude_a - 125.0) <= 1e-10
    assert abs(fit.beta - 75.0) <= 1e-10
    assert abs(fit.r_squared - 1.0) <= 1e-12


def test_analytic_elasticity_matches_finite_difference_and_positive_duration() -> None:
    spec, curve = _sample_spec_and_curve()
    book = generate_synthetic_order_book(seed=42, n=50, true_a=100.0, true_beta=60.0, noise_sigma=0.05)

    fit, analysis = analyze_bond_demand(spec, curve, book)
    assert fit.beta > 0.0
    assert analysis.spread_duration > 0.0
    assert analysis.elasticity < 0.0
    assert abs(analysis.elasticity - analysis.elasticity_fd) <= 1e-8
    assert analysis.classification == "elastic"

    # Also verify spread duration matches -(ln P(s+ds) - ln P(s-ds)) / (2*ds).
    flows = extract_bond_curve_cashflows(spec, curve)
    ds = 1e-6
    p_up, _ = price_and_spread_duration(flows, analysis.eval_spread + ds)
    p_dn, _ = price_and_spread_duration(flows, analysis.eval_spread - ds)
    import math

    fd_ds = -(math.log(p_up) - math.log(p_dn)) / (2.0 * ds)
    assert abs(analysis.spread_duration - fd_ds) <= 1e-8


def test_elastic_vs_inelastic_classification() -> None:
    spec, curve = _sample_spec_and_curve()
    # With spread duration ~2.3, small beta=1.5 gives |eps| < 1 -> inelastic.
    inelastic_book = generate_synthetic_order_book(
        seed=7,
        n=30,
        true_a=50.0,
        true_beta=1.5,
        noise_sigma=0.0,
    )
    _, analysis = analyze_bond_demand(spec, curve, inelastic_book)
    assert abs(analysis.elasticity) < 1.0
    assert analysis.classification == "inelastic"


def test_nonpositive_beta_and_invalid_books_raise_clear_error() -> None:
    # Negative slope beta <= 0 must raise DemandModelError.
    bad_book = [
        OrderBookPoint(spread=0.01, quantity=200.0),
        OrderBookPoint(spread=0.02, quantity=150.0),
        OrderBookPoint(spread=0.03, quantity=100.0),
    ]
    with pytest.raises(DemandModelError, match="beta must be > 0"):
        fit_log_linear_demand(bad_book)

    # Flat quantity (beta == 0) also fails.
    flat_book = [
        OrderBookPoint(spread=0.01, quantity=100.0),
        OrderBookPoint(spread=0.02, quantity=100.0),
    ]
    with pytest.raises(DemandModelError, match="beta must be > 0"):
        fit_log_linear_demand(flat_book)

    # Zero-variance spread fails.
    with pytest.raises(DemandModelError):
        fit_log_linear_demand([
            OrderBookPoint(spread=0.01, quantity=100.0),
            OrderBookPoint(spread=0.01, quantity=120.0),
        ])
