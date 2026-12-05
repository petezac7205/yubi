"""Synthetic order-book fitting and spread-based price elasticity of demand."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Sequence

import numpy as np

from bondpricer.bond import BondSpec
from bondpricer.curve import ZeroCurve
from bondpricer.errors import FatalInputError
from bondpricer.reference import price_bond_reference
from bondpricer.schedule import generate_schedule, period_coupon

DEMAND_LIMITATIONS = (
    "Synthetic order book generated from a seeded log-linear process.",
    "Credit spread is modeled as the sole demand driver.",
    "Log-linear demand has no upper saturation or capacity cap.",
    "No investor heterogeneity, ticket-size caps, or allocation rules.",
    "Elasticity is local around the evaluation spread and not calibrated to real order books.",
)


class DemandModelError(FatalInputError):
    """Raised when order-book data or reference bond cannot support demand modeling."""


@dataclass(frozen=True)
class OrderBookPoint:
    spread: float
    quantity: float


@dataclass(frozen=True)
class DemandFit:
    amplitude_a: float
    beta: float
    r_squared: float
    n: int


@dataclass(frozen=True)
class BondCurveCashFlows:
    cash_flows: np.ndarray
    taus: np.ndarray
    zero_rates: np.ndarray


@dataclass(frozen=True)
class ElasticityAnalysis:
    bond_id: str
    eval_spread: float
    dirty_price: float
    spread_duration: float
    elasticity: float
    elasticity_fd: float
    classification: str


def extract_bond_curve_cashflows(spec: BondSpec, curve: ZeroCurve) -> BondCurveCashFlows:
    """Extract remaining cash flows, ACT/365F tenors, and curve zero rates for one bond."""
    if spec.settlement_date < spec.issue_date:
        raise DemandModelError(f"Reference bond {spec.bond_id} settles before issue")
    if spec.settlement_date >= spec.maturity_date:
        raise DemandModelError(f"Reference bond {spec.bond_id} is matured")

    sched = generate_schedule(
        spec.issue_date,
        spec.maturity_date,
        spec.frequency,
        eom=spec.eom,
        adjustment=spec.adjustment,
    )
    remaining = [p for p in sched.periods if p.accrual_end > spec.settlement_date]
    if not remaining:
        raise DemandModelError(f"Reference bond {spec.bond_id} has no remaining cash flows")

    cfs: list[float] = []
    taus: list[float] = []
    z_rates: list[float] = []
    for idx, period in enumerate(remaining):
        cf = float(period_coupon(period, spec.coupon_rate, spec.frequency, spec.day_count))
        if idx == len(remaining) - 1:
            cf += 100.0
        pay_days = max(0, (period.payment_date - spec.settlement_date).days)
        tau_dec = Decimal(pay_days) / Decimal(365)
        z_dec, _ = curve.zero_rate(tau_dec)
        cfs.append(cf)
        taus.append(pay_days / 365.0)
        z_rates.append(float(z_dec))

    taus_arr = np.array(taus, dtype=np.float64)
    if not np.any(taus_arr > 0.0):
        raise DemandModelError(
            f"Reference bond {spec.bond_id} has no positive payment tenors for spread duration"
        )
    return BondCurveCashFlows(
        cash_flows=np.array(cfs, dtype=np.float64),
        taus=taus_arr,
        zero_rates=np.array(z_rates, dtype=np.float64),
    )


def generate_synthetic_order_book(
    *,
    seed: int = 42,
    n: int = 50,
    true_a: float = 100.0,
    true_beta: float = 60.0,
    noise_sigma: float = 0.05,
    spread_min: float = 0.0020,
    spread_max: float = 0.0300,
) -> list[OrderBookPoint]:
    """Generate a seeded synthetic order book Q = A * exp(beta * s) * lognormal noise."""
    if n < 2:
        raise DemandModelError(f"Order book requires at least 2 points, got {n}")
    rng = np.random.default_rng(seed)
    spreads = np.linspace(spread_min, spread_max, n, dtype=np.float64)
    noise = np.exp(rng.normal(0.0, noise_sigma, size=n)) if noise_sigma > 0.0 else np.ones(n)
    quantities = true_a * np.exp(true_beta * spreads) * noise
    return [OrderBookPoint(spread=float(s), quantity=float(q)) for s, q in zip(spreads, quantities)]


def fit_log_linear_demand(book: Sequence[OrderBookPoint]) -> DemandFit:
    """Fit ln Q = ln A + beta * s by OLS and require beta > 0."""
    n = len(book)
    if n < 2:
        raise DemandModelError(f"OLS demand fit requires at least 2 observations, got {n}")

    s = np.array([pt.spread for pt in book], dtype=np.float64)
    q = np.array([pt.quantity for pt in book], dtype=np.float64)
    if not np.all(np.isfinite(s)) or not np.all(np.isfinite(q)):
        raise DemandModelError("Order book contains non-finite spread or quantity")
    if np.any(q <= 0.0):
        raise DemandModelError("Order book quantities must be strictly positive for ln(Q)")

    s_mean = float(np.mean(s))
    ds = s - s_mean
    ss_xx = float(np.sum(ds * ds))
    if ss_xx <= 0.0:
        raise DemandModelError("Order book spreads have zero variance; cannot fit slope")

    ln_q = np.log(q)
    y_mean = float(np.mean(ln_q))
    dy = ln_q - y_mean
    beta = float(np.sum(ds * dy)) / ss_xx
    if beta <= 0.0:
        raise DemandModelError(
            f"Fitted demand sensitivity beta must be > 0, got beta={beta:.6f}"
        )

    ln_a = y_mean - beta * s_mean
    y_hat = ln_a + beta * s
    ss_res = float(np.sum((ln_q - y_hat) ** 2))
    ss_tot = float(np.sum(dy * dy))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0

    return DemandFit(
        amplitude_a=float(np.exp(ln_a)),
        beta=beta,
        r_squared=r_squared,
        n=n,
    )


def price_and_spread_duration(
    flows: BondCurveCashFlows,
    spread: float,
) -> tuple[float, float]:
    """Compute curve dirty price P(s) and positive spread duration D_s(s)."""
    pos = flows.taus > 0.0
    exponents = np.where(pos, -(flows.zero_rates + spread) * flows.taus, 0.0)
    pvs = flows.cash_flows * np.exp(exponents)
    dirty = float(np.sum(pvs))
    if dirty <= 0.0 or not np.isfinite(dirty):
        raise DemandModelError(f"Non-positive or non-finite curve price {dirty} at spread {spread}")
    weighted = float(np.sum(np.where(pos, flows.taus * pvs, 0.0)))
    d_s = weighted / dirty
    if d_s <= 0.0:
        raise DemandModelError(f"Spread duration must be > 0, got {d_s}")
    return dirty, d_s


def analyze_bond_demand(
    spec: BondSpec,
    curve: ZeroCurve,
    book: Sequence[OrderBookPoint],
    *,
    eval_spread: float | None = None,
    fd_step: float = 1e-6,
) -> tuple[DemandFit, ElasticityAnalysis]:
    """Fit demand on `book` and evaluate analytic & finite-difference elasticity."""
    fit = fit_log_linear_demand(book)
    flows = extract_bond_curve_cashflows(spec, curve)

    if eval_spread is None:
        if spec.quote_yield is not None or spec.quote_clean_price is not None:
            ref_res = price_bond_reference(spec, curve, strict_curve=False)
            if ref_res.status == "OK" and ref_res.z_spread is not None:
                eval_spread = float(ref_res.z_spread)
        if eval_spread is None:
            eval_spread = float(np.mean([pt.spread for pt in book]))

    dirty, d_s = price_and_spread_duration(flows, eval_spread)
    elasticity = -fit.beta / d_s

    p_up, _ = price_and_spread_duration(flows, eval_spread + fd_step)
    p_dn, _ = price_and_spread_duration(flows, eval_spread - fd_step)
    dln_q = 2.0 * fit.beta * fd_step
    dln_p = float(np.log(p_up) - np.log(p_dn))
    elasticity_fd = dln_q / dln_p

    classification = "elastic" if abs(elasticity) > 1.0 else "inelastic"
    analysis = ElasticityAnalysis(
        bond_id=spec.bond_id,
        eval_spread=float(eval_spread),
        dirty_price=dirty,
        spread_duration=d_s,
        elasticity=elasticity,
        elasticity_fd=elasticity_fd,
        classification=classification,
    )
    return fit, analysis
