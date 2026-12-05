"""Unit tests for the shared Decimal bisection solver."""

from decimal import Decimal, localcontext

import pytest

from bondpricer.daycount import DECIMAL_PREC
from bondpricer.errors import ErrorCode
from bondpricer.solver import SolverError, bisect_decimal


def test_bisect_known_rational_and_exponential_roots() -> None:
    # Solve 100 / (1 + x) = 80 -> exact root x = 0.25.
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        root = bisect_decimal(
            lambda x: Decimal(100) / (Decimal(1) + x),
            Decimal(80),
        )
        assert abs(root - Decimal("0.25")) <= Decimal("1e-12")

        # Solve 100 * exp(-2x) = 90 -> x = -ln(0.9) / 2.
        expected = -(Decimal("0.9").ln()) / Decimal(2)
        exp_root = bisect_decimal(
            lambda x: Decimal(100) * (Decimal(-2) * x).exp(),
            Decimal(90),
        )
        assert abs(exp_root - expected) <= Decimal("1e-12")


def test_bisect_negative_root_and_endpoints() -> None:
    # Solve 100 / (1 + x) = 125 -> exact root x = -0.20 (negative yield).
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        root = bisect_decimal(
            lambda x: Decimal(100) / (Decimal(1) + x),
            Decimal(125),
        )
        assert abs(root - Decimal("-0.2")) <= Decimal("1e-12")

        # Exact endpoint roots -0.5 and 10.0.
        assert bisect_decimal(lambda x: -x, Decimal("0.5")) == Decimal("-0.5")
        assert bisect_decimal(lambda x: -x, Decimal("-10.0")) == Decimal("10.0")


def test_bisect_not_bracketed_and_not_converged() -> None:
    # Target outside [f(10.0), f(-0.5)] triggers SOLVER_NOT_BRACKETED.
    with pytest.raises(SolverError) as exc_info:
        bisect_decimal(lambda x: Decimal(100) / (Decimal(1) + x), Decimal(250))
    assert exc_info.value.code == ErrorCode.SOLVER_NOT_BRACKETED

    with pytest.raises(SolverError) as exc_info_low:
        bisect_decimal(lambda x: Decimal(100) / (Decimal(1) + x), Decimal(5))
    assert exc_info_low.value.code == ErrorCode.SOLVER_NOT_BRACKETED

    # Too few iterations triggers SOLVER_NOT_CONVERGED.
    with pytest.raises(SolverError) as exc_conv:
        bisect_decimal(
            lambda x: Decimal(100) / (Decimal(1) + x),
            Decimal(80),
            max_iter=3,
        )
    assert exc_conv.value.code == ErrorCode.SOLVER_NOT_CONVERGED


def test_bisect_retains_50_digit_precision_inside_solver() -> None:
    seen_digits: list[int] = []

    def fn(x: Decimal) -> Decimal:
        val = Decimal(1) / (Decimal(3) + x)
        seen_digits.append(len(val.as_tuple().digits))
        return val

    root = bisect_decimal(fn, Decimal("0.25"))
    assert abs(root - Decimal(1)) <= Decimal("1e-12")
    assert max(seen_digits) == DECIMAL_PREC
