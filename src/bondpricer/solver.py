"""Bisection root solver shared across reference (Decimal) and batch (NumPy) paths."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Callable

from bondpricer.daycount import DECIMAL_PREC
from bondpricer.errors import ErrorCode

SOLVER_LOW = -0.5
SOLVER_HIGH = 10.0
SOLVER_MAX_ITER = 100
SOLVER_TOL = 1e-12

SOLVER_LOW_DEC = Decimal("-0.5")
SOLVER_HIGH_DEC = Decimal("10.0")
SOLVER_TOL_DEC = Decimal("1e-12")


class SolverError(Exception):
    """Raised when solver preconditions, bracketing, or convergence fail."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def bisect_decimal(
    fn: Callable[[Decimal], Decimal],
    target: Decimal,
    *,
    low: Decimal = SOLVER_LOW_DEC,
    high: Decimal = SOLVER_HIGH_DEC,
    max_iter: int = SOLVER_MAX_ITER,
    tol: Decimal = SOLVER_TOL_DEC,
) -> Decimal:
    """Solve fn(x) = target for strictly decreasing continuous fn on [low, high]."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        lo = low
        hi = high
        f_lo = fn(lo)
        f_hi = fn(hi)

        if f_lo == target:
            if f_lo <= f_hi:
                raise SolverError(
                    ErrorCode.INVALID_FIELD,
                    "bisect_decimal requires a strictly decreasing function on [low, high]",
                )
            return lo
        if f_hi == target:
            if f_lo <= f_hi:
                raise SolverError(
                    ErrorCode.INVALID_FIELD,
                    "bisect_decimal requires a strictly decreasing function on [low, high]",
                )
            return hi
        if f_lo <= f_hi:
            raise SolverError(
                ErrorCode.INVALID_FIELD,
                "bisect_decimal requires a strictly decreasing function on [low, high]",
            )
        if target > f_lo or target < f_hi:
            raise SolverError(
                ErrorCode.SOLVER_NOT_BRACKETED,
                (
                    f"Target {target} is outside supported solver range [{low}, {high}] "
                    f"(function range [{f_hi}, {f_lo}]); a valid solution may exist beyond it"
                ),
            )

        two = Decimal(2)
        for _ in range(max_iter):
            if (hi - lo) <= tol:
                return (lo + hi) / two
            mid = (lo + hi) / two
            f_mid = fn(mid)
            if f_mid == target:
                return mid
            if f_mid > target:
                lo = mid
            else:
                hi = mid

        if (hi - lo) <= tol:
            return (lo + hi) / two

        raise SolverError(
            ErrorCode.SOLVER_NOT_CONVERGED,
            f"Bisection did not reach width <= {tol} within {max_iter} iterations",
        )
