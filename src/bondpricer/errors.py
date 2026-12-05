"""Error codes and fatal input exceptions."""

from enum import Enum


class ErrorCode(str, Enum):
    INVALID_FIELD = "INVALID_FIELD"
    UNSUPPORTED_CONVENTION = "UNSUPPORTED_CONVENTION"
    MATURED = "MATURED"
    SETTLE_BEFORE_ISSUE = "SETTLE_BEFORE_ISSUE"
    AMBIGUOUS_QUOTE = "AMBIGUOUS_QUOTE"
    NONPOSITIVE_PRICE = "NONPOSITIVE_PRICE"
    SOLVER_NOT_BRACKETED = "SOLVER_NOT_BRACKETED"
    SOLVER_NOT_CONVERGED = "SOLVER_NOT_CONVERGED"
    CURVE_RANGE_EXCEEDED = "CURVE_RANGE_EXCEEDED"


class FatalInputError(Exception):
    """Raised on file-level input or curve validation errors (CLI exit code 2)."""
