"""Unit tests for zero-rate curve validation, interpolation, and discounting."""

from decimal import Decimal, localcontext

import pytest

from bondpricer.curve import CurvePillar, ZeroCurve
from bondpricer.daycount import DECIMAL_PREC
from bondpricer.errors import FatalInputError


def test_curve_validation_fatal_errors() -> None:
    with pytest.raises(FatalInputError):
        ZeroCurve([])

    with pytest.raises(FatalInputError):
        ZeroCurve([CurvePillar(Decimal("0"), Decimal("0.04"))])

    with pytest.raises(FatalInputError):
        ZeroCurve([
            CurvePillar(Decimal("1"), Decimal("0.04")),
            CurvePillar(Decimal("1"), Decimal("0.045")),
        ])

    with pytest.raises(FatalInputError):
        ZeroCurve([
            CurvePillar(Decimal("2"), Decimal("0.04")),
            CurvePillar(Decimal("1"), Decimal("0.045")),
        ])

    with pytest.raises(FatalInputError):
        ZeroCurve.from_csv_rows([{"tenor_years": "1.0", "zero_rate": "NaN"}])

    with pytest.raises(FatalInputError):
        ZeroCurve.from_csv_rows([{"tenor_years": "1.0", "zero_rate": ""}])


def test_curve_pillars_interpolation_and_extrapolation() -> None:
    curve = ZeroCurve([
        CurvePillar(Decimal("1.0"), Decimal("0.04")),
        CurvePillar(Decimal("3.0"), Decimal("0.06")),
    ])

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        # Exact pillars reproduced with extrapolated=False.
        assert curve.zero_rate(Decimal("1.0")) == (Decimal("0.04"), False)
        assert curve.zero_rate(Decimal("3.0")) == (Decimal("0.06"), False)

        # Midpoint t=2.0 -> linearly interpolated z(2) = 0.05, DF(2) = exp(-0.10).
        z_mid, extrap_mid = curve.zero_rate(Decimal("2.0"))
        assert z_mid == Decimal("0.05")
        assert extrap_mid is False
        df_mid, _ = curve.discount_factor(Decimal("2.0"))
        assert abs(df_mid - Decimal("-0.10").exp()) <= Decimal("1e-48")

        # Short end t=0.25 -> flat at first rate silently (extrapolated=False).
        assert curve.zero_rate(Decimal("0.25")) == (Decimal("0.04"), False)

        # Long end t=5.0 -> flat at last rate with extrapolated=True.
        assert curve.zero_rate(Decimal("5.0")) == (Decimal("0.06"), True)

        # DF(0) == 1.
        assert curve.discount_factor(Decimal("0")) == (Decimal(1), False)


def test_curve_allows_negative_zero_rates() -> None:
    curve = ZeroCurve([
        CurvePillar(Decimal("1.0"), Decimal("-0.01")),
        CurvePillar(Decimal("2.0"), Decimal("-0.005")),
    ])
    df1, _ = curve.discount_factor(Decimal("1.0"))
    assert df1 > Decimal(1)
