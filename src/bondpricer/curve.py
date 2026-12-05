"""Continuously compounded zero-rate curve loading, validation, and discounting."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from typing import Iterable

from bondpricer.daycount import DECIMAL_PREC
from bondpricer.errors import FatalInputError


@dataclass(frozen=True)
class CurvePillar:
    """Single zero-curve node with tenor in ACT/365F years and continuous zero rate."""

    tenor_years: Decimal
    zero_rate: Decimal


class ZeroCurve:
    """Piecewise-linear continuously-compounded zero-rate curve anchored at settlement."""

    def __init__(self, pillars: Iterable[CurvePillar]) -> None:
        pillar_list = tuple(pillars)
        if not pillar_list:
            raise FatalInputError("Zero curve must contain at least one pillar")

        prev_tenor: Decimal | None = None
        for idx, pillar in enumerate(pillar_list):
            if not pillar.tenor_years.is_finite() or pillar.tenor_years <= Decimal(0):
                raise FatalInputError(
                    f"Curve pillar {idx} tenor_years must be finite and > 0, got {pillar.tenor_years}"
                )
            if not pillar.zero_rate.is_finite():
                raise FatalInputError(
                    f"Curve pillar {idx} zero_rate must be finite, got {pillar.zero_rate}"
                )
            if prev_tenor is not None and pillar.tenor_years <= prev_tenor:
                raise FatalInputError(
                    f"Curve tenors must be strictly increasing: {prev_tenor} followed by {pillar.tenor_years}"
                )
            prev_tenor = pillar.tenor_years

        self.pillars: tuple[CurvePillar, ...] = pillar_list
        self.tenors_float: tuple[float, ...] = tuple(float(p.tenor_years) for p in pillar_list)
        self.rates_float: tuple[float, ...] = tuple(float(p.zero_rate) for p in pillar_list)

    @property
    def min_tenor(self) -> Decimal:
        return self.pillars[0].tenor_years

    @property
    def max_tenor(self) -> Decimal:
        return self.pillars[-1].tenor_years

    @classmethod
    def from_csv_rows(cls, rows: Iterable[dict[str, str]]) -> "ZeroCurve":
        """Build and validate a ZeroCurve from parsed CSV row dicts."""
        pillars: list[CurvePillar] = []
        for idx, row in enumerate(rows):
            tenor_raw = (row.get("tenor_years") or "").strip()
            rate_raw = (row.get("zero_rate") or "").strip()
            if not tenor_raw or not rate_raw:
                raise FatalInputError(f"Curve row {idx} has blank tenor_years or zero_rate")
            try:
                tenor = Decimal(tenor_raw)
                rate = Decimal(rate_raw)
            except InvalidOperation as exc:
                raise FatalInputError(
                    f"Curve row {idx} contains invalid decimal: {row!r}"
                ) from exc
            pillars.append(CurvePillar(tenor_years=tenor, zero_rate=rate))
        return cls(pillars)

    def zero_rate(self, tenor_years: Decimal) -> tuple[Decimal, bool]:
        """Interpolate zero rate z(t) and indicate if long-end flat extrapolation occurred.

        Short end (t <= first pillar): flat at first rate, silently (extrapolated=False).
        Long end (t > last pillar): flat at last rate with extrapolated=True.
        """
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            if tenor_years <= self.pillars[0].tenor_years:
                return self.pillars[0].zero_rate, False
            if tenor_years > self.pillars[-1].tenor_years:
                return self.pillars[-1].zero_rate, True

            for idx in range(len(self.pillars) - 1):
                p0 = self.pillars[idx]
                p1 = self.pillars[idx + 1]
                if tenor_years == p0.tenor_years:
                    return p0.zero_rate, False
                if tenor_years == p1.tenor_years:
                    return p1.zero_rate, False
                if p0.tenor_years < tenor_years < p1.tenor_years:
                    weight = (tenor_years - p0.tenor_years) / (p1.tenor_years - p0.tenor_years)
                    rate = p0.zero_rate + (p1.zero_rate - p0.zero_rate) * weight
                    return rate, False

            return self.pillars[-1].zero_rate, False

    def discount_factor(self, tenor_years: Decimal, spread: Decimal = Decimal(0)) -> tuple[Decimal, bool]:
        """Compute exp(-(z(t) + spread) * t) for t >= 0."""
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            if tenor_years <= Decimal(0):
                return Decimal(1), False
            z_rate, extrapolated = self.zero_rate(tenor_years)
            df = (-(z_rate + spread) * tenor_years).exp()
            return df, extrapolated
