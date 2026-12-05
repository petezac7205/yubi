"""Bond specification and per-row input validation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation

from bondpricer.daycount import DayCount
from bondpricer.errors import ErrorCode
from bondpricer.schedule import Adjustment

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_VALID_FREQUENCIES = {1, 2, 4, 12}
_DAY_COUNT_MAP = {dc.value: dc for dc in DayCount}
_ADJUSTMENT_MAP = {adj.value: adj for adj in Adjustment}


class BondValidationError(Exception):
    """Per-row validation error mapped to an ErrorCode."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class BondSpec:
    """Validated fixed-rate bullet bond specification (face and redemption = 100)."""

    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal
    frequency: int
    day_count: DayCount
    settlement_date: date
    eom: bool = False
    adjustment: Adjustment = Adjustment.NONE
    quote_yield: Decimal | None = None
    quote_clean_price: Decimal | None = None


def _parse_iso_date(raw: str, field_name: str) -> date:
    val = raw.strip()
    if not _ISO_DATE_RE.match(val):
        raise BondValidationError(
            ErrorCode.INVALID_FIELD, f"{field_name} must be YYYY-MM-DD, got {raw!r}"
        )
    try:
        return date.fromisoformat(val)
    except ValueError as exc:
        raise BondValidationError(
            ErrorCode.INVALID_FIELD, f"{field_name} is not a valid calendar date: {raw!r}"
        ) from exc


def _parse_decimal(raw: str, field_name: str) -> Decimal:
    val = raw.strip()
    try:
        dec = Decimal(val)
    except InvalidOperation as exc:
        raise BondValidationError(
            ErrorCode.INVALID_FIELD, f"{field_name} is not a valid decimal: {raw!r}"
        ) from exc
    if not dec.is_finite():
        raise BondValidationError(
            ErrorCode.INVALID_FIELD, f"{field_name} must be finite, got {raw!r}"
        )
    return dec


def _parse_bool(raw: str | None, field_name: str, default: bool = False) -> bool:
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in ("true", "1", "yes"):
        return True
    if val in ("false", "0", "no"):
        return False
    raise BondValidationError(
        ErrorCode.INVALID_FIELD, f"{field_name} must be boolean, got {raw!r}"
    )


def parse_bond_row(row: dict[str, str]) -> BondSpec:
    """Validate and parse a CSV row dictionary into a BondSpec."""
    bond_id = (row.get("bond_id") or "").strip()
    if not bond_id:
        raise BondValidationError(ErrorCode.INVALID_FIELD, "bond_id must be non-empty")

    issue_date = _parse_iso_date(row.get("issue_date") or "", "issue_date")
    maturity_date = _parse_iso_date(row.get("maturity_date") or "", "maturity_date")
    settlement_date = _parse_iso_date(row.get("settlement_date") or "", "settlement_date")

    coupon_raw = row.get("coupon_rate") or ""
    if coupon_raw.strip() == "":
        raise BondValidationError(ErrorCode.INVALID_FIELD, "coupon_rate is required")
    coupon_rate = _parse_decimal(coupon_raw, "coupon_rate")
    if coupon_rate < Decimal(0) or coupon_rate > Decimal(1):
        raise BondValidationError(
            ErrorCode.INVALID_FIELD,
            f"coupon_rate must be in [0, 1], got {coupon_rate}",
        )

    freq_raw = (row.get("frequency") or "").strip()
    try:
        frequency = int(freq_raw)
    except ValueError as exc:
        raise BondValidationError(
            ErrorCode.INVALID_FIELD, f"frequency must be integer in {{1,2,4,12}}, got {freq_raw!r}"
        ) from exc
    if frequency not in _VALID_FREQUENCIES:
        raise BondValidationError(
            ErrorCode.INVALID_FIELD, f"frequency must be in {{1,2,4,12}}, got {frequency}"
        )

    dc_raw = (row.get("day_count") or "").strip()
    if not dc_raw:
        raise BondValidationError(ErrorCode.INVALID_FIELD, "day_count is required")
    day_count = _DAY_COUNT_MAP.get(dc_raw)
    if day_count is None:
        raise BondValidationError(
            ErrorCode.UNSUPPORTED_CONVENTION, f"Unsupported day_count: {dc_raw!r}"
        )

    eom = _parse_bool(row.get("eom"), "eom", default=False)

    adj_raw = (row.get("adjustment") or "").strip()
    if not adj_raw:
        adjustment = Adjustment.NONE
    else:
        adjustment = _ADJUSTMENT_MAP.get(adj_raw)
        if adjustment is None:
            raise BondValidationError(
                ErrorCode.UNSUPPORTED_CONVENTION, f"Unsupported adjustment: {adj_raw!r}"
            )

    stub_raw = (row.get("stub_type") or "").strip().upper()
    if stub_raw not in ("", "NONE", "SHORT_FIRST"):
        raise BondValidationError(
            ErrorCode.UNSUPPORTED_CONVENTION, f"Unsupported stub_type: {stub_raw!r}"
        )

    if maturity_date <= issue_date:
        raise BondValidationError(
            ErrorCode.INVALID_FIELD,
            f"maturity_date {maturity_date} must be > issue_date {issue_date}",
        )
    if settlement_date < issue_date:
        raise BondValidationError(
            ErrorCode.SETTLE_BEFORE_ISSUE,
            f"settlement_date {settlement_date} is before issue_date {issue_date}",
        )
    if settlement_date >= maturity_date:
        raise BondValidationError(
            ErrorCode.MATURED,
            f"settlement_date {settlement_date} is on or after maturity_date {maturity_date}",
        )

    qy_raw = (row.get("quote_yield") or "").strip()
    qp_raw = (row.get("quote_clean_price") or "").strip()
    if qy_raw and qp_raw:
        raise BondValidationError(
            ErrorCode.AMBIGUOUS_QUOTE,
            "At most one of quote_yield and quote_clean_price may be provided",
        )

    quote_yield = _parse_decimal(qy_raw, "quote_yield") if qy_raw else None
    if quote_yield is not None and quote_yield <= Decimal(-frequency):
        raise BondValidationError(
            ErrorCode.INVALID_FIELD,
            f"quote_yield {quote_yield} must be > -frequency ({-frequency})",
        )

    quote_clean_price = _parse_decimal(qp_raw, "quote_clean_price") if qp_raw else None
    if quote_clean_price is not None and quote_clean_price <= Decimal(0):
        raise BondValidationError(
            ErrorCode.NONPOSITIVE_PRICE,
            f"quote_clean_price must be > 0, got {quote_clean_price}",
        )

    return BondSpec(
        bond_id=bond_id,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_rate=coupon_rate,
        frequency=frequency,
        day_count=day_count,
        settlement_date=settlement_date,
        eom=eom,
        adjustment=adjustment,
        quote_yield=quote_yield,
        quote_clean_price=quote_clean_price,
    )
