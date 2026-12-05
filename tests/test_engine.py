"""Unit and parity tests for the vectorized NumPy batch engine."""

from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal

import numpy as np

from bondpricer.bond import BondSpec
from bondpricer.curve import CurvePillar, ZeroCurve
from bondpricer.daycount import DayCount
from bondpricer.engine import _bisect_vectorized, price_batch_rows, price_batch_specs
from bondpricer.errors import ErrorCode
from bondpricer.reference import price_bond_reference
from bondpricer.schedule import Adjustment


def _sample_curve() -> ZeroCurve:
    return ZeroCurve([
        CurvePillar(Decimal("0.25"), Decimal("0.032")),
        CurvePillar(Decimal("0.50"), Decimal("0.036")),
        CurvePillar(Decimal("1.00"), Decimal("0.041")),
        CurvePillar(Decimal("2.00"), Decimal("0.045")),
        CurvePillar(Decimal("5.00"), Decimal("0.049")),
        CurvePillar(Decimal("10.0"), Decimal("0.052")),
    ])


def _generate_seeded_specs(n: int = 600, seed: int = 20261205) -> list[BondSpec]:
    rng = random.Random(seed)
    dcs = list(DayCount)
    freqs = (1, 2, 4, 12)
    adjs = list(Adjustment)
    specs: list[BondSpec] = []

    for i in range(n):
        issue = date(2015, 1, 1) + timedelta(days=rng.randint(0, 2500))
        # Mix regular/EOM/day-31 and arbitrary dates
        if i % 5 == 0:
            issue = date(issue.year, issue.month, 28 if issue.month == 2 else 30)
        mat_years = rng.randint(1, 15)
        maturity = date(issue.year + mat_years, issue.month, min(issue.day, 28))
        if i % 7 == 0:
            # Month-end maturity for EOM testing
            next_m = date(maturity.year + (1 if maturity.month == 12 else 0), (maturity.month % 12) + 1, 1)
            maturity = next_m - timedelta(days=1)

        total_days = (maturity - issue).days
        settle = issue + timedelta(days=rng.randint(0, total_days - 2))
        freq = freqs[i % len(freqs)]
        dc = dcs[rng.randrange(len(dcs))]
        adj = adjs[rng.randrange(len(adjs))]
        eom = bool(i % 3 == 0)

        # Mix zero coupon and coupon-bearing bonds
        if i % 10 == 0:
            coupon = Decimal("0")
        else:
            coupon = Decimal(rng.randint(50, 1200)) / Decimal(10000)

        mode = i % 3
        quote_yield: Decimal | None = None
        quote_clean: Decimal | None = None
        if mode == 0:
            # Include negative yields down to -3%
            quote_yield = Decimal(rng.randint(-300, 1200)) / Decimal(10000)
        elif mode == 1:
            quote_clean = Decimal(rng.randint(6000, 14000)) / Decimal(100)

        specs.append(
            BondSpec(
                bond_id=f"SEED_{i:04d}",
                issue_date=issue,
                maturity_date=maturity,
                coupon_rate=coupon,
                frequency=freq,
                day_count=dc,
                settlement_date=settle,
                eom=eom,
                adjustment=adj,
                quote_yield=quote_yield,
                quote_clean_price=quote_clean,
            )
        )
    return specs


def test_parity_with_decimal_reference_600_seeded_bonds() -> None:
    curve = _sample_curve()
    specs = _generate_seeded_specs(600, seed=20261205)

    batch_rows = price_batch_specs(specs, curve, strict_curve=False)
    ref_rows = [price_bond_reference(s, curve, strict_curve=False) for s in specs]

    assert len(batch_rows) == len(ref_rows) == 600

    max_d_clean = 0.0
    max_d_dirty = 0.0
    max_d_yield = 0.0
    max_d_zspread = 0.0
    max_d_curve_dirty = 0.0
    max_d_mac = 0.0
    max_d_mod = 0.0
    max_d_conv = 0.0
    max_d_dv01 = 0.0

    ok_count = 0
    for b, r in zip(batch_rows, ref_rows):
        assert b.bond_id == r.bond_id
        assert b.status == r.status
        assert b.error_code == r.error_code
        assert b.warnings == r.warnings
        assert b.z_spread_status == r.z_spread_status

        if r.status == "OK":
            ok_count += 1
            assert b.accrued is not None and r.accrued is not None
            assert abs(b.accrued - float(r.accrued)) <= 1e-11
            d_cd = abs(b.curve_dirty_price - float(r.curve_dirty_price))
            max_d_curve_dirty = max(max_d_curve_dirty, d_cd)

            if r.yield_rate is not None:
                max_d_clean = max(max_d_clean, abs(b.clean_price - float(r.clean_price)))
                max_d_dirty = max(max_d_dirty, abs(b.dirty_price - float(r.dirty_price)))
                max_d_yield = max(max_d_yield, abs(b.yield_rate - float(r.yield_rate)))
                max_d_zspread = max(max_d_zspread, abs(b.z_spread - float(r.z_spread)))
                max_d_mac = max(max_d_mac, abs(b.macaulay_duration - float(r.macaulay_duration)))
                max_d_mod = max(max_d_mod, abs(b.modified_duration - float(r.modified_duration)))
                max_d_conv = max(max_d_conv, abs(b.convexity - float(r.convexity)))
                max_d_dv01 = max(max_d_dv01, abs(b.dv01 - float(r.dv01)))
            else:
                assert b.clean_price is None
                assert b.dirty_price is None
                assert b.yield_rate is None
                assert b.z_spread is None

    assert ok_count >= 500
    assert max_d_clean <= 1e-9, f"max |dClean|={max_d_clean}"
    assert max_d_dirty <= 1e-9, f"max |dDirty|={max_d_dirty}"
    assert max_d_curve_dirty <= 1e-9, f"max |dCurveDirty|={max_d_curve_dirty}"
    assert max_d_yield <= 1e-10, f"max |dYield|={max_d_yield}"
    assert max_d_zspread <= 1e-10, f"max |dZspread|={max_d_zspread}"
    assert max_d_mac <= 1e-9, f"max |dMac|={max_d_mac}"
    assert max_d_mod <= 1e-9, f"max |dMod|={max_d_mod}"
    assert max_d_conv <= 1e-7, f"max |dConv|={max_d_conv}"
    assert max_d_dv01 <= 1e-10, f"max |dDV01|={max_d_dv01}"


def test_every_error_code_triggered_and_isolated_in_mixed_batch() -> None:
    curve = ZeroCurve([
        CurvePillar(Decimal("0.5"), Decimal("0.04")),
        CurvePillar(Decimal("2.0"), Decimal("0.05")),
    ])
    good1 = {
        "bond_id": "GOOD_1",
        "issue_date": "2023-01-15",
        "maturity_date": "2025-01-15",
        "coupon_rate": "0.05",
        "frequency": "2",
        "day_count": "30U/360",
        "settlement_date": "2024-07-15",
        "eom": "false",
        "adjustment": "NONE",
        "quote_yield": "0.05",
        "quote_clean_price": "",
    }
    good2 = {**good1, "bond_id": "GOOD_2", "quote_yield": "", "quote_clean_price": "99.5"}
    no_quote = {**good1, "bond_id": "NO_QUOTE", "quote_yield": "", "quote_clean_price": ""}

    bad_rows = [
        {**good1, "bond_id": "ERR_INVALID", "frequency": "3"},
        {**good1, "bond_id": "ERR_CONV", "day_count": "30/360 BOND"},
        {**good1, "bond_id": "ERR_MATURED", "settlement_date": "2025-01-15"},
        {**good1, "bond_id": "ERR_BEFORE_ISSUE", "settlement_date": "2023-01-01"},
        {**good1, "bond_id": "ERR_AMBIG", "quote_clean_price": "100.0"},
        {**good1, "bond_id": "ERR_NONPOS", "quote_yield": "", "quote_clean_price": "-1.0"},
        {**good1, "bond_id": "ERR_BRACKET", "quote_yield": "", "quote_clean_price": "500.0"},
        {**good1, "bond_id": "ERR_CURVE", "maturity_date": "2028-01-15"},
    ]

    mixed = [bad_rows[0], good1, bad_rows[1], bad_rows[2], no_quote, *bad_rows[3:], good2]
    results, _ = price_batch_rows(mixed, curve, strict_curve=True)

    assert [r.bond_id for r in results] == [r["bond_id"] for r in mixed]
    by_id = {r.bond_id: r for r in results}

    assert by_id["ERR_INVALID"].error_code == ErrorCode.INVALID_FIELD
    assert by_id["ERR_CONV"].error_code == ErrorCode.UNSUPPORTED_CONVENTION
    assert by_id["ERR_MATURED"].error_code == ErrorCode.MATURED
    assert by_id["ERR_BEFORE_ISSUE"].error_code == ErrorCode.SETTLE_BEFORE_ISSUE
    assert by_id["ERR_AMBIG"].error_code == ErrorCode.AMBIGUOUS_QUOTE
    assert by_id["ERR_NONPOS"].error_code == ErrorCode.NONPOSITIVE_PRICE
    assert by_id["ERR_BRACKET"].error_code == ErrorCode.SOLVER_NOT_BRACKETED
    assert by_id["ERR_CURVE"].error_code == ErrorCode.CURVE_RANGE_EXCEEDED

    # Every error row has all-or-nothing blank numeric fields.
    for bid in (
        "ERR_INVALID",
        "ERR_CONV",
        "ERR_MATURED",
        "ERR_BEFORE_ISSUE",
        "ERR_AMBIG",
        "ERR_NONPOS",
        "ERR_BRACKET",
        "ERR_CURVE",
    ):
        err_r = by_id[bid]
        assert err_r.status == "ERROR"
        assert err_r.dirty_price is None
        assert err_r.curve_dirty_price is None
        assert err_r.z_spread is None

    # Good rows unaffected by surrounding errors.
    clean_only, _ = price_batch_rows([good1, no_quote, good2], curve, strict_curve=True)
    for g_mixed, g_clean in zip([by_id["GOOD_1"], by_id["NO_QUOTE"], by_id["GOOD_2"]], clean_only):
        assert g_mixed == g_clean


def test_vectorized_bisect_not_converged() -> None:
    _, ok, codes, _ = _bisect_vectorized(
        lambda x: 100.0 / (1.0 + x),
        np.array([80.0], dtype=np.float64),
        max_iter=3,
    )
    assert not ok[0]
    assert codes[0] == ErrorCode.SOLVER_NOT_CONVERGED


def test_ultra_long_zero_coupon_no_overflow_warnings_or_nan() -> None:
    import warnings

    curve = _sample_curve()
    ultra_long = BondSpec(
        bond_id="LONG_9999_ZC",
        issue_date=date(2024, 1, 15),
        maturity_date=date(9999, 1, 15),
        coupon_rate=Decimal("0"),
        frequency=12,
        day_count=DayCount.ACT_365F,
        settlement_date=date(2025, 1, 15),
        quote_clean_price=Decimal("50.0"),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows = price_batch_specs([ultra_long], curve, strict_curve=False)

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []
    assert len(rows) == 1
    assert rows[0].status == "OK"
    assert rows[0].yield_rate is not None and np.isfinite(rows[0].yield_rate)
    assert rows[0].z_spread is not None and np.isfinite(rows[0].z_spread)
