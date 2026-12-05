"""Deterministic seeded generator for mixed fixed-income sample portfolios."""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

BOND_CSV_HEADERS = (
    "bond_id",
    "issue_date",
    "maturity_date",
    "coupon_rate",
    "frequency",
    "day_count",
    "settlement_date",
    "eom",
    "adjustment",
    "quote_yield",
    "quote_clean_price",
)

CURVE_CSV_HEADERS = ("tenor_years", "zero_rate")


def default_curve_rows() -> list[dict[str, str]]:
    """Return a realistic upward-sloping zero-rate curve up to 10 years."""
    return [
        {"tenor_years": "0.25", "zero_rate": "0.0320"},
        {"tenor_years": "0.50", "zero_rate": "0.0355"},
        {"tenor_years": "1.00", "zero_rate": "0.0390"},
        {"tenor_years": "2.00", "zero_rate": "0.0425"},
        {"tenor_years": "3.00", "zero_rate": "0.0450"},
        {"tenor_years": "5.00", "zero_rate": "0.0480"},
        {"tenor_years": "7.00", "zero_rate": "0.0500"},
        {"tenor_years": "10.00", "zero_rate": "0.0525"},
    ]


def _month_end(year: int, month: int) -> date:
    nxt = date(year + (1 if month == 12 else 0), (month % 12) + 1, 1)
    return nxt - timedelta(days=1)


def generate_sample_bonds(
    n: int = 2000,
    *,
    seed: int = 42,
    include_bad_rows: bool = True,
) -> list[dict[str, str]]:
    """Generate `n` deterministic bond rows with mixed conventions and deliberate bad rows."""
    rng = random.Random(seed)
    day_counts = ("30U/360", "ACT/360", "ACT/365F", "ACT/ACT ICMA")
    frequencies = (1, 2, 4, 12)
    adjustments = ("NONE", "FOLLOWING", "MODIFIED_FOLLOWING")

    rows: list[dict[str, str]] = []
    # Keep row 0 clean and predictable as the default reference bond for demand CLI.
    rows.append(
        {
            "bond_id": "BOND_0000",
            "issue_date": "2023-01-15",
            "maturity_date": "2028-01-15",
            "coupon_rate": "0.0500",
            "frequency": "2",
            "day_count": "30U/360",
            "settlement_date": "2025-07-15",
            "eom": "false",
            "adjustment": "NONE",
            "quote_yield": "0.0480",
            "quote_clean_price": "",
        }
    )

    bad_templates = [
        ("INVALID_FIELD_FREQ", {"frequency": "3"}),
        ("INVALID_FIELD_DATE", {"issue_date": "20230115"}),
        ("UNSUPPORTED_DAYCOUNT", {"day_count": "30/360 BOND"}),
        ("UNSUPPORTED_ADJ", {"adjustment": "PRECEDING"}),
        ("MATURED_BOND", {"settlement_date": "2032-01-15", "maturity_date": "2027-01-15"}),
        ("SETTLE_BEFORE_ISSUE", {"issue_date": "2025-01-15", "settlement_date": "2024-12-01"}),
        ("AMBIGUOUS_QUOTE", {"quote_yield": "0.05", "quote_clean_price": "100.0"}),
        ("NONPOSITIVE_PRICE", {"quote_yield": "", "quote_clean_price": "-5.00"}),
        ("NOT_BRACKETED_HIGH_PX", {"quote_yield": "", "quote_clean_price": "500.00"}),
    ]

    for idx in range(1, n):
        base_row: dict[str, str]
        if include_bad_rows and idx % 50 == 25:
            tag, overrides = bad_templates[(idx // 50) % len(bad_templates)]
            base_row = {
                "bond_id": f"BOND_{idx:04d}_{tag}",
                "issue_date": "2023-01-15",
                "maturity_date": "2028-01-15",
                "coupon_rate": "0.0500",
                "frequency": "2",
                "day_count": "30U/360",
                "settlement_date": "2025-07-15",
                "eom": "false",
                "adjustment": "NONE",
                "quote_yield": "0.0500",
                "quote_clean_price": "",
            }
            base_row.update(overrides)
            rows.append(base_row)
            continue

        issue = date(2016, 1, 1) + timedelta(days=rng.randint(0, 2550))
        if idx % 6 == 0:
            issue = _month_end(issue.year, issue.month)

        # Include ~15% long bonds (>10Y from settle) to exercise CURVE_EXTRAPOLATED.
        tenor_years = rng.randint(11, 15) if idx % 7 == 0 else rng.randint(1, 9)
        maturity = date(issue.year + tenor_years, issue.month, min(issue.day, 28))
        if idx % 5 == 0:
            maturity = _month_end(maturity.year, maturity.month)

        span_days = (maturity - issue).days
        settle = issue + timedelta(days=rng.randint(0, max(1, span_days - 2)))
        freq = frequencies[idx % len(frequencies)]
        dc = day_counts[rng.randrange(len(day_counts))]
        adj = adjustments[rng.randrange(len(adjustments))]
        eom = "true" if idx % 4 == 0 else "false"

        if idx % 11 == 0:
            coupon_str = "0.0000"
        else:
            coupon_str = f"{rng.randint(50, 1100) / 10000:.4f}"

        quote_mode = idx % 5
        qy = ""
        qp = ""
        if quote_mode in (0, 1):
            # Include negative yields (~10% of yield quotes).
            y_bps = rng.randint(-250, -10) if idx % 10 == 0 else rng.randint(100, 1100)
            qy = f"{y_bps / 10000:.4f}"
        elif quote_mode in (2, 3):
            qp = f"{rng.randint(7000, 13000) / 100:.2f}"
        # quote_mode == 4 leaves both blank -> UNAVAILABLE_NO_QUOTE

        rows.append(
            {
                "bond_id": f"BOND_{idx:04d}",
                "issue_date": issue.isoformat(),
                "maturity_date": maturity.isoformat(),
                "coupon_rate": coupon_str,
                "frequency": str(freq),
                "day_count": dc,
                "settlement_date": settle.isoformat(),
                "eom": eom,
                "adjustment": adj,
                "quote_yield": qy,
                "quote_clean_price": qp,
            }
        )

    return rows


def write_sample_dataset(
    bonds_path: Path,
    curve_path: Path,
    *,
    n: int = 2000,
    seed: int = 42,
    include_bad_rows: bool = True,
) -> None:
    """Write deterministic sample bonds.csv and curve.csv files."""
    bonds_path.parent.mkdir(parents=True, exist_ok=True)
    curve_path.parent.mkdir(parents=True, exist_ok=True)

    bond_rows = generate_sample_bonds(n=n, seed=seed, include_bad_rows=include_bad_rows)
    with bonds_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=BOND_CSV_HEADERS)
        writer.writeheader()
        writer.writerows(bond_rows)

    curve_rows = default_curve_rows()
    with curve_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CURVE_CSV_HEADERS)
        writer.writeheader()
        writer.writerows(curve_rows)


if __name__ == "__main__":
    pkg_dir = Path(__file__).resolve().parent
    write_sample_dataset(pkg_dir / "bonds.csv", pkg_dir / "curve.csv", n=2000, seed=42)
