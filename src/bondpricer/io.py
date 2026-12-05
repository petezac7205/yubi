"""CSV and JSON I/O adapter for bondpricer."""

import csv
import json
from pathlib import Path
from typing import Any, Sequence

from bondpricer.engine import BondOutputRow
from bondpricer.errors import FatalInputError

REQUIRED_BOND_COLUMNS = (
    "bond_id",
    "issue_date",
    "maturity_date",
    "coupon_rate",
    "frequency",
    "day_count",
    "settlement_date",
)

REQUIRED_CURVE_COLUMNS = ("tenor_years", "zero_rate")
REQUIRED_BOOK_COLUMNS = ("spread", "quantity")

OUTPUT_COLUMNS = (
    "bond_id",
    "status",
    "error_code",
    "error_message",
    "warnings",
    "accrued",
    "clean_price",
    "dirty_price",
    "yield",
    "macaulay_duration",
    "modified_duration",
    "convexity",
    "dv01",
    "curve_clean_price",
    "curve_dirty_price",
    "z_spread",
    "z_spread_status",
)


def read_csv_rows(path: Path, required_columns: tuple[str, ...]) -> list[dict[str, str]]:
    """Read a CSV file and verify required header columns exist."""
    if not path.is_file():
        raise FatalInputError(f"Input file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise FatalInputError(f"CSV file is empty or missing header: {path}")
        missing = [col for col in required_columns if col not in reader.fieldnames]
        if missing:
            raise FatalInputError(f"Missing required columns {missing} in {path}")
        return list(reader)


def format_float_10dp(value: float | None) -> str:
    """Format float to 10 decimal places without signed negative zero."""
    if value is None:
        return ""
    if abs(value) < 0.5e-10:
        return "0.0000000000"
    return f"{value:.10f}"


def output_row_to_dict(row: BondOutputRow) -> dict[str, str]:
    """Convert a BondOutputRow to CSV-serializable strings."""
    return {
        "bond_id": row.bond_id,
        "status": row.status,
        "error_code": row.error_code.value if row.error_code is not None else "",
        "error_message": row.error_message,
        "warnings": ";".join(row.warnings),
        "accrued": format_float_10dp(row.accrued),
        "clean_price": format_float_10dp(row.clean_price),
        "dirty_price": format_float_10dp(row.dirty_price),
        "yield": format_float_10dp(row.yield_rate),
        "macaulay_duration": format_float_10dp(row.macaulay_duration),
        "modified_duration": format_float_10dp(row.modified_duration),
        "convexity": format_float_10dp(row.convexity),
        "dv01": format_float_10dp(row.dv01),
        "curve_clean_price": format_float_10dp(row.curve_clean_price),
        "curve_dirty_price": format_float_10dp(row.curve_dirty_price),
        "z_spread": format_float_10dp(row.z_spread),
        "z_spread_status": row.z_spread_status,
    }


def build_pricing_summary(
    results: Sequence[BondOutputRow],
    *,
    strict_curve: bool,
) -> dict[str, Any]:
    """Build deterministic batch summary counts and error histogram (no timings/timestamps)."""
    ok_count = 0
    error_count = 0
    error_hist: dict[str, int] = {}
    warning_hist: dict[str, int] = {}

    for row in results:
        if row.status == "OK":
            ok_count += 1
        else:
            error_count += 1
            code_key = row.error_code.value if row.error_code is not None else "UNKNOWN"
            error_hist[code_key] = error_hist.get(code_key, 0) + 1
        for warn in row.warnings:
            warning_hist[warn] = warning_hist.get(warn, 0) + 1

    return {
        "total": len(results),
        "ok": ok_count,
        "error": error_count,
        "error_histogram": dict(sorted(error_hist.items())),
        "warning_histogram": dict(sorted(warning_hist.items())),
        "strict_curve": bool(strict_curve),
    }


def write_pricing_outputs(
    out_dir: Path,
    rows: list[dict[str, str]],
    summary: dict[str, Any],
) -> tuple[Path, Path]:
    """Write deterministic pricing CSV and summary.json into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results.csv"
    summary_path = out_dir / "summary.json"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in OUTPUT_COLUMNS})
    with summary_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, indent=2, sort_keys=False)
        handle.write("\n")
    return csv_path, summary_path


def write_json_output(path: Path, payload: dict[str, Any]) -> Path:
    """Write a deterministic JSON document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")
    return path
