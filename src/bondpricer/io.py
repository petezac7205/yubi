"""CSV and JSON I/O adapter for bondpricer."""

import csv
import json
from pathlib import Path
from typing import Any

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
