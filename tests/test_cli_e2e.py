"""End-to-end CLI smoke tests."""

import csv
import json
from pathlib import Path

from bondpricer.cli import main


def test_cli_price_and_demand_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    rc_price = main(["price", "--out", str(out_dir)])
    assert rc_price == 0

    results_csv = out_dir / "results.csv"
    summary_json = out_dir / "summary.json"
    assert results_csv.is_file()
    assert summary_json.is_file()

    with results_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["bond_id"] for r in rows] == ["BOND_001", "BOND_002"]

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["total"] == 2

    rc_demand = main(["demand", "--out", str(out_dir)])
    assert rc_demand == 0
    assert (out_dir / "demand.json").is_file()


def test_cli_missing_file_returns_exit_code_2(tmp_path: Path) -> None:
    rc = main(["price", "--bonds", str(tmp_path / "missing.csv"), "--out", str(tmp_path / "out")])
    assert rc == 2
