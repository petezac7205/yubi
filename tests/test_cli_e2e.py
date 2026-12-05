"""End-to-end CLI tests across bundled and generated datasets."""

import csv
import json
from pathlib import Path

from bondpricer.cli import main
from bondpricer.io import OUTPUT_COLUMNS
from bondpricer.sample_data.generator import write_sample_dataset


def test_cli_price_bundled_2000_bonds_e2e(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    rc = main(["price", "--out", str(out_dir)])
    assert rc == 0

    results_csv = out_dir / "results.csv"
    summary_json = out_dir / "summary.json"
    assert results_csv.is_file()
    assert summary_json.is_file()

    with results_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == OUTPUT_COLUMNS
        rows = list(reader)

    assert len(rows) == 2000
    assert rows[0]["bond_id"] == "BOND_0000"

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["total"] == 2000
    assert summary["ok"] + summary["error"] == 2000
    assert summary["error"] > 0
    assert sum(summary["error_histogram"].values()) == summary["error"]
    assert "CURVE_EXTRAPOLATED" in summary["warning_histogram"]

    # Deterministic: no timestamps or timings leaked into outputs.
    summary_text = summary_json.read_text(encoding="utf-8").lower()
    assert "timestamp" not in summary_text
    assert "elapsed" not in summary_text

    # Check 10-decimal formatting on OK rows and blank numeric fields on ERROR rows.
    for row in rows:
        if row["status"] == "OK":
            assert len(row["accrued"].split(".")[1]) == 10
            assert len(row["curve_dirty_price"].split(".")[1]) == 10
        else:
            assert row["error_code"] != ""
            assert row["accrued"] == ""
            assert row["dirty_price"] == ""
            assert row["curve_dirty_price"] == ""


def test_cli_strict_curve_and_env_vars_and_second_seed(
    tmp_path: Path, monkeypatch
) -> None:
    bonds_path = tmp_path / "seed999_bonds.csv"
    curve_path = tmp_path / "seed999_curve.csv"
    out_dir = tmp_path / "seed999_out"
    write_sample_dataset(bonds_path, curve_path, n=300, seed=999, include_bad_rows=True)

    monkeypatch.setenv("BONDPRICER_BONDS", str(bonds_path))
    monkeypatch.setenv("BONDPRICER_CURVE", str(curve_path))
    monkeypatch.setenv("BONDPRICER_OUT", str(out_dir))

    # Run via env-var defaults with --strict-curve
    rc = main(["price", "--strict-curve"])
    assert rc == 0

    with bonds_path.open("r", encoding="utf-8", newline="") as handle:
        input_ids = [r["bond_id"] for r in csv.DictReader(handle)]
    with (out_dir / "results.csv").open("r", encoding="utf-8", newline="") as handle:
        output_ids = [r["bond_id"] for r in csv.DictReader(handle)]
    assert output_ids == input_ids

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["total"] == 300
    assert summary["strict_curve"] is True
    assert summary["error_histogram"].get("CURVE_RANGE_EXCEEDED", 0) > 0


def test_cli_demand_e2e_and_custom_book(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    rc_demand = main(["demand", "--out", str(out_dir), "--seed", "42"])
    assert rc_demand == 0

    demand_path = out_dir / "demand.json"
    assert demand_path.is_file()
    data = json.loads(demand_path.read_text(encoding="utf-8"))
    assert data["bond_id"] == "BOND_0000"
    assert data["book_source"] == "synthetic"
    assert data["fit"]["beta"] > 0.0
    assert data["elasticity"]["spread_duration"] > 0.0
    assert data["elasticity"]["abs_fd_diff"] <= 1e-8
    assert data["elasticity"]["classification"] in ("elastic", "inelastic")
    assert len(data["limitations"]) >= 4

    # Custom CSV order book with negative slope triggers fatal exit code 2.
    bad_book = tmp_path / "bad_book.csv"
    bad_book.write_text("spread,quantity\n0.01,200\n0.02,100\n", encoding="utf-8")
    rc_bad = main(["demand", "--out", str(out_dir), "--book", str(bad_book)])
    assert rc_bad == 2

    # Valid custom CSV order book with explicit bond_id succeeds.
    good_book = tmp_path / "good_book.csv"
    good_book.write_text("spread,quantity\n0.01,100\n0.02,200\n0.03,400\n", encoding="utf-8")
    rc_good = main([
        "demand",
        "--out",
        str(tmp_path / "out_book"),
        "--bond-id",
        "BOND_0001",
        "--book",
        str(good_book),
    ])
    assert rc_good == 0
    data_book = json.loads((tmp_path / "out_book" / "demand.json").read_text(encoding="utf-8"))
    assert data_book["bond_id"] == "BOND_0001"
    assert data_book["seed"] is None
    assert abs(data_book["fit"]["r_squared"] - 1.0) <= 1e-9


def test_cli_fatal_errors_return_exit_code_2(tmp_path: Path) -> None:
    rc_missing = main(["price", "--bonds", str(tmp_path / "missing.csv"), "--out", str(tmp_path / "out")])
    assert rc_missing == 2

    bad_curve = tmp_path / "bad_curve.csv"
    bad_curve.write_text("tenor_years,zero_rate\n1.0,0.05\n0.5,0.04\n", encoding="utf-8")
    rc_curve = main(["price", "--curve", str(bad_curve), "--out", str(tmp_path / "out")])
    assert rc_curve == 2

    missing_col_bonds = tmp_path / "missing_col.csv"
    missing_col_bonds.write_text("bond_id,issue_date\nB1,2024-01-01\n", encoding="utf-8")
    rc_col = main(["price", "--bonds", str(missing_col_bonds), "--out", str(tmp_path / "out")])
    assert rc_col == 2
