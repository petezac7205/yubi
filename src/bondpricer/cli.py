"""CLI entry points for `bondpricer`."""

import argparse
import os
import sys
from pathlib import Path

from bondpricer.bench import format_benchmark_report, run_benchmarks
from bondpricer.curve import ZeroCurve
from bondpricer.engine import price_batch_rows
from bondpricer.errors import FatalInputError
from bondpricer.io import (
    REQUIRED_BOND_COLUMNS,
    REQUIRED_CURVE_COLUMNS,
    build_pricing_summary,
    output_row_to_dict,
    read_csv_rows,
    write_json_output,
    write_pricing_outputs,
)

SAMPLE_DIR = Path(__file__).resolve().parent / "sample_data"


def _default_bonds_path() -> Path:
    return Path(os.environ.get("BONDPRICER_BONDS", str(SAMPLE_DIR / "bonds.csv")))


def _default_curve_path() -> Path:
    return Path(os.environ.get("BONDPRICER_CURVE", str(SAMPLE_DIR / "curve.csv")))


def _default_out_path() -> Path:
    return Path(os.environ.get("BONDPRICER_OUT", "out"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bondpricer", description="Yubi Bond Pricing Engine")
    subparsers = parser.add_subparsers(dest="command", required=True)

    price_p = subparsers.add_parser("price", help="Price a batch of bonds")
    price_p.add_argument("--bonds", type=Path, default=_default_bonds_path())
    price_p.add_argument("--curve", type=Path, default=_default_curve_path())
    price_p.add_argument("--out", type=Path, default=_default_out_path())
    price_p.add_argument("--strict-curve", action="store_true")

    demand_p = subparsers.add_parser("demand", help="Fit synthetic demand and elasticity")
    demand_p.add_argument("--bonds", type=Path, default=_default_bonds_path())
    demand_p.add_argument("--curve", type=Path, default=_default_curve_path())
    demand_p.add_argument("--out", type=Path, default=_default_out_path())
    demand_p.add_argument("--bond-id", type=str, default=None)
    demand_p.add_argument("--seed", type=int, default=42)
    demand_p.add_argument("--book", type=Path, default=None)

    bench_p = subparsers.add_parser("bench", help="Run synthetic portfolio benchmarks")
    bench_p.add_argument("--out", type=Path, default=None)
    bench_p.add_argument("--repeats", type=int, default=25)
    bench_p.add_argument("--subset", type=int, default=500)
    return parser


def _run_price(args: argparse.Namespace) -> int:
    bond_rows = read_csv_rows(args.bonds, REQUIRED_BOND_COLUMNS)
    curve_rows = read_csv_rows(args.curve, REQUIRED_CURVE_COLUMNS)
    curve = ZeroCurve.from_csv_rows(curve_rows)

    results, timings = price_batch_rows(bond_rows, curve, strict_curve=bool(args.strict_curve))
    formatted = [output_row_to_dict(r) for r in results]
    summary = build_pricing_summary(results, strict_curve=bool(args.strict_curve))
    csv_path, _ = write_pricing_outputs(args.out, formatted, summary)
    print(
        f"Priced {summary['total']} bonds ({summary['ok']} OK, {summary['error']} ERROR) "
        f"in {timings.total_s:.4f}s -> {csv_path}",
        file=sys.stderr,
    )
    return 0


def _run_demand_stub(args: argparse.Namespace) -> int:
    bond_rows = read_csv_rows(args.bonds, REQUIRED_BOND_COLUMNS)
    _curve_rows = read_csv_rows(args.curve, REQUIRED_CURVE_COLUMNS)
    if not bond_rows:
        raise FatalInputError("Bonds CSV contains no rows")
    target_id = args.bond_id or bond_rows[0]["bond_id"]
    payload = {
        "bond_id": target_id,
        "seed": args.seed,
        "status": "PHASE0_STUB",
    }
    write_json_output(args.out / "demand.json", payload)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "price":
            return _run_price(args)
        if args.command == "demand":
            return _run_demand_stub(args)
        if args.command == "bench":
            report = run_benchmarks(
                latency_repeats=args.repeats,
                subset_size=args.subset,
            )
            print(format_benchmark_report(report))
            if args.out is not None:
                write_json_output(args.out / "bench.json", report)
            return 0
    except FatalInputError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 2
    return 1
