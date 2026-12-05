"""CLI entry points for `bondpricer`."""

import argparse
import os
import sys
from pathlib import Path

from bondpricer.bench import format_benchmark_report, run_benchmarks
from bondpricer.bond import BondValidationError, parse_bond_row
from bondpricer.curve import ZeroCurve
from bondpricer.demand import (
    DEMAND_LIMITATIONS,
    OrderBookPoint,
    analyze_bond_demand,
    generate_synthetic_order_book,
)
from bondpricer.engine import price_batch_rows
from bondpricer.errors import FatalInputError
from bondpricer.io import (
    REQUIRED_BOND_COLUMNS,
    REQUIRED_BOOK_COLUMNS,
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
    bench_p.add_argument("--out", type=Path, default=_default_out_path())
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


def _load_order_book_csv(path: Path) -> list[OrderBookPoint]:
    raw_rows = read_csv_rows(path, REQUIRED_BOOK_COLUMNS)
    points: list[OrderBookPoint] = []
    for idx, row in enumerate(raw_rows):
        try:
            spread = float((row.get("spread") or "").strip())
            quantity = float((row.get("quantity") or "").strip())
        except ValueError as exc:
            raise FatalInputError(f"Invalid numeric value in order book row {idx}: {row!r}") from exc
        points.append(OrderBookPoint(spread=spread, quantity=quantity))
    return points


def _run_demand(args: argparse.Namespace) -> int:
    bond_rows = read_csv_rows(args.bonds, REQUIRED_BOND_COLUMNS)
    curve_rows = read_csv_rows(args.curve, REQUIRED_CURVE_COLUMNS)
    if not bond_rows:
        raise FatalInputError("Bonds CSV contains no rows")
    curve = ZeroCurve.from_csv_rows(curve_rows)

    if args.bond_id is not None:
        matched = [r for r in bond_rows if (r.get("bond_id") or "").strip() == args.bond_id]
        if not matched:
            raise FatalInputError(f"Reference bond_id not found in {args.bonds}: {args.bond_id!r}")
        target_row = matched[0]
    else:
        target_row = bond_rows[0]

    try:
        spec = parse_bond_row(target_row)
    except BondValidationError as exc:
        raise FatalInputError(
            f"Reference bond {target_row.get('bond_id', '')!r} is invalid: {exc.code.value}: {exc.message}"
        ) from exc

    if args.book is not None:
        book = _load_order_book_csv(args.book)
        book_source = str(args.book)
    else:
        book = generate_synthetic_order_book(seed=args.seed)
        book_source = "synthetic"

    fit, analysis = analyze_bond_demand(spec, curve, book)
    payload = {
        "bond_id": analysis.bond_id,
        "book_source": book_source,
        "seed": None if args.book is not None else args.seed,
        "fit": {
            "A": round(fit.amplitude_a, 10),
            "beta": round(fit.beta, 10),
            "r_squared": round(fit.r_squared, 10),
            "n": fit.n,
        },
        "elasticity": {
            "eval_spread": round(analysis.eval_spread, 10),
            "dirty_price": round(analysis.dirty_price, 10),
            "spread_duration": round(analysis.spread_duration, 10),
            "price_elasticity": round(analysis.elasticity, 10),
            "finite_diff_elasticity": round(analysis.elasticity_fd, 10),
            "abs_fd_diff": float(abs(analysis.elasticity - analysis.elasticity_fd)),
            "classification": analysis.classification,
        },
        "limitations": list(DEMAND_LIMITATIONS),
    }
    out_path = write_json_output(args.out / "demand.json", payload)
    print(
        f"Demand fit for {analysis.bond_id}: beta={fit.beta:.4f}, R2={fit.r_squared:.4f}, "
        f"eps={analysis.elasticity:.4f} ({analysis.classification}) -> {out_path}",
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "price":
            return _run_price(args)
        if args.command == "demand":
            return _run_demand(args)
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
