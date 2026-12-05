"""Fast smoke tests for the benchmark runner."""

import json
from pathlib import Path

from bondpricer.bench import format_benchmark_report, run_benchmarks
from bondpricer.cli import main


def test_run_benchmarks_structure_and_report() -> None:
    report = run_benchmarks(
        portfolio_sizes=(200,),
        latency_batch_size=100,
        latency_repeats=5,
        subset_size=50,
    )
    assert "environment" in report
    assert len(report["portfolios"]) == 1
    p = report["portfolios"][0]
    assert p["n_bonds"] == 200
    assert p["end_to_end_bonds_per_sec"] > 0

    lat = report["latency_1k"]
    assert lat["repeats"] == 5
    assert lat["p50_ms"] <= lat["p95_ms"] <= lat["p99_ms"]

    vr = report["reference_vs_batch"]
    assert vr["subset_size"] == 50
    assert vr["speedup_x"] > 1.0

    text = format_benchmark_report(report)
    assert "Portfolio Throughput" in text
    assert "Batch Latency" in text


def test_cli_bench_writes_json_output(tmp_path: Path, monkeypatch) -> None:
    # Keep test fast by running small sizes via bench helper, while exercising CLI --out path.
    out_dir = tmp_path / "bench_out"
    monkeypatch.setattr(
        "bondpricer.cli.run_benchmarks",
        lambda latency_repeats=25, subset_size=500: run_benchmarks(
            portfolio_sizes=(100,),
            latency_batch_size=50,
            latency_repeats=2,
            subset_size=20,
        ),
    )
    rc = main(["bench", "--out", str(out_dir)])
    assert rc == 0
    bench_json = out_dir / "bench.json"
    assert bench_json.is_file()
    data = json.loads(bench_json.read_text(encoding="utf-8"))
    assert data["portfolios"][0]["n_bonds"] == 100
