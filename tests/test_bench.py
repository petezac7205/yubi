"""Fast smoke tests for the benchmark runner."""

from bondpricer.bench import format_benchmark_report, run_benchmarks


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
