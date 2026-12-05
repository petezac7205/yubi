"""Benchmark suite for throughput, per-stage timing, tail latency, and oracle speedup."""

from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from bondpricer.bond import parse_bond_row
from bondpricer.curve import ZeroCurve
from bondpricer.engine import price_batch_rows, price_batch_specs
from bondpricer.io import build_pricing_summary, output_row_to_dict, write_pricing_outputs
from bondpricer.reference import price_bond_reference
from bondpricer.sample_data.generator import default_curve_rows, generate_sample_bonds


def _cpu_model() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val:
                    return str(val).strip()
        except OSError:
            pass
    elif sys.platform.startswith("linux"):
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _ram_gb() -> float | None:
    if sys.platform == "win32":
        try:
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
        except Exception:
            return None
    elif sys.platform.startswith("linux"):
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 2)
    return None


def _in_docker() -> bool:
    return Path("/.dockerenv").exists()


def collect_environment_info() -> dict[str, Any]:
    """Capture runtime hardware and software versions."""
    return {
        "execution": "docker" if _in_docker() else "native",
        "os": platform.platform(),
        "cpu_model": _cpu_model(),
        "logical_cores": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
    }


def benchmark_portfolio(
    n_bonds: int,
    curve: ZeroCurve,
    *,
    seed: int,
) -> dict[str, Any]:
    """Benchmark parse/validate, schedule, price/solve, and write stages for `n_bonds`."""
    raw_rows = generate_sample_bonds(n=n_bonds, seed=seed, include_bad_rows=True)
    results, timings = price_batch_rows(raw_rows, curve, strict_curve=False)

    t_write0 = time.perf_counter()
    formatted = [output_row_to_dict(r) for r in results]
    summary = build_pricing_summary(results, strict_curve=False)
    with tempfile.TemporaryDirectory() as tmpdir:
        write_pricing_outputs(Path(tmpdir), formatted, summary)
    write_s = time.perf_counter() - t_write0

    e2e_s = timings.total_s + write_s
    return {
        "n_bonds": n_bonds,
        "ok": summary["ok"],
        "error": summary["error"],
        "parse_validate_s": round(timings.parse_validate_s, 6),
        "schedule_s": round(timings.schedule_s, 6),
        "price_solve_s": round(timings.price_solve_s, 6),
        "write_s": round(write_s, 6),
        "engine_total_s": round(timings.total_s, 6),
        "end_to_end_s": round(e2e_s, 6),
        "end_to_end_bonds_per_sec": round(n_bonds / e2e_s, 2),
        "compute_bonds_per_sec": round(n_bonds / timings.total_s, 2),
    }


def benchmark_batch_latency(
    curve: ZeroCurve,
    *,
    batch_size: int = 1000,
    repeats: int = 25,
    seed: int = 202,
) -> dict[str, Any]:
    """Measure p50/p95/p99 batch latency in ms after warm-up over `repeats` runs."""
    raw_rows = generate_sample_bonds(n=batch_size, seed=seed, include_bad_rows=True)
    # Warm-up run
    price_batch_rows(raw_rows, curve, strict_curve=False)

    latencies_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        price_batch_rows(raw_rows, curve, strict_curve=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    p50, p95, p99 = np.percentile(arr, [50.0, 95.0, 99.0])
    return {
        "batch_size": batch_size,
        "repeats": repeats,
        "p50_ms": round(float(p50), 3),
        "p95_ms": round(float(p95), 3),
        "p99_ms": round(float(p99), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def benchmark_reference_vs_batch(
    curve: ZeroCurve,
    *,
    subset_size: int = 500,
    seed: int = 303,
) -> dict[str, Any]:
    """Compare Decimal(50) reference pricer vs. NumPy batch kernel on valid specs."""
    raw_rows = generate_sample_bonds(n=subset_size, seed=seed, include_bad_rows=False)
    specs = [parse_bond_row(r) for r in raw_rows]

    t_ref0 = time.perf_counter()
    _ = [price_bond_reference(s, curve, strict_curve=False) for s in specs]
    ref_s = time.perf_counter() - t_ref0

    t_batch0 = time.perf_counter()
    _ = price_batch_specs(specs, curve, strict_curve=False)
    batch_s = time.perf_counter() - t_batch0

    return {
        "subset_size": len(specs),
        "reference_s": round(ref_s, 6),
        "batch_s": round(batch_s, 6),
        "speedup_x": round(ref_s / batch_s, 2) if batch_s > 0 else None,
    }


def run_benchmarks(
    *,
    portfolio_sizes: tuple[int, ...] = (10_000, 100_000),
    latency_batch_size: int = 1000,
    latency_repeats: int = 25,
    subset_size: int = 500,
) -> dict[str, Any]:
    """Execute the full benchmark suite and return structured results."""
    curve = ZeroCurve.from_csv_rows(default_curve_rows())
    env = collect_environment_info()
    portfolios = [
        benchmark_portfolio(size, curve, seed=100 + idx)
        for idx, size in enumerate(portfolio_sizes)
    ]
    latency = benchmark_batch_latency(
        curve,
        batch_size=latency_batch_size,
        repeats=latency_repeats,
    )
    vs_ref = benchmark_reference_vs_batch(curve, subset_size=subset_size)
    return {
        "environment": env,
        "portfolios": portfolios,
        "latency_1k": latency,
        "reference_vs_batch": vs_ref,
    }


def format_benchmark_report(report: dict[str, Any]) -> str:
    """Format benchmark results into a readable text report."""
    env = report["environment"]
    lines = [
        "=== Yubi Bond Pricing Engine Benchmarks ===",
        f"Environment : {env['execution']} | {env['os']}",
        f"CPU / RAM   : {env['cpu_model']} ({env['logical_cores']} cores, {env['ram_gb']} GB RAM)",
        f"Runtime     : Python {env['python_version']} | NumPy {env['numpy_version']}",
        "",
        "--- Portfolio Throughput ---",
    ]
    for p in report["portfolios"]:
        lines.append(
            f"n={p['n_bonds']:>6} | ok={p['ok']} err={p['error']} | "
            f"parse={p['parse_validate_s']:.3f}s sched={p['schedule_s']:.3f}s "
            f"solve={p['price_solve_s']:.3f}s write={p['write_s']:.3f}s | "
            f"e2e={p['end_to_end_s']:.3f}s ({p['end_to_end_bonds_per_sec']:.0f} bonds/s)"
        )
    lat = report["latency_1k"]
    lines.extend([
        "",
        f"--- Batch Latency ({lat['batch_size']} bonds, {lat['repeats']} repeats after warm-up) ---",
        f"p50={lat['p50_ms']:.2f} ms | p95={lat['p95_ms']:.2f} ms | p99={lat['p99_ms']:.2f} ms "
        f"(min={lat['min_ms']:.2f} ms, max={lat['max_ms']:.2f} ms)",
    ])
    vr = report["reference_vs_batch"]
    lines.extend([
        "",
        f"--- Reference Decimal(50) vs. NumPy Batch ({vr['subset_size']} bonds) ---",
        f"reference={vr['reference_s']:.4f}s | batch={vr['batch_s']:.4f}s | speedup={vr['speedup_x']}x",
        "",
        json.dumps(report, indent=2),
    ])
    return "\n".join(lines)
