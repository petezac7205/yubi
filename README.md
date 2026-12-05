# Yubi Bond Pricing Engine (Problem 1)

Deterministic, high-precision fixed-rate bullet bond pricing engine with a `Decimal` correctness oracle, vectorized NumPy batch execution, zero-curve Z-spread solver, and synthetic demand elasticity analysis.

## Quick Start

### Docker (Recommended)
```bash
make run
```
Builds the container and executes `price` and `demand` on bundled sample data, writing results to `./out/`.

Run tests and benchmarks in Docker:
```bash
make test
make bench
```

### Local Python Fallback
Requires Python 3.11 and pinned packages from `requirements-dev.txt`:
```bash
make run-local
make test-local
```
On Windows PowerShell without `make`:
```powershell
$env:PYTHONPATH="src"
python -m bondpricer price --out out
python -m bondpricer demand --out out
python -m pytest -q
```

## Architecture Flow
1. `io.py`: Reads bond and zero-curve CSVs via a single input adapter and writes deterministic outputs.
2. `daycount.py` & `schedule.py`: Day-count conventions (`30U/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ICMA`), weekend business-day adjustments, and backward coupon schedules.
3. `reference.py`: `Decimal(50)` single-bond oracle for accrued interest, price, yield, risk metrics, curve price, and Z-spread.
4. `engine.py`: Masked `float64` NumPy batch engine preserving input order and per-row error isolation.
5. `demand.py`: Seeded synthetic order-book OLS elasticity analysis.

## Assumptions
- Input format defaults to the CSV schema behind `src/bondpricer/io.py`.
- "Price elasticity of demand" uses the log-linear synthetic order-book model in `demand.py`.
- Solver yield/spread bracket is `[-0.5, 10.0]` (`-50%` to `1000%`); valid roots outside this range report `SOLVER_NOT_BRACKETED`.
- Zero curve is anchored at each bond's `settlement_date` with `ACT/365F` tenors to adjusted payment dates; short-end extrapolation is flat and silent, while long-end extrapolation is flat with `CURVE_EXTRAPOLATED` warning (or `CURVE_RANGE_EXCEEDED` error under `--strict-curve`).
- Single remaining period uses the same compound discounting formula `CF / (1 + y/f)^w` (no money-market simple-interest special case).
- When neither `quote_yield` nor `quote_clean_price` is supplied, `accrued` and curve-based prices (`curve_clean_price`, `curve_dirty_price`) are populated, yield-based columns remain blank, and `z_spread_status` is `UNAVAILABLE_NO_QUOTE`.
- `30U/360` implements the exact four sequential US/NASD rules (not ISDA Bond Basis); for non-Feb-to-Feb month-end spans such as `2022-08-31` to `2023-02-28`, those four rules give `178` days, whereas spreadsheet `DAYS360(..., FALSE)` adjusts `2023-02-28` to `30` and returns `180`.
