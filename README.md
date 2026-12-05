# Yubi Bond Pricing Engine (Problem 1)

Deterministic, high-precision fixed-rate bullet bond pricing engine with a 50-digit `Decimal` correctness oracle, vectorized `float64` NumPy batch engine, zero-curve Z-spread solver, and synthetic demand elasticity analysis.

## Quick Start

### Docker (Recommended)
```bash
make run
```
Builds the pinned `python:3.11.9-slim-bookworm` container and executes `price` and `demand` on the bundled 2,000-bond sample portfolio, writing outputs to `./out/`.

Run the test suite and benchmarks in Docker:
```bash
make test
make bench
```

### Local Python Fallback
Requires Python 3.11 and pinned packages from `requirements-dev.txt`:
```bash
make run-local
make test-local
make bench-local
```
On Windows PowerShell without `make`:
```powershell
$env:PYTHONPATH="src"
python -m bondpricer price --out out
python -m bondpricer demand --out out
python -m bondpricer bench --out out
python -m pytest -q
```

### CLI Reference
- `python -m bondpricer price --bonds PATH --curve PATH --out PATH [--strict-curve]`
  - Writes `results.csv` (10 decimal places, exact input order) and `summary.json` (`total`, `ok`, `error`, `error_histogram`, `warning_histogram`, `strict_curve`).
  - Prints timing diagnostics to `stderr` only (no timestamps or timings in output files).
- `python -m bondpricer demand --bonds PATH --curve PATH --out PATH [--bond-id ID] [--seed N] [--book PATH]`
- `python -m bondpricer bench [--out PATH] [--repeats N] [--subset N]`
  - Prints hardware/runtime info, `10k`/`100k` per-stage throughput, `p50`/`p95`/`p99` batch latency, and oracle speedup, and preserves JSON output at `<out>/bench.json` (default `out/bench.json`).
- Environment variable equivalents: `BONDPRICER_BONDS`, `BONDPRICER_CURVE`, `BONDPRICER_OUT` (defaults point to `src/bondpricer/sample_data/`).

## Architecture Flow
1. **`io.py`**: Single CSV/JSON I/O adapter enforcing required columns (exit code `2` on fatal input/schema/curve errors) and formatting deterministic 10-decimal outputs.
2. **`daycount.py` & `schedule.py`**: Day-count conventions (`30U/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ICMA`), weekend-only business-day adjustments (`NONE`, `FOLLOWING`, `MODIFIED_FOLLOWING`), and direct backward coupon schedule generation (`maturity - k*(12/f)` months) with short first stubs.
3. **`bond.py`**: Immutable `BondSpec` parser isolating malformed rows into per-row `ErrorCode` records without halting the batch.
4. **`curve.py` & `solver.py`**: Continuously compounded zero-rate curve (`DF(t) = exp(-z(t)*t)`) and plain bisection root solver on `[-0.5, 10.0]` (`100` max iterations, `1e-12` bracket tolerance).
5. **`reference.py`**: Single-bond `Decimal(50)` oracle executing the entire pricing, curve, Z-spread, and risk pipeline inside one 50-digit `localcontext`.
6. **`engine.py`**: Stateless single-process `float64` NumPy batch engine flattening remaining cash flows with `np.bincount` grouped sums, `np.interp`, and vectorized bisection while masking out invalid rows and preserving exact input order.
7. **`sample_data/generator.py`**: Deterministic seeded generator producing the bundled 2,000-bond mixed portfolio (including deliberately invalid rows and missing quotes).
8. **`bench.py`**: Reproducible benchmark harness recording hardware/runtime versions, per-stage throughput (`10k`/`100k`), `1k` batch tail latency, and `Decimal(50)` vs. NumPy speedup (`219.24x` on 500 valid bonds; `5,627` bonds/s on 10k and `5,263` bonds/s on 100k end-to-end).
9. **`demand.py`**: Seeded synthetic order-book generator (`Q = A * exp(beta * s) * lognormal_noise`), OLS log-linear fit (`beta > 0`), curve spread duration `D_s`, and analytic price elasticity `-beta / D_s` cross-checked against finite differences.

## Conventions & Pricing Rules
- **Face & Redemption:** Fixed at `100` per bond. Regular coupons follow the fixed street convention `100 * coupon_rate / f` independent of day-count (including `ACT/365F` and `ACT/360`); short first stubs prorate via `100 * coupon_rate * yf(issue, first_coupon)`.
- **Street Yield vs. Curve Discounting:** Yield pricing uses unadjusted coupon dates and fractional remaining period `w = 1 - yf(ref_start, S)/yf(ref_start, T1)` (`t_i = w + (i - 1)` integer period steps, including on `30U/360` and short first stubs where `ref_start` is the notional full-period start while accrued interest still runs from `issue_date`), with compound discounting even when one period remains. Zero-curve pricing discounts adjusted payment dates using `ACT/365F` tenors `tau_i` anchored at `settlement_date`.
- **QuantLib Comparison Notes:** Because regular `ACT/365F`/`ACT/360` coupons are fixed at `100 * r / f` (rather than day-count-prorated) and discounting uses `w + (i - 1)` integer periods (rather than per-period day-count fractions), prices differ slightly from QuantLib's `FixedRateBond` defaults on non-ICMA conventions while matching QuantLib `ACT/ACT ICMA` (including short first stubs).
- **Risk Measures:** Macaulay duration, Modified duration (`Mac / (1 + y/f)`), convexity, and DV01 (`Mod * Dirty * 1e-4`) are all computed relative to dirty price without intermediate rounding.

## Development & Verification Methodology (TDD)
Built using **Test-Driven Development (TDD)** across gated phases (`tests/` = 62 automated tests):
- **Phase 0–1:** Hand-derived day counts (`test_daycount.py`), backward schedules & validation (`test_schedule.py`), submission compliance (`test_submission_md.py`).
- **Phase 2:** `Decimal(50)` hand-derived pricing, finite-difference risk checks, zero-curve & bisection solver tests (`test_reference.py`, `test_curve.py`, `test_solver.py`), plus Hypothesis property invariants (`test_invariants.py`).
- **Phase 3–4:** 600-bond `Decimal` vs. NumPy parity & error-isolation (`test_engine.py`), multi-seed CLI end-to-end verification (`test_cli_e2e.py`).
- **Phase 5–6:** Throughput/latency benchmarks (`test_bench.py`) and synthetic demand/elasticity finite-difference checks (`test_demand.py`).

## Assumptions & Limitations
- Input format defaults to the CSV schema behind `src/bondpricer/io.py`.
- **Demand & Elasticity Limitations (`demand.py`):** Order-book `(spread, quantity)` data is synthetic (`Q = A * exp(beta * s) * lognormal_noise`, unless supplied via `--book`) and not calibrated to real order books; credit spread is the sole demand driver; log-linear demand has no saturation cap, investor heterogeneity, or allocation rules; and reported elasticity `-beta / D_s` is local around the evaluation spread. No clearing-spread or proceeds optimization is performed.
- **Solver bracket limitation:** Both yield and Z-spread bisection search the supported range `[-0.5, 10.0]` (`-50%` to `1000%`); valid roots outside this range report `SOLVER_NOT_BRACKETED`.
- **`30U/360` vs. Spreadsheet `DAYS360`:** Implements the four sequential US/NASD rules (not ISDA Bond Basis). For non-Feb-to-Feb month-end spans such as `2022-08-31` to `2023-02-28`, those four sequential rules yield `178` days; spreadsheet `DAYS360(..., FALSE)` uses slightly different end-of-February handling, so hand-derived values from those four rules are authoritative.
- **Zero-curve extrapolation:** Short-end (`t <= t_min`) is flat and silent; long-end (`t > t_max`) is flat with `CURVE_EXTRAPOLATED` warning normally, or `CURVE_RANGE_EXCEEDED` error under `--strict-curve`.
- **Missing quotes:** When neither `quote_yield` nor `quote_clean_price` is given, `accrued` and curve prices are populated, yield-based columns remain blank, and `z_spread_status` is `UNAVAILABLE_NO_QUOTE`.
- **Parity vs. `Decimal(50)`:** Measured on 600 seeded mixed bonds (`589` OK), batch `float64` matched `Decimal(50)` within `1.17e-12` on price and `0.0` on yield/Z-spread (well inside the `1e-9` price and `1e-10` yield/spread targets).
