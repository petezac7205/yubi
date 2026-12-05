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
```
On Windows PowerShell without `make`:
```powershell
$env:PYTHONPATH="src"
python -m bondpricer price --out out
python -m bondpricer demand --out out
python -m pytest -q
```

### CLI Reference
- `python -m bondpricer price --bonds PATH --curve PATH --out PATH [--strict-curve]`
  - Writes `results.csv` (10 decimal places, exact input order) and `summary.json` (`total`, `ok`, `error`, `error_histogram`, `warning_histogram`, `strict_curve`).
  - Prints timing diagnostics to `stderr` only (no timestamps or timings in output files).
- `python -m bondpricer demand --bonds PATH --curve PATH --out PATH [--bond-id ID] [--seed N] [--book PATH]`
- `python -m bondpricer bench`
- Environment variable equivalents: `BONDPRICER_BONDS`, `BONDPRICER_CURVE`, `BONDPRICER_OUT` (defaults point to `src/bondpricer/sample_data/`).

## Architecture Flow
1. **`io.py`**: Single CSV/JSON I/O adapter enforcing required columns (exit code `2` on fatal input/schema/curve errors) and formatting deterministic 10-decimal outputs.
2. **`daycount.py` & `schedule.py`**: Day-count conventions (`30U/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ICMA`), weekend-only business-day adjustments (`NONE`, `FOLLOWING`, `MODIFIED_FOLLOWING`), and direct backward coupon schedule generation (`maturity - k*(12/f)` months) with short first stubs.
3. **`bond.py`**: Immutable `BondSpec` parser isolating malformed rows into per-row `ErrorCode` records without halting the batch.
4. **`curve.py` & `solver.py`**: Continuously compounded zero-rate curve (`DF(t) = exp(-z(t)*t)`) and plain bisection root solver on `[-0.5, 10.0]` (`100` max iterations, `1e-12` bracket tolerance).
5. **`reference.py`**: Single-bond `Decimal(50)` oracle executing the entire pricing, curve, Z-spread, and risk pipeline inside one 50-digit `localcontext`.
6. **`engine.py`**: Stateless single-process `float64` NumPy batch engine flattening remaining cash flows with `np.bincount` grouped sums, `np.interp`, and vectorized bisection while masking out invalid rows and preserving exact input order.
7. **`sample_data/generator.py`**: Deterministic seeded generator producing the bundled 2,000-bond mixed portfolio (including deliberately invalid rows and missing quotes).

## Conventions & Pricing Rules
- **Face & Redemption:** Fixed at `100` per bond. Regular coupons equal `100 * coupon_rate / f` independent of day-count; short first stubs prorate via `100 * coupon_rate * yf(issue, first_coupon)`.
- **Street Yield vs. Curve Discounting:** Yield pricing uses unadjusted coupon dates and fractional remaining period `w = 1 - yf(P0, S)/yf(P0, T1)` (`t_i = w + (i - 1)`), with compound discounting even when one period remains. Zero-curve pricing discounts adjusted payment dates using `ACT/365F` tenors `tau_i` anchored at `settlement_date`.
- **Risk Measures:** Macaulay duration, Modified duration (`Mac / (1 + y/f)`), convexity, and DV01 (`Mod * Dirty * 1e-4`) are all computed relative to dirty price without intermediate rounding.

## Assumptions & Limitations
- Input format defaults to the CSV schema behind `src/bondpricer/io.py`.
- "Price elasticity of demand" uses the log-linear synthetic order-book model in `demand.py`.
- **Solver bracket limitation:** Both yield and Z-spread bisection search the supported range `[-0.5, 10.0]` (`-50%` to `1000%`); valid roots outside this range report `SOLVER_NOT_BRACKETED`.
- **`30U/360` vs. Excel `DAYS360`:** Implements the four sequential US/NASD rules (not ISDA Bond Basis). For non-Feb-to-Feb month-end spans such as `2022-08-31` to `2023-02-28`, those four rules yield `178` days, whereas spreadsheet `DAYS360(..., FALSE)` adjusts `2023-02-28` to `30` and returns `180`.
- **Zero-curve extrapolation:** Short-end (`t <= t_min`) is flat and silent; long-end (`t > t_max`) is flat with `CURVE_EXTRAPOLATED` warning normally, or `CURVE_RANGE_EXCEEDED` error under `--strict-curve`.
- **Missing quotes:** When neither `quote_yield` nor `quote_clean_price` is given, `accrued` and curve prices are populated, yield-based columns remain blank, and `z_spread_status` is `UNAVAILABLE_NO_QUOTE`.
- **Parity vs. `Decimal(50)`:** Measured on 600 seeded mixed bonds (`589` OK), batch `float64` matched `Decimal(50)` within `1.17e-12` on price and `0.0` on yield/Z-spread (well inside the `1e-9` price and `1e-10` yield/spread targets).
