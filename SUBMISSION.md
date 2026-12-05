Submission Header: Problem 1 – High-Precision Bond Pricing Engine
Candidate Name: Peter Isaac
Institution & Roll Identifier: [College Name | Roll Number]
GitHub Repository Link: https://github.com/petezac7205/yubi
Target Commit Hash: [Exact 7-to-40 character SHA]

## 1. Problem Definition
Construct a deterministic, high-throughput fixed-rate bullet bond pricing engine handling term-sheet day-count conventions, backward coupon schedules, street yield/price inversion, continuously-compounded zero-curve discounting, Z-spread solving, risk sensitivities, and price elasticity of demand under strict invariants.

## 2. Solution Approach with usecase
- Parse bond and curve CSVs via a single adapter (`io.py`) with fatal schema checks and per-row error isolation.
- Generate unadjusted accrual schedules backward from maturity and weekend-adjusted payment dates for curve discounting.
- Run a masked `float64` NumPy batch engine (`engine.py`) cross-verified against a 50-digit `Decimal` oracle (`reference.py`), outputting deterministic 10-decimal `results.csv` and `summary.json`.
- Fit a seeded log-linear demand model (`demand.py`) to compute price elasticity of demand.
- **Trade-off:** Separating the `Decimal(50)` oracle from the vectorized NumPy kernel preserves exact auditability without sacrificing batch throughput.

## 3. User Interface Design wherever applicable
CLI (`python -m bondpricer {price,demand,bench}`) accepting explicit path flags or `BONDPRICER_*` environment variables, plus single-command `make run` execution.

## 4. System Architecture & Technical Approach
- **Dates & Conventions (`daycount.py`, `schedule.py`):** Implements `30U/360` (US/NASD 4-rule sequence), `ACT/360`, `ACT/365F`, and `ACT/ACT ICMA`. Schedules compute `maturity - k*(12/f)` months directly from maturity (no chaining drift), supporting `eom` snapping, `NONE`/`FOLLOWING`/`MODIFIED_FOLLOWING` weekend adjustments, and short first stubs. Regular coupons stay fixed at `100*r/f`.
- **Pricing & Solvers (`reference.py`, `curve.py`, `solver.py`):** Street yield discounts `CF_i` at `(1 + y/f)^-(w + i - 1)`; zero-curve pricing discounts adjusted payment dates at `exp(-(z(tau_i) + s)*tau_i)` with `ACT/365F` tenors anchored at settlement. Plain bisection over `[-0.5, 10.0]` (`100` max iterations, `1e-12` width tolerance) guarantees root convergence for positive strictly decreasing cash flows.
- **Batch Kernel (`engine.py`):** Flattens remaining cash flows into 1D `float64` arrays and aggregates via `np.bincount` grouped sums, `np.interp` curve lookup, and vectorized bisection, matching `Decimal(50)` within `1.17e-12` on 600 seeded bonds and achieving `212.0x` speedup on the 500-bond benchmark subset.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants Verified:** Yield/price round-trip (`<= 1e-11`), strict yield/Z-spread monotonicity, coupon-date par identity (`<= 1e-44` across all day counts), risk bounds (`Mac <= t_n/f`), finite-difference duration/convexity parity, curve pillar reproduction, and deterministic order preservation.
- **Edge Cases:** Leap-year `30U/360` Feb rules, 1-day `30U/360` 30th-to-31st stub (`yf=0` ratio guard), zero-coupon bonds, negative yields, zero-`tau` Z-spread guard, missing quotes, `--strict-curve` range errors, and per-row masking so malformed rows never affect valid neighbors.
- **Concurrency Position:** Execution is single-process, pure, and stateless with zero shared mutable state, making row-level parallelism safe without synchronization.

## 6. Empirical Benchmarks & Performance Metrics
- **Environment:** Native Windows 10 (`AMD Ryzen 5 5500U`, 12 logical cores, 5.85 GB RAM), Python 3.11.9, NumPy 2.4.6; 8-pillar curve (`0.25Y–10Y`), mixed conventions (`seed=100,101,202,303`, ~3.7% invalid rows).
- **10k Bonds (`9,603` OK, `397` ERROR):** `parse=0.068s`, `schedule=1.320s`, `solve=0.217s`, `write=0.124s`, `e2e=1.799s` (**`5,560` bonds/s**).
- **100k Bonds (`96,374` OK, `3,626` ERROR):** `parse=0.705s`, `schedule=14.319s`, `solve=3.656s`, `write=1.293s`, `e2e=22.208s` (**`4,503` bonds/s**).
- **1k-Bond Batch Latency (25 repeats post-warmup):** `p50=191.47 ms`, `p95=219.78 ms`, `p99=254.95 ms`.
- **Oracle Speedup (500 valid bonds):** `Decimal(50)` `18.0639s` vs. NumPy batch `0.0852s` (**`212.0x`**).

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Plain bisection trades Newton-Raphson's fewer iterations (~5–8 vs. ~44) for guaranteed convergence without derivative singularities or divergence on negative yields/long bonds; `np.bincount` over 1D flat arrays avoids `2D` padding memory waste (`O(total_cfs)` vs. `O(N * max_cfs)`).
- **10x Bottlenecks (1M bonds):** Measured 100k timings show Python-level schedule construction dominates (`64.5%`, `14.32s`), followed by bisection's fixed ~44 vectorized passes (`16.5%`, `3.66s`), then CSV I/O and flat-array memory (`~9%`).
- **Remediation:** Because rows are independent and stateless, chunking inputs across ordered multiprocessing workers yields deterministic bit-identical outputs regardless of worker count; vectorizing regular schedule math (or Cython/Rust date kernels) removes the Python loop bottleneck.

## 8. AI Assistance Audit Log (Mandatory)
To be completed from `.ai_log.md` in Phase 7.
