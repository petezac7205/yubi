Submission Header: Problem 1 – High-Precision Bond Pricing Engine
Candidate Name: Peter Isaac
Institution & Roll Identifier: Vellore Institute of Technology, Vellore | 23BCE0925
GitHub Repository Link: https://github.com/petezac7205/yubi
Target Commit Hash: 0326e830c998e9fa4571c1f8ebdd4b8aa96e918b

## 1. Problem Definition
Construct a deterministic, high-throughput fixed-rate bullet bond pricing engine handling term-sheet day-count conventions, backward coupon schedules, street yield/price inversion, continuously-compounded zero-curve discounting, Z-spread solving, risk sensitivities, and price elasticity of demand under strict invariants.

## 2. Solution Approach with usecase
- Parse bond and curve CSVs via a single adapter (`io.py`) with fatal schema checks and per-row error isolation.
- Generate unadjusted accrual schedules backward from maturity and weekend-adjusted payment dates for curve discounting.
- Run a masked `float64` NumPy batch engine (`engine.py`) cross-verified against a 50-digit `Decimal` oracle (`reference.py`), outputting deterministic 10-decimal `results.csv` and `summary.json`.
- Fit a seeded log-linear demand model (`demand.py`) to compute price elasticity of demand.
- **Trade-off:** Separating the `Decimal(50)` oracle from the vectorized NumPy kernel preserves auditability without sacrificing batch throughput.

## 3. User Interface Design wherever applicable
CLI (`python -m bondpricer {price,demand,bench}`) accepting explicit path flags or `BONDPRICER_*` environment variables, plus single-command `make run` execution.

## 4. System Architecture & Technical Approach
- **Dates & Conventions (`daycount.py`, `schedule.py`):** Implements `30U/360` (US/NASD 4-rule sequence), `ACT/360`, `ACT/365F`, and `ACT/ACT ICMA`. Schedules compute `maturity - k*(12/f)` months directly from maturity (no chaining drift), supporting `eom` snapping, `NONE`/`FOLLOWING`/`MODIFIED_FOLLOWING` weekend adjustments, and short first stubs. Regular coupons stay fixed at `100*r/f`.
- **Pricing & Solvers (`reference.py`, `curve.py`, `solver.py`):** Street yield discounts `CF_i` at `(1 + y/f)^-(w + i - 1)` where `w = 1 - yf(ref_start, S)/yf(ref_start, T1)` (accrued still runs from `issue_date`). Zero-curve pricing discounts adjusted payment dates at `exp(-(z(tau_i) + s)*tau_i)` with `ACT/365F` tenors anchored at settlement. Plain bisection over `[-0.5, 10.0]` (`100` max iterations, `1e-12` width tolerance) guarantees convergence for strictly decreasing positive cash flows.
- **Batch & Demand (`engine.py`, `demand.py`):** Flattens cash flows into 1D `float64` arrays using `np.bincount`, `np.interp`, and vectorized bisection, matching `Decimal(50)` within `1.17e-12` across 600 seeded bonds (`219.24x` speedup on 500 bonds). `demand.py` fits `ln Q = ln A + beta*s` via OLS (`beta > 0`) and evaluates `eps = -beta / D_s` (`1.78e-10` vs. finite differences).

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants Verified:** Yield/price round-trip (`<= 1e-11`), strict yield/Z-spread monotonicity, coupon-date par identity (`<= 1e-44` across all day counts), risk bounds (`Mac <= t_n/f`), finite-difference duration/convexity parity, curve pillar reproduction, and deterministic order preservation.
- **Edge Cases:** Leap-year `30U/360` Feb rules, zero-coupon bonds, ultra-long 9999-year zero-coupon overflow guard, negative yields, zero-`tau` Z-spread guard, short-stub settlements, missing quotes, `--strict-curve` errors, and per-row masking.
- **Concurrency Position:** Execution is single-process, pure, and stateless with zero shared mutable state, making row-level parallelism safe without synchronization.

## 6. Empirical Benchmarks & Performance Metrics
- **Environment:** Native Windows 10 (`AMD Ryzen 5 5500U`, 12 logical cores, 5.85 GB RAM), Python 3.11.9, NumPy 2.4.6; 8-pillar curve (`0.25Y–10Y`), mixed conventions (`seed=100,101,202,303`, ~3.7% invalid rows).
- **10k Bonds (`9,603` OK, `397` ERROR):** `parse=0.066s`, `schedule=1.325s`, `solve=0.201s`, `write=0.117s`, `e2e=1.777s` (**`5,627` bonds/s**).
- **100k Bonds (`96,374` OK, `3,626` ERROR):** `parse=0.670s`, `schedule=13.308s`, `solve=2.987s`, `write=1.081s`, `e2e=19.000s` (**`5,263` bonds/s**).
- **1k-Bond Batch Latency (25 repeats post-warmup):** `p50=164.65 ms`, `p95=173.91 ms`, `p99=176.06 ms`.
- **Oracle Speedup (500 valid bonds):** `Decimal(50)` `17.1506s` vs. NumPy batch `0.0782s` (**`219.24x`**).

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Plain bisection trades Newton-Raphson's fewer iterations (~5–8 vs. ~44) for guaranteed convergence without derivative singularities on negative yields/long bonds; `np.bincount` over 1D flat arrays avoids `2D` padding memory waste (`O(total_cfs)` vs. `O(N * max_cfs)`).
- **10x Bottlenecks (1M bonds):** Measured 100k timings show Python schedule construction dominates (`70.0%`, `13.31s`), followed by bisection's ~44 vectorized passes (`15.7%`, `2.99s`), then CSV I/O and flat-array memory (`~9%`).
- **Remediation:** Stateless rows allow ordered chunked multiprocessing for deterministic linear scaling across cores, paired with vectorized/compiled schedule generation to eliminate Python date loops.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Claude, ChatGPT, and Gemini (via Antigravity IDE) for plan review, implementation, and verification.
- **Flawed Logic & Fixes:** (1) Initial plan and code measured the first-period discount exponent `w` from `issue_date` instead of notional `ref_start`, treating short first stubs as full periods (`w = 5/7` instead of `75/182`, mispricing ICMA stubs by up to ~6.66 per 100 vs. QuantLib); fixed `reference.py` and `engine.py` to compute `w` from `ref_start` while keeping accrued from `issue_date`. (2) Initial `year_fraction()` divided in Python's default 28-digit `Decimal` context, breaking `ACT/365F` additivity by 1 ULP; wrapped the entire reference pipeline in one `localcontext(prec=50)`.
