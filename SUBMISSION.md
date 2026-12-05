Submission Header: Problem 1 – High-Precision Bond Pricing Engine
Candidate Name: [Full Name]
Institution & Roll Identifier: [College Name | Roll Number]
GitHub Repository Link: [URL]
Target Commit Hash: [Exact 7-to-40 character SHA]

## 1. Problem Definition
Construct a deterministic, high-throughput bond pricing engine for fixed-rate bullet bonds handling term-sheet conventions, day-count fractions, backward cash-flow schedules, street yield/price inversion, zero-curve discounting, Z-spread, and price elasticity of demand under strict numerical invariants.

## 2. Solution Approach with usecase
- Step 1: Parse bond and zero-curve CSV inputs through a single adapter (`io.py`) with fatal schema checks and per-row validation.
- Step 2: Generate unadjusted accrual schedules backward from maturity and adjusted payment dates for curve discounting.
- Step 3: Compute clean/dirty prices, street yields, risk metrics, and Z-spreads on valid rows via the vectorized batch engine, returning deterministic per-row results and `summary.json`.
- Step 4: Fit a seeded synthetic log-linear demand curve and compute price elasticity of demand.
- Decision Trade-off: Separated a `Decimal(50)` single-bond oracle (`reference.py`) from a masked `float64` NumPy kernel (`engine.py`) so correctness is audited independently of throughput.

## 3. User Interface Design wherever applicable
Command-line interface (`python -m bondpricer {price,demand,bench}`) accepting explicit input/output paths or environment variables, plus single-command `make run` execution.

## 4. System Architecture & Technical Approach
To be completed across Phases 1–6.

## 5. Invariants, Concurrency & Edge Conditions
To be completed across Phases 1–6. The engine is stateless and pure per row/batch, avoiding shared mutable state.

## 6. Empirical Benchmarks & Performance Metrics
To be completed in Phase 5 (`make bench`).

## 7. Trade-Off Analysis & Scalability Limits
To be completed across Phases 3–7.

## 8. AI Assistance Audit Log (Mandatory)
To be recorded from `.ai_log.md` during implementation.
