"""Vectorized float64 NumPy batch bond pricing, risk, and Z-spread engine."""

from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import Decimal
from typing import Callable, Sequence

import numpy as np

from bondpricer.bond import BondSpec, BondValidationError, parse_bond_row
from bondpricer.curve import ZeroCurve
from bondpricer.daycount import year_fraction
from bondpricer.errors import ErrorCode
from bondpricer.schedule import generate_schedule, period_coupon
from bondpricer.solver import SOLVER_HIGH, SOLVER_LOW, SOLVER_MAX_ITER, SOLVER_TOL


@dataclass(frozen=True)
class BondOutputRow:
    """All-or-nothing per-bond output row preserving input order."""

    bond_id: str
    status: str
    error_code: ErrorCode | None = None
    error_message: str = ""
    warnings: tuple[str, ...] = ()
    accrued: float | None = None
    clean_price: float | None = None
    dirty_price: float | None = None
    yield_rate: float | None = None
    macaulay_duration: float | None = None
    modified_duration: float | None = None
    convexity: float | None = None
    dv01: float | None = None
    curve_clean_price: float | None = None
    curve_dirty_price: float | None = None
    z_spread: float | None = None
    z_spread_status: str = ""


@dataclass(frozen=True)
class BatchTimings:
    """Per-stage wall-clock durations (seconds) for benchmarking."""

    parse_validate_s: float
    schedule_s: float
    price_solve_s: float
    total_s: float


def _error_row(bond_id: str, code: ErrorCode, message: str) -> BondOutputRow:
    return BondOutputRow(
        bond_id=bond_id,
        status="ERROR",
        error_code=code,
        error_message=message,
    )


def _bisect_vectorized(
    eval_fn: Callable[[np.ndarray], np.ndarray],
    targets: np.ndarray,
    *,
    low: float = SOLVER_LOW,
    high: float = SOLVER_HIGH,
    max_iter: int = SOLVER_MAX_ITER,
    tol: float = SOLVER_TOL,
) -> tuple[np.ndarray, np.ndarray, list[ErrorCode | None], list[str]]:
    """Vectorized bisection over strictly decreasing curves on [low, high]."""
    n = targets.shape[0]
    roots = np.full(n, np.nan, dtype=np.float64)
    ok = np.zeros(n, dtype=bool)
    err_codes: list[ErrorCode | None] = [None] * n
    err_msgs: list[str] = [""] * n

    if n == 0:
        return roots, ok, err_codes, err_msgs

    lo = np.full(n, low, dtype=np.float64)
    hi = np.full(n, high, dtype=np.float64)
    f_lo = eval_fn(lo)
    f_hi = eval_fn(hi)

    decreasing = f_lo > f_hi
    exact_lo = decreasing & (f_lo == targets)
    exact_hi = decreasing & (f_hi == targets)
    bracketed = decreasing & (targets <= f_lo) & (targets >= f_hi)

    for i in range(n):
        if not decreasing[i]:
            err_codes[i] = ErrorCode.INVALID_FIELD
            err_msgs[i] = "Function is not strictly decreasing on solver bracket"
        elif not bracketed[i]:
            err_codes[i] = ErrorCode.SOLVER_NOT_BRACKETED
            err_msgs[i] = (
                f"Target {targets[i]:.10g} is outside supported solver range "
                f"[{low}, {high}] (function range [{f_hi[i]:.10g}, {f_lo[i]:.10g}]); "
                f"a valid solution may exist beyond it"
            )

    active = bracketed & (~exact_lo) & (~exact_hi)
    done = exact_lo | exact_hi

    for _ in range(max_iter):
        unfinished = active & (~done) & ((hi - lo) > tol)
        if not np.any(unfinished):
            break
        mid = 0.5 * (lo + hi)
        f_mid = eval_fn(mid)
        hit = active & (~done) & (f_mid == targets)
        go_right = active & (~done) & (~hit) & (f_mid > targets)
        go_left = active & (~done) & (~hit) & (~go_right)

        lo = np.where(go_right, mid, np.where(hit, mid, lo))
        hi = np.where(go_left, mid, np.where(hit, mid, hi))
        done = done | hit

    converged = bracketed & (done | ((hi - lo) <= tol))
    for i in range(n):
        if bracketed[i] and not converged[i]:
            err_codes[i] = ErrorCode.SOLVER_NOT_CONVERGED
            err_msgs[i] = f"Bisection did not reach width <= {tol} within {max_iter} iterations"

    mid_final = 0.5 * (lo + hi)
    roots = np.where(
        exact_lo,
        low,
        np.where(exact_hi, high, np.where(converged, mid_final, np.nan)),
    )
    ok = converged
    return roots, ok, err_codes, err_msgs


def _run_specs_kernel(
    valid_specs: Sequence[BondSpec],
    curve: ZeroCurve,
    *,
    strict_curve: bool = False,
) -> tuple[list[BondOutputRow], float, float]:
    """Build flat cash-flow arrays and price valid BondSpecs in NumPy float64."""
    t_sched_start = time.perf_counter()
    m = len(valid_specs)
    if m == 0:
        t_now = time.perf_counter()
        return [], t_now - t_sched_start, 0.0

    # Pre-filter any BondSpec preconditions if caller passed BondSpecs directly.
    pre_ok_indices: list[int] = []
    pre_errors: dict[int, BondOutputRow] = {}
    for idx, spec in enumerate(valid_specs):
        if spec.coupon_rate < Decimal(0) or spec.coupon_rate > Decimal(1):
            pre_errors[idx] = _error_row(
                spec.bond_id, ErrorCode.INVALID_FIELD, f"coupon_rate must be in [0, 1], got {spec.coupon_rate}"
            )
        elif spec.settlement_date < spec.issue_date:
            pre_errors[idx] = _error_row(
                spec.bond_id,
                ErrorCode.SETTLE_BEFORE_ISSUE,
                f"settlement_date {spec.settlement_date} < issue_date {spec.issue_date}",
            )
        elif spec.settlement_date >= spec.maturity_date:
            pre_errors[idx] = _error_row(
                spec.bond_id,
                ErrorCode.MATURED,
                f"settlement_date {spec.settlement_date} >= maturity_date {spec.maturity_date}",
            )
        elif spec.quote_yield is not None and spec.quote_clean_price is not None:
            pre_errors[idx] = _error_row(
                spec.bond_id,
                ErrorCode.AMBIGUOUS_QUOTE,
                "At most one of quote_yield and quote_clean_price may be provided",
            )
        elif spec.quote_clean_price is not None and spec.quote_clean_price <= Decimal(0):
            pre_errors[idx] = _error_row(
                spec.bond_id,
                ErrorCode.NONPOSITIVE_PRICE,
                f"quote_clean_price must be > 0, got {spec.quote_clean_price}",
            )
        elif spec.quote_yield is not None and spec.quote_yield <= Decimal(-spec.frequency):
            pre_errors[idx] = _error_row(
                spec.bond_id,
                ErrorCode.INVALID_FIELD,
                f"quote_yield {spec.quote_yield} must be > -frequency ({-spec.frequency})",
            )
        else:
            pre_ok_indices.append(idx)

    k_bonds = len(pre_ok_indices)
    if k_bonds == 0:
        t_now = time.perf_counter()
        return [pre_errors[i] for i in range(m)], t_now - t_sched_start, 0.0

    freqs = np.empty(k_bonds, dtype=np.float64)
    accrued = np.empty(k_bonds, dtype=np.float64)
    quote_kind = np.zeros(k_bonds, dtype=np.int8)  # 0=none, 1=yield, 2=clean_price
    quote_val = np.zeros(k_bonds, dtype=np.float64)
    extrapolated = np.zeros(k_bonds, dtype=bool)
    max_tau_days = np.zeros(k_bonds, dtype=np.int64)

    cf_bond_idx_list: list[int] = []
    cf_amount_list: list[float] = []
    cf_exp_list: list[float] = []
    cf_tau_list: list[float] = []

    max_tenor_days_dec = curve.max_tenor * Decimal(365)

    for b_idx, orig_idx in enumerate(pre_ok_indices):
        spec = valid_specs[orig_idx]
        sched = generate_schedule(
            spec.issue_date,
            spec.maturity_date,
            spec.frequency,
            eom=spec.eom,
            adjustment=spec.adjustment,
        )
        remaining = [p for p in sched.periods if p.accrual_end > spec.settlement_date]
        first_rem = remaining[0]
        p0 = first_rem.accrual_start
        q0 = first_rem.ref_start
        t1 = first_rem.accrual_end

        yf_p0_s = year_fraction(
            p0,
            spec.settlement_date,
            spec.day_count,
            frequency=spec.frequency,
            ref_start=first_rem.ref_start,
            ref_end=first_rem.ref_end,
        )
        yf_q0_s = year_fraction(
            q0,
            spec.settlement_date,
            spec.day_count,
            frequency=spec.frequency,
            ref_start=first_rem.ref_start,
            ref_end=first_rem.ref_end,
        )
        yf_q0_t1 = year_fraction(
            q0,
            t1,
            spec.day_count,
            frequency=spec.frequency,
            ref_start=first_rem.ref_start,
            ref_end=first_rem.ref_end,
        )
        if yf_q0_t1 == Decimal(0):
            a_frac = (spec.settlement_date - q0).days / float((t1 - q0).days)
        else:
            a_frac = float(yf_q0_s) / float(yf_q0_t1)
        w_frac = 1.0 - a_frac

        freqs[b_idx] = float(spec.frequency)
        accrued[b_idx] = 100.0 * float(spec.coupon_rate) * float(yf_p0_s)
        if spec.quote_yield is not None:
            quote_kind[b_idx] = 1
            quote_val[b_idx] = float(spec.quote_yield)
        elif spec.quote_clean_price is not None:
            quote_kind[b_idx] = 2
            quote_val[b_idx] = float(spec.quote_clean_price)

        n_rem = len(remaining)
        bond_max_days = 0
        bond_extrap = False
        for i_cf, period in enumerate(remaining):
            cf = float(period_coupon(period, spec.coupon_rate, spec.frequency, spec.day_count))
            if i_cf == n_rem - 1:
                cf += 100.0
            pay_days = max(0, (period.payment_date - spec.settlement_date).days)
            if pay_days > max_tenor_days_dec:
                bond_extrap = True
            if pay_days > bond_max_days:
                bond_max_days = pay_days

            # Skip zero-amount intermediate coupons to avoid 0.0 * inf = NaN on ultra-long bonds.
            if cf > 0.0 or i_cf == n_rem - 1:
                cf_bond_idx_list.append(b_idx)
                cf_amount_list.append(cf)
                cf_exp_list.append(w_frac + float(i_cf))
                cf_tau_list.append(pay_days / 365.0)

        extrapolated[b_idx] = bond_extrap
        max_tau_days[b_idx] = bond_max_days

    cf_bond_idx = np.array(cf_bond_idx_list, dtype=np.int64)
    cf_amount = np.array(cf_amount_list, dtype=np.float64)
    cf_exp = np.array(cf_exp_list, dtype=np.float64)
    cf_tau = np.array(cf_tau_list, dtype=np.float64)

    t_sched_end = time.perf_counter()
    t_solve_start = t_sched_end

    # Mask out strict-curve violations before pricing/solving.
    active_bond = np.ones(k_bonds, dtype=bool)
    row_err_code: list[ErrorCode | None] = [None] * k_bonds
    row_err_msg: list[str] = [""] * k_bonds

    if strict_curve:
        exceeded = extrapolated
        if np.any(exceeded):
            active_bond &= ~exceeded
            for i in np.flatnonzero(exceeded):
                row_err_code[i] = ErrorCode.CURVE_RANGE_EXCEEDED
                row_err_msg[i] = (
                    f"Payment tenor {max_tau_days[i] / 365.0:.6f} exceeds max curve pillar {curve.max_tenor}"
                )

    curve_tenors = np.array(curve.tenors_float, dtype=np.float64)
    curve_rates = np.array(curve.rates_float, dtype=np.float64)
    cf_zrate = np.interp(cf_tau, curve_tenors, curve_rates, left=curve_rates[0], right=curve_rates[-1])

    with np.errstate(over="ignore", under="ignore"):
        # Curve prices at s = 0 for all active bonds.
        cf_df0 = np.where(cf_tau <= 0.0, 1.0, np.exp(-cf_zrate * cf_tau))
        curve_dirty = np.bincount(cf_bond_idx, weights=cf_amount * cf_df0, minlength=k_bonds)
        curve_clean = curve_dirty - accrued

        # Solve yield for price-quoted active bonds via vectorized bisection.
        yields = np.full(k_bonds, np.nan, dtype=np.float64)
        has_yield_quote = active_bond & (quote_kind == 1)
        yields[has_yield_quote] = quote_val[has_yield_quote]

        pq_indices = np.flatnonzero(active_bond & (quote_kind == 2))
        if pq_indices.size > 0:
            pq_targets = quote_val[pq_indices] + accrued[pq_indices]
            nonpos = pq_targets <= 0.0
            if np.any(nonpos):
                for local_i in np.flatnonzero(nonpos):
                    b_i = int(pq_indices[local_i])
                    active_bond[b_i] = False
                    row_err_code[b_i] = ErrorCode.NONPOSITIVE_PRICE
                    row_err_msg[b_i] = f"Implied dirty price must be > 0, got {pq_targets[local_i]}"
                pq_indices = pq_indices[~nonpos]
                pq_targets = pq_targets[~nonpos]

        if pq_indices.size > 0:
            pq_remap = np.full(k_bonds, -1, dtype=np.int64)
            pq_remap[pq_indices] = np.arange(pq_indices.size, dtype=np.int64)
            pq_cf_mask = pq_remap[cf_bond_idx] >= 0
            pq_cf_bidx = pq_remap[cf_bond_idx[pq_cf_mask]]
            pq_cf_amt = cf_amount[pq_cf_mask]
            pq_cf_exp = cf_exp[pq_cf_mask]
            pq_freqs = freqs[pq_indices]
            n_pq = pq_indices.size

            def eval_pq_dirty(y_vec: np.ndarray) -> np.ndarray:
                bases = 1.0 + y_vec[pq_cf_bidx] / pq_freqs[pq_cf_bidx]
                pvs = pq_cf_amt * np.power(bases, -pq_cf_exp)
                return np.bincount(pq_cf_bidx, weights=pvs, minlength=n_pq)

            pq_roots, pq_ok, pq_codes, pq_msgs = _bisect_vectorized(eval_pq_dirty, pq_targets)
            for local_i, b_i in enumerate(pq_indices):
                if pq_ok[local_i]:
                    yields[b_i] = pq_roots[local_i]
                else:
                    active_bond[b_i] = False
                    row_err_code[b_i] = pq_codes[local_i]
                    row_err_msg[b_i] = pq_msgs[local_i]

        # Compute yield-based prices and risk measures for all active quoted bonds.
        quoted_active = active_bond & (quote_kind > 0)
        dirty = np.full(k_bonds, np.nan, dtype=np.float64)
        clean = np.full(k_bonds, np.nan, dtype=np.float64)
        mac_dur = np.full(k_bonds, np.nan, dtype=np.float64)
        mod_dur = np.full(k_bonds, np.nan, dtype=np.float64)
        convexity = np.full(k_bonds, np.nan, dtype=np.float64)
        dv01 = np.full(k_bonds, np.nan, dtype=np.float64)

        q_indices = np.flatnonzero(quoted_active)
        if q_indices.size > 0:
            q_remap = np.full(k_bonds, -1, dtype=np.int64)
            q_remap[q_indices] = np.arange(q_indices.size, dtype=np.int64)
            q_cf_mask = q_remap[cf_bond_idx] >= 0
            q_cf_bidx = q_remap[cf_bond_idx[q_cf_mask]]
            q_cf_amt = cf_amount[q_cf_mask]
            q_cf_exp = cf_exp[q_cf_mask]
            q_freqs = freqs[q_indices]
            q_y = yields[q_indices]
            n_q = q_indices.size

            q_base = 1.0 + q_y / q_freqs
            cf_base = q_base[q_cf_bidx]
            cf_pv = q_cf_amt * np.power(cf_base, -q_cf_exp)
            q_dirty = np.bincount(q_cf_bidx, weights=cf_pv, minlength=n_q)
            q_weighted = np.bincount(
                q_cf_bidx,
                weights=(q_cf_exp / q_freqs[q_cf_bidx]) * cf_pv,
                minlength=n_q,
            )
            q_conv_num = np.bincount(
                q_cf_bidx,
                weights=(q_cf_exp * (q_cf_exp + 1.0) / (q_freqs[q_cf_bidx] ** 2))
                * q_cf_amt
                * np.power(cf_base, -(q_cf_exp + 2.0)),
                minlength=n_q,
            )
            q_mac = q_weighted / q_dirty
            q_mod = q_mac / q_base
            q_conv = q_conv_num / q_dirty
            q_dv01 = q_mod * q_dirty * 1e-4

            dirty[q_indices] = q_dirty
            clean[q_indices] = q_dirty - accrued[q_indices]
            mac_dur[q_indices] = q_mac
            mod_dur[q_indices] = q_mod
            convexity[q_indices] = q_conv
            dv01[q_indices] = q_dv01

        # Z-spread for active quoted bonds.
        z_spread = np.full(k_bonds, np.nan, dtype=np.float64)
        has_pos_tau = (
            np.bincount(cf_bond_idx, weights=(cf_tau > 0.0).astype(np.float64), minlength=k_bonds) > 0.0
        )
        if q_indices.size > 0:
            no_pos_tau = ~has_pos_tau[q_indices]
            if np.any(no_pos_tau):
                for local_i in np.flatnonzero(no_pos_tau):
                    b_i = int(q_indices[local_i])
                    active_bond[b_i] = False
                    row_err_code[b_i] = ErrorCode.SOLVER_NOT_BRACKETED
                    row_err_msg[b_i] = "Cannot solve Z-spread: all adjusted payment dates have tau_i <= 0"
                q_indices = q_indices[~no_pos_tau]

        if q_indices.size > 0:
            z_remap = np.full(k_bonds, -1, dtype=np.int64)
            z_remap[q_indices] = np.arange(q_indices.size, dtype=np.int64)
            z_cf_mask = z_remap[cf_bond_idx] >= 0
            z_cf_bidx = z_remap[cf_bond_idx[z_cf_mask]]
            z_cf_amt = cf_amount[z_cf_mask]
            z_cf_tau = cf_tau[z_cf_mask]
            z_cf_rate = cf_zrate[z_cf_mask]
            z_pos_tau = z_cf_tau > 0.0
            n_z = q_indices.size

            def eval_z_dirty(s_vec: np.ndarray) -> np.ndarray:
                dfs = np.where(z_pos_tau, np.exp(-(z_cf_rate + s_vec[z_cf_bidx]) * z_cf_tau), 1.0)
                return np.bincount(z_cf_bidx, weights=z_cf_amt * dfs, minlength=n_z)

            z_roots, z_ok, z_codes, z_msgs = _bisect_vectorized(eval_z_dirty, dirty[q_indices])
            for local_i, b_i in enumerate(q_indices):
                if z_ok[local_i]:
                    z_spread[b_i] = z_roots[local_i]
                else:
                    active_bond[b_i] = False
                    row_err_code[b_i] = z_codes[local_i]
                    row_err_msg[b_i] = z_msgs[local_i]

    t_solve_end = time.perf_counter()

    # Re-assemble all M results in original input order (all-or-nothing per row).
    kernel_rows: dict[int, BondOutputRow] = {}
    for b_i, orig_idx in enumerate(pre_ok_indices):
        spec = valid_specs[orig_idx]
        if not active_bond[b_i]:
            code = row_err_code[b_i] or ErrorCode.INVALID_FIELD
            kernel_rows[orig_idx] = _error_row(spec.bond_id, code, row_err_msg[b_i])
            continue

        warnings = ("CURVE_EXTRAPOLATED",) if extrapolated[b_i] else ()
        if quote_kind[b_i] == 0:
            kernel_rows[orig_idx] = BondOutputRow(
                bond_id=spec.bond_id,
                status="OK",
                warnings=warnings,
                accrued=float(accrued[b_i]),
                curve_clean_price=float(curve_clean[b_i]),
                curve_dirty_price=float(curve_dirty[b_i]),
                z_spread_status="UNAVAILABLE_NO_QUOTE",
            )
        else:
            kernel_rows[orig_idx] = BondOutputRow(
                bond_id=spec.bond_id,
                status="OK",
                warnings=warnings,
                accrued=float(accrued[b_i]),
                clean_price=float(clean[b_i]),
                dirty_price=float(dirty[b_i]),
                yield_rate=float(yields[b_i]),
                macaulay_duration=float(mac_dur[b_i]),
                modified_duration=float(mod_dur[b_i]),
                convexity=float(convexity[b_i]),
                dv01=float(dv01[b_i]),
                curve_clean_price=float(curve_clean[b_i]),
                curve_dirty_price=float(curve_dirty[b_i]),
                z_spread=float(z_spread[b_i]),
                z_spread_status="OK",
            )

    ordered: list[BondOutputRow] = []
    for idx in range(m):
        ordered.append(pre_errors[idx] if idx in pre_errors else kernel_rows[idx])

    return ordered, t_sched_end - t_sched_start, t_solve_end - t_solve_start


def price_batch_specs(
    specs: Sequence[BondSpec],
    curve: ZeroCurve,
    *,
    strict_curve: bool = False,
) -> list[BondOutputRow]:
    """Price a sequence of BondSpec objects in input order."""
    rows, _, _ = _run_specs_kernel(specs, curve, strict_curve=strict_curve)
    return rows


def price_batch_rows(
    raw_rows: Sequence[dict[str, str]],
    curve: ZeroCurve,
    *,
    strict_curve: bool = False,
) -> tuple[list[BondOutputRow], BatchTimings]:
    """Parse raw CSV bond rows, isolate invalid rows, and price valid rows in batch."""
    t_start = time.perf_counter()
    n = len(raw_rows)
    valid_specs: list[BondSpec] = []
    valid_positions: list[int] = []
    out: list[BondOutputRow | None] = [None] * n

    for idx, row in enumerate(raw_rows):
        bond_id = (row.get("bond_id") or "").strip()
        try:
            spec = parse_bond_row(row)
        except BondValidationError as exc:
            out[idx] = _error_row(bond_id, exc.code, exc.message)
        else:
            valid_specs.append(spec)
            valid_positions.append(idx)

    t_parse_end = time.perf_counter()
    valid_results, sched_s, solve_s = _run_specs_kernel(
        valid_specs, curve, strict_curve=strict_curve
    )
    for pos, res in zip(valid_positions, valid_results):
        out[pos] = res

    t_end = time.perf_counter()
    timings = BatchTimings(
        parse_validate_s=t_parse_end - t_start,
        schedule_s=sched_s,
        price_solve_s=solve_s,
        total_s=t_end - t_start,
    )
    return [r for r in out if r is not None], timings
