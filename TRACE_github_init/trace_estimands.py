#!/usr/bin/env python3
"""Core paired estimands, composition-shift decomposition, and exact tests for TRACE.

Reference implementation of the protocol quantities defined in:
  "TRACE: A Paired Estimand for Static-to-Loop Context Effects in Tool-Using Code Agents"
  Songlin Du (AAAI 2027)

Uses only the Python 3.9+ standard library. Run ``python3 trace_estimands.py`` to execute
built-in algebraic and statistical self-checks.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import itertools
import math
import random
from typing import Iterable, Mapping, Optional, Sequence


PRIMARY_SELECTION_SALT = "trace-balanced-primary-v1"


@dataclass(frozen=True)
class PairedTransferSummary:
    """Paired TRACE contrast summary on a fixed question population P."""

    n: int
    tau_static: Optional[float]
    tau_loop: float
    transfer_gap_g: Optional[float]


@dataclass(frozen=True)
class CompositionShiftResult:
    """Exact decomposition of marginal vs. fixed-composition transfer gap."""

    g_fixed: float
    g_marginal: float
    d_loop_treatment: float
    d_loop_comparator: float
    d_static_treatment: float
    d_static_comparator: float
    sigma_d: float
    residual: float


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("Cannot compute mean of an empty sequence.")
    return math.fsum(values) / len(values)


def paired_transfer_summary(
    loop_treatment: Mapping[str, float],
    loop_comparator: Mapping[str, float],
    questions: Sequence[str],
    static_treatment: Optional[Mapping[str, float]] = None,
    static_comparator: Optional[Mapping[str, float]] = None,
    has_static_counterpart: bool = True,
) -> PairedTransferSummary:
    """Compute paired stage contrasts and G = tau_loop - tau_static on fixed items.

    For runtime-only operators without a static counterpart, set
    ``has_static_counterpart=False``; ``tau_static`` and ``transfer_gap_g`` are
    returned as ``None`` (representing N/A, never 0).
    """
    if not questions:
        raise ValueError("Question population must be nonempty.")

    loop_diffs = [float(loop_treatment[q]) - float(loop_comparator[q]) for q in questions]
    tau_loop = _mean(loop_diffs)

    if not has_static_counterpart:
        return PairedTransferSummary(
            n=len(questions),
            tau_static=None,
            tau_loop=tau_loop,
            transfer_gap_g=None,
        )

    if static_treatment is None or static_comparator is None:
        raise ValueError("Static scores are required when has_static_counterpart=True.")

    static_diffs = [float(static_treatment[q]) - float(static_comparator[q]) for q in questions]
    tau_static = _mean(static_diffs)
    item_gaps = [dl - ds for dl, ds in zip(loop_diffs, static_diffs)]
    return PairedTransferSummary(
        n=len(questions),
        tau_static=tau_static,
        tau_loop=tau_loop,
        transfer_gap_g=_mean(item_gaps),
    )


def composition_shift_decomposition(
    target_set: Sequence[str],
    loop_treatment: Mapping[str, float],
    loop_comparator: Mapping[str, float],
    static_treatment: Mapping[str, float],
    static_comparator: Mapping[str, float],
    set_loop_treatment: Optional[Sequence[str]] = None,
    set_loop_comparator: Optional[Sequence[str]] = None,
    set_static_treatment: Optional[Sequence[str]] = None,
    set_static_comparator: Optional[Sequence[str]] = None,
) -> CompositionShiftResult:
    """Evaluate G_tilde - G_P = (D_loop,c - D_loop,b) - (D_ss,c - D_ss,b)."""
    plc = list(set_loop_treatment if set_loop_treatment is not None else loop_treatment.keys())
    plb = list(set_loop_comparator if set_loop_comparator is not None else loop_comparator.keys())
    psc = list(set_static_treatment if set_static_treatment is not None else static_treatment.keys())
    psb = list(set_static_comparator if set_static_comparator is not None else static_comparator.keys())
    p_target = list(target_set)

    yl_c_p = _mean([float(loop_treatment[q]) for q in p_target])
    yl_b_p = _mean([float(loop_comparator[q]) for q in p_target])
    ys_c_p = _mean([float(static_treatment[q]) for q in p_target])
    ys_b_p = _mean([float(static_comparator[q]) for q in p_target])

    yl_c_m = _mean([float(loop_treatment[q]) for q in plc])
    yl_b_m = _mean([float(loop_comparator[q]) for q in plb])
    ys_c_m = _mean([float(static_treatment[q]) for q in psc])
    ys_b_m = _mean([float(static_comparator[q]) for q in psb])

    g_fixed = (yl_c_p - yl_b_p) - (ys_c_p - ys_b_p)
    g_marginal = (yl_c_m - yl_b_m) - (ys_c_m - ys_b_m)

    d_lc = yl_c_m - yl_c_p
    d_lb = yl_b_m - yl_b_p
    d_sc = ys_c_m - ys_c_p
    d_sb = ys_b_m - ys_b_p

    sigma_d = (d_lc - d_lb) - (d_sc - d_sb)
    residual = abs((g_marginal - g_fixed) - sigma_d)
    return CompositionShiftResult(
        g_fixed=g_fixed,
        g_marginal=g_marginal,
        d_loop_treatment=d_lc,
        d_loop_comparator=d_lb,
        d_static_treatment=d_sc,
        d_static_comparator=d_sb,
        sigma_d=sigma_d,
        residual=residual,
    )


def select_balanced_primary_ids(
    eligible_question_ids: Iterable[str],
    repo: str,
    target_n: int = 34,
    salt: str = PRIMARY_SELECTION_SALT,
) -> list[str]:
    """Deterministically select target_n IDs via value-blind SHA-256 priority."""
    unique_ids = sorted(set(eligible_question_ids))
    if len(unique_ids) < target_n:
        raise ValueError(f"Eligible set size {len(unique_ids)} is smaller than target_n={target_n}.")

    def digest_key(qid: str) -> tuple[str, str]:
        payload = f"{salt}:{repo}:{qid}".encode("utf-8")
        return (hashlib.sha256(payload).hexdigest(), qid)

    return sorted(unique_ids, key=digest_key)[:target_n]


def balanced_subset_bounds(values: Sequence[float], subset_size: int) -> tuple[float, float]:
    """Exact minimum and maximum mean across all C(N, subset_size) subsets."""
    n = len(values)
    if not (0 < subset_size <= n):
        raise ValueError(f"Invalid subset_size={subset_size} for N={n}.")
    ordered = sorted(float(v) for v in values)
    return (_mean(ordered[:subset_size]), _mean(ordered[n - subset_size :]))


def leave_one_out_bounds(values: Sequence[float]) -> tuple[float, float]:
    """Exact minimum and maximum mean under single-question deletion."""
    n = len(values)
    if n < 2:
        raise ValueError("Leave-one-out requires at least 2 observations.")
    total = math.fsum(values)
    means = [(total - float(v)) / (n - 1) for v in values]
    return (min(means), max(means))


def exact_sign_flip_pvalue(item_differences: Sequence[int | float], scale: int = 1) -> float:
    """Exact two-sided paired sign-flip p-value via dynamic programming."""
    if not item_differences:
        raise ValueError("item_differences must be nonempty.")
    scaled = [int(round(float(x) * scale)) for x in item_differences]
    obs_abs = abs(sum(scaled))

    dist: dict[int, int] = {0: 1}
    for d in scaled:
        nxt: dict[int, int] = defaultdict(int)
        for s_val, cnt in dist.items():
            nxt[s_val + d] += cnt
            nxt[s_val - d] += cnt
        dist = nxt

    total = 1 << len(scaled)
    extreme = sum(cnt for s_val, cnt in dist.items() if abs(s_val) >= obs_abs)
    return extreme / total


def holm_step_down(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down multiplicity-adjusted p-values."""
    m = len(pvalues)
    indexed = sorted(enumerate(pvalues), key=lambda t: t[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_raw) in enumerate(indexed):
        cand = min(1.0, (m - rank) * float(p_raw))
        running_max = max(running_max, cand)
        adjusted[orig_idx] = running_max
    return adjusted


def paired_bootstrap_ci(
    item_differences: Sequence[float],
    n_resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile paired question-bootstrap confidence interval."""
    vals = [float(x) for x in item_differences]
    n = len(vals)
    if n == 0:
        raise ValueError("item_differences must be nonempty.")
    rng = random.Random(seed)
    means = sorted(
        math.fsum(vals[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_resamples)
    )
    lo_idx = max(0, min(n_resamples - 1, int(round((alpha / 2.0) * (n_resamples - 1)))))
    hi_idx = max(0, min(n_resamples - 1, int(round((1.0 - alpha / 2.0) * (n_resamples - 1)))))
    return (means[lo_idx], means[hi_idx])


def jaccard_overlap(static_files: Iterable[str], loop_files: Iterable[str]) -> float:
    """File-level Jaccard overlap J(C_qc, T_qc) with J(empty, empty) = 1.0."""
    s_set, l_set = set(static_files), set(loop_files)
    if not s_set and not l_set:
        return 1.0
    if not s_set or not l_set:
        return 0.0
    return len(s_set & l_set) / len(s_set | l_set)


def file_recall(treatment_files: Iterable[str], comparator_files: Iterable[str]) -> Optional[float]:
    """Comparator-referenced file recall |T_qc cap T_qb| / |T_qb| when T_qb != empty."""
    b_set = set(comparator_files)
    if not b_set:
        return None
    c_set = set(treatment_files)
    return len(c_set & b_set) / len(b_set)


def _self_check() -> None:
    qs = ["q1", "q2", "q3", "q4"]
    ss_c = {"q1": 20.0, "q2": 24.0, "q3": 30.0, "q4": 26.0}
    ss_b = {"q1": 30.0, "q2": 32.0, "q3": 34.0, "q4": 34.0}
    lp_c = {"q1": 44.0, "q2": 46.0, "q3": 45.0, "q4": 45.0}
    lp_b = {"q1": 43.0, "q2": 45.0, "q3": 46.0, "q4": 44.0}

    summary = paired_transfer_summary(lp_c, lp_b, qs, ss_c, ss_b)
    assert math.isclose(summary.tau_static or 0.0, -7.5)
    assert math.isclose(summary.tau_loop, 0.5)
    assert math.isclose(summary.transfer_gap_g or 0.0, 8.0)

    rt_only = paired_transfer_summary(lp_c, lp_b, qs, has_static_counterpart=False)
    assert rt_only.transfer_gap_g is None

    dec = composition_shift_decomposition(
        target_set=["q1", "q2", "q3"],
        loop_treatment=lp_c,
        loop_comparator=lp_b,
        static_treatment=ss_c,
        static_comparator=ss_b,
        set_loop_treatment=["q1", "q2", "q3"],
        set_loop_comparator=qs,
        set_static_treatment=qs,
        set_static_comparator=qs,
    )
    assert dec.residual < 1e-12

    diffs = [12, -3, 8, 0, 15, -2, 9]
    p_dp = exact_sign_flip_pvalue(diffs)
    obs = abs(sum(diffs))
    p_exact = sum(
        1
        for signs in itertools.product((-1, 1), repeat=len(diffs))
        if abs(sum(s * d for s, d in zip(signs, diffs))) >= obs
    ) / (2 ** len(diffs))
    assert math.isclose(p_dp, p_exact, rel_tol=0.0, abs_tol=1e-15)
    print("TRACE core estimand self-check passed.")


if __name__ == "__main__":
    _self_check()
