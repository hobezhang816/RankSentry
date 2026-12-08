"""Synthetic semi-simulation for statistical-validity evaluation.

Generative model (per model m, instance i):

    leak_i           = 1 if instance i is static-source and pre-cutoff (leakable)
    p_correct_{m,i}  = theta_clean_m + c_true_m * leak_i          (semantic correctness prob)
    Z_{m,i}          ~ Bernoulli(p_correct_{m,i})                 (true semantic correctness)
    Y_{m,i}          = Bernoulli(1 - fn_true)        if Z = 1     (correct usually passes)
                     = Bernoulli(fp_true_{stratum})  if Z = 0     (weak oracle: wrong sometimes passes)

The estimand is the *uncontaminated* semantic rate theta_clean_m. RankSentry sees
only Y (inflated by contamination on leaked cells and by weak-oracle false
positives), audits a stratified sample of passing patches (revealing Z), and must
return intervals [L_m, U_m] that cover theta_clean_m simultaneously, plus a
certified partial order with few false dominances.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ranksentry.audit.bounds import compute_weak_oracle_bounds
from ranksentry.certify.intervals import compute_clean_intervals
from ranksentry.certify.partial_order import certify_partial_order
from ranksentry.contamination.bounds import compute_contamination_bounds
from ranksentry.data.schema import LeaderboardData
from ranksentry.data.strata import assign_strata
from ranksentry.sim.metrics import evaluate_trial

__all__ = ["SemiSimConfig", "run_trial", "run_semisim", "summarize"]

_REPOS = ["django/django", "sympy/sympy", "scikit-learn/scikit-learn", "sphinx-doc/sphinx"]


@dataclass
class SemiSimConfig:
    M: int = 12
    n: int = 500
    theta_lo: float = 0.30
    theta_hi: float = 0.78
    theta_clean: Optional[np.ndarray] = None
    c_true: float = 0.08            # contamination inflation on leaked cells
    c_hetero: bool = False          # heterogeneous (per-agent) contamination
    fp_true: float = 0.20           # Pr(Y=1 | Z=0): weak-oracle false-positive rate
    fp_hetero: bool = False         # per-agent FP rate, anti-correlated with skill
    fp_slope: float = 0.6           # how much weaker agents inflate FP (if fp_hetero)
    fp_skill_corr: str = "neg"      # FP-vs-skill structure when fp_hetero:
                                    #   "neg"  weaker agents inflate FP more (default,
                                    #          the structure RankSentry is motivated by)
                                    #   "pos"  STRONGER agents inflate FP more (reverse)
                                    #   "none" FP heterogeneity independent of skill
                                    # "pos"/"none" are misspecification stress tests:
                                    # RankSentry must stay valid without assuming "neg".
    contaminate_fresh: float = 0.0  # extra inflation injected on FRESH cells too.
                                    # >0 VIOLATES A2 (fresh-only assumption); used to
                                    # show RankSentry under-covers when its bound fails.
    audit_miss: float = 0.0         # prob an incomplete audit misses a true FP
                                    # (reports z=1 for a Z=0 patch). >0 VIOLATES A1
                                    # (measured FP becomes a lower bound on true FP).
    fn_true: float = 0.0            # Pr(Y=0 | Z=1): false negatives (pass-is-necessary default)
    leak_frac: float = 0.5          # fraction of instances that are leakable (static, pre-cutoff)
    alpha: float = 0.05
    audit_budget: int = 150
    audit_method: str = "stratum"   # "stratum" | "global" | "none"
    audit_bound: str = "clopper_pearson"
    # FP-rate-among-passes varies sharply by model, so u_{m,s} must be indexed by
    # model; pooling across models under-corrects low-accuracy models and breaks
    # coverage. (benchmark distinguishes static vs live within a model.)
    audit_by: tuple = ("model", "benchmark")
    min_audit: int = 3
    contam_method: str = "fresh_only"   # "fresh_only" | "fresh_vs_stale" | "fixed" | "none"
    fixed_c: float = 0.10
    contam_conservative: bool = True    # used by "fresh_vs_stale" (subtract mode)
    concentration: str = "eb"
    simultaneity: str = "bonferroni"
    topk: int = 3
    v_true: float = 0.0             # false-negative correction used by RankSentry (ablation)
    agent_dependence: float = 0.0   # rho: fraction of instances drawn against a SHARED
                                    # uniform across agents -> strong positive cross-agent
                                    # dependence that PRESERVES each marginal Pr(Z=1).
                                    # 0 = conditionally independent (default, no-op).
    extra: dict = field(default_factory=dict)

    def theta(self) -> np.ndarray:
        if self.theta_clean is not None:
            return np.asarray(self.theta_clean, dtype=float)
        return np.linspace(self.theta_lo, self.theta_hi, self.M)


def _generate(cfg: SemiSimConfig, rng):
    M, n = cfg.M, cfg.n
    theta = cfg.theta()
    # contamination inflation per agent (heterogeneous -> reorders the leaderboard)
    if cfg.c_hetero:
        c_true = np.clip(cfg.c_true * rng.uniform(0.3, 1.7, size=M), 0.0, 1.0)
    else:
        c_true = np.full(M, cfg.c_true, dtype=float)
    # weak-oracle FP rate per agent. Default ("neg"): anti-correlated with skill, as
    # observed in real audits (weaker agents pass more via weak tests). The "pos" and
    # "none" variants are misspecification stress tests -- RankSentry's validity rests
    # on the audit bound covering whatever FP structure is present, NOT on this shape.
    if cfg.fp_hetero:
        if cfg.fp_skill_corr == "pos":
            spread = theta - theta.min()                # stronger agents inflate more
        elif cfg.fp_skill_corr == "none":
            spread = rng.uniform(0.0, max(theta.max() - theta.min(), 1e-9), size=M)
        else:                                           # "neg" (default, unchanged)
            spread = theta.max() - theta
        fp_m = np.clip(cfg.fp_true + cfg.fp_slope * spread, 0.0, 0.7)
    else:
        fp_m = np.full(M, cfg.fp_true, dtype=float)
    n_leak = int(round(cfg.leak_frac * n))
    is_static = np.zeros(n, dtype=bool)
    is_static[:n_leak] = True

    bench = np.where(is_static, "verified", "live")
    created = np.where(is_static, "2020-01-01", "2026-05-01")
    repos = rng.choice(_REPOS, size=n)
    gold_len = rng.integers(10, 600, size=n)

    inflation = c_true[:, None] * is_static[None, :]
    if cfg.contaminate_fresh > 0.0:
        # A2 violation: fresh cells are ALSO contaminated, so the fresh-only floor
        # over-credits and RankSentry's lower bound is no longer valid.
        inflation = inflation + cfg.contaminate_fresh * (~is_static)[None, :]
    p_correct = np.clip(theta[:, None] + inflation, 0.0, 1.0)
    if cfg.agent_dependence <= 0.0:
        Z = rng.binomial(1, p_correct).astype(int)        # conditionally independent (default)
    else:
        # Marginal-preserving shared-instance dependence: on a rho-fraction of instances
        # all agents are thresholded against the SAME uniform draw, inducing strong
        # positive cross-agent dependence while keeping Pr(Z_{m,i}=1)=p_correct_{m,i}
        # exactly (so the clean FDR labels are unchanged).
        rho = cfg.agent_dependence
        use_shared = rng.random(n) < rho
        u_shared = rng.random(n)
        u_ind = rng.random((M, n))
        U = np.where(use_shared[None, :], u_shared[None, :], u_ind)
        Z = (U < p_correct).astype(int)
    pass_if_correct = rng.binomial(1, 1.0 - cfg.fn_true, size=(M, n))
    pass_if_wrong = rng.binomial(1, np.broadcast_to(fp_m[:, None], (M, n)))
    Y = np.where(Z == 1, pass_if_correct, pass_if_wrong).astype(int)

    im = pd.DataFrame({
        "instance_id": [f"i{j}" for j in range(n)],
        "benchmark": bench, "created_at": created, "repo": repos, "gold_patch_len": gold_len,
    })
    mm = pd.DataFrame({"model": [f"m{a}" for a in range(M)],
                       "cutoff_date": ["2024-01-01"] * M})
    data = LeaderboardData([f"m{a}" for a in range(M)], [f"i{j}" for j in range(n)], Y,
                           instance_meta=im, model_meta=mm, name="semisim")
    return data, theta, Z


def _stratified_indices(codes: np.ndarray, b: int, rng) -> np.ndarray:
    n = len(codes)
    b = min(b, n)
    uniq, inv = np.unique(codes, return_inverse=True)
    counts = np.bincount(inv, minlength=len(uniq))
    alloc = np.floor(counts / n * b).astype(int)
    rem = b - int(alloc.sum())
    if rem > 0:
        frac = counts / n * b - alloc
        order = np.argsort(-frac)
        for kk in range(rem):
            alloc[order[kk % len(uniq)]] += 1
    alloc = np.minimum(alloc, counts)
    chosen = []
    for si in range(len(uniq)):
        idx_s = np.where(inv == si)[0]
        take = int(min(alloc[si], len(idx_s)))
        if take > 0:
            chosen.extend(rng.choice(idx_s, take, replace=False).tolist())
    chosen = np.array(chosen, dtype=int)
    if len(chosen) < b:
        remaining = np.setdiff1d(np.arange(n), chosen)
        if len(remaining):
            extra = rng.choice(remaining, min(b - len(chosen), len(remaining)), replace=False)
            chosen = np.concatenate([chosen, extra])
    return chosen


def _audit(data, Z, b, by, rng, miss: float = 0.0):
    """Stratified audit of passing patches revealing semantic labels Z.

    ``miss`` (default 0.0) is the probability that a true false positive (Z=0) is
    mislabeled as correct (z=1) by an INCOMPLETE audit -- i.e. the audit detects
    only a fraction of semantic errors, so its measured FP rate is a lower bound on
    the truth (the real SWE-ABS situation). ``miss>0`` violates assumption A1; at
    ``miss=0`` no extra randomness is drawn, so existing callers are unchanged.
    """
    audit_st = assign_strata(data, by=list(by))
    passing = np.argwhere(data.Y == 1)
    if len(passing) == 0:
        return pd.DataFrame(columns=["model", "instance_id", "z"]), audit_st
    codes = audit_st.codes[data.Y == 1]   # row-major, aligned with argwhere order
    sel = _stratified_indices(codes, b, rng)
    chosen = passing[sel]
    z_obs = np.array([int(Z[m, i]) for m, i in chosen], dtype=int)
    if miss > 0.0:
        # incomplete audit: with prob ``miss`` a detected error is reported correct
        flip = (z_obs == 0) & (rng.random(len(z_obs)) < miss)
        z_obs = np.where(flip, 1, z_obs)
    rows = [(data.models[m], data.instance_ids[i], int(z))
            for (m, i), z in zip(chosen, z_obs)]
    return pd.DataFrame(rows, columns=["model", "instance_id", "z"]), audit_st


def run_trial(cfg: SemiSimConfig, seed: int) -> dict:
    from ranksentry.contamination.strata_assign import assign_contamination_strata

    rng = np.random.default_rng(seed)
    data, theta, Z = _generate(cfg, rng)

    # Only the audit and the explicit-subtraction contamination paths consume a
    # separate confidence budget; fresh_only just restricts the cell set.
    contam_consumes = cfg.contam_method in ("fixed", "fresh_vs_stale", "subtract")
    n_active = int(cfg.audit_method != "none") + int(contam_consumes)
    delta_each = cfg.alpha / (1 + n_active)

    # weak-oracle bounds u (upper, deflates L) and u_lower (deflates U)
    if cfg.audit_method == "none":
        u = np.zeros_like(data.Y, dtype=float)
        u_lower = np.zeros_like(data.Y, dtype=float)
    else:
        audit_df, audit_st = _audit(data, Z, cfg.audit_budget, cfg.audit_by, rng,
                                    miss=cfg.audit_miss)
        wb = compute_weak_oracle_bounds(data, audit_df, audit_st, method=cfg.audit_method,
                                        bound=cfg.audit_bound, delta=delta_each,
                                        min_audit=cfg.min_audit)
        u = wb.u
        u_lower = wb.u_lower

    cstrata = assign_contamination_strata(data)
    v = np.full_like(data.Y, cfg.v_true, dtype=float) if cfg.v_true > 0 else None
    common = dict(u=u, u_lower=u_lower, v=v, alpha=delta_each,
                  concentration=cfg.concentration, simultaneity=cfg.simultaneity)

    if cfg.contam_method == "none":
        ci = compute_clean_intervals(data, contam_mode="none", **common)
    elif cfg.contam_method == "fresh_only":
        ci = compute_clean_intervals(data, contam_mode="fresh_only",
                                     fresh_mask=cstrata.fresh_mask, **common)
    elif cfg.contam_method == "fixed":
        c = compute_contamination_bounds(data, method="fixed", fixed_c=cfg.fixed_c,
                                         strata=cstrata).c
        ci = compute_clean_intervals(data, c=c, contam_mode="subtract", **common)
    else:  # fresh_vs_stale / subtract (spec formula)
        c = compute_contamination_bounds(data, method="fresh_vs_stale", delta=delta_each,
                                         conservative=cfg.contam_conservative, strata=cstrata).c
        ci = compute_clean_intervals(data, c=c, contam_mode="subtract", **common)

    cert = certify_partial_order(ci, reference=ci.table["a_minus"])
    return evaluate_trial(cert, theta, ci.L, ci.U, k=cfg.topk).as_dict()


def run_semisim(cfg: SemiSimConfig, n_trials: int = 200, n_jobs: int = 8,
                base_seed: int = 0) -> pd.DataFrame:
    """Run ``n_trials`` semi-simulation trials in parallel; return per-trial metrics."""
    if n_jobs == 1:
        res = [run_trial(cfg, base_seed + t) for t in range(n_trials)]
    else:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=n_jobs)(
            delayed(run_trial)(cfg, base_seed + t) for t in range(n_trials)
        )
    return pd.DataFrame(res)


def summarize(df: pd.DataFrame) -> pd.Series:
    """Aggregate per-trial metrics into summary numbers."""
    return pd.Series({
        "simultaneous_coverage": df["simultaneous_coverage"].mean(),
        "marginal_coverage": df["marginal_coverage"].mean(),
        "false_dominance": df["false_dominance"].mean(),
        "mean_n_certified_edges": df["n_certified_edges"].mean(),
        "edge_density": df["edge_density"].mean(),
        "mean_width": df["mean_width"].mean(),
        "power": df["power"].mean(),
        "kendall_tau": df["kendall_tau"].mean(),
        "rank_set_width": df["rank_set_width"].mean(),
        "topk_correct": df["topk_correct"].mean(),
        "n_trials": len(df),
    })
