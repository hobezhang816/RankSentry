"""Baseline bake-off (semi-sim): does each method cover the TRUE CLEAN ranking?

For three bias regimes (clean / heterogeneous / adversarial) every method is run on
the same trials and measured against the known clean scores theta^clean:
  * clean_rank_cov  -- simultaneous coverage: all per-model rank sets [r_min,r_max]
                       contain the true clean rank;
  * false_dom       -- fraction of trials with >=1 certified dominance edge that is
                       wrong vs the clean order (family-wise false dominance);
  * mean_cert_edges -- average number of certified dominance edges (power proxy).

Methods: naive percentile-bootstrap rank CI, Mogstad simultaneous CI, Rank-Intervals
(FWER), PPI-Ranking (judge-debiased), and RankSentry (clean estimand, both biases).

Writes outputs/baseline_bakeoff.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.audit.bounds import compute_weak_oracle_bounds
from ranksentry.baselines import (mogstad_partial_order, ppi_ranking_partial_order,
                                rank_intervals_partial_order)
from ranksentry.certify.intervals import compute_clean_intervals
from ranksentry.certify.partial_order import PartialOrderCert, certify_partial_order
from ranksentry.contamination.strata_assign import assign_contamination_strata
from ranksentry.pipeline import naive_bootstrap_rank_ci
from ranksentry.sim.semisim import SemiSimConfig, _audit, _generate

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
N_TRIALS = int(os.environ.get("RC_TRIALS", "300"))
N_JOBS = int(os.environ.get("RC_JOBS", "16"))


def _clean_ranks(theta: np.ndarray) -> np.ndarray:
    return 1 + (theta[None, :] > theta[:, None]).sum(axis=1)


def _naive_cert(data, alpha: float) -> PartialOrderCert:
    """Build a dominance/rank cert from the naive percentile-bootstrap rank CI."""
    boot = naive_bootstrap_rank_ci(data, n_boot=1000, alpha=alpha)
    boot = boot.reindex(data.models)
    lo = boot["boot_rank_lo"].to_numpy()
    hi = boot["boot_rank_hi"].to_numpy()
    M = len(data.models)
    # m certified above j iff m's whole rank CI is strictly better (smaller) than j's
    dominance = hi[:, None] < lo[None, :]
    np.fill_diagonal(dominance, False)
    raw = data.raw_scores().to_numpy()
    rank_min = lo.astype(int)
    rank_max = hi.astype(int)
    order = np.argsort(-raw, kind="stable")
    pr = np.empty(M, dtype=int); pr[order] = np.arange(1, M + 1)
    return PartialOrderCert(models=list(data.models), L=raw, U=raw, dominance=dominance,
                            rank_min=rank_min, rank_max=rank_max, point_rank=pr,
                            reference=pd.Series(raw, index=data.models), table=pd.DataFrame())


def _ranksentry_cert(data, Z, cfg) -> PartialOrderCert:
    rng = np.random.default_rng(cfg.extra.get("seed", 0))
    audit_df, ast = _audit(data, Z, cfg.audit_budget, cfg.audit_by, rng,
                           miss=getattr(cfg, "audit_miss", 0.0))
    wb = compute_weak_oracle_bounds(data, audit_df, ast, method="stratum",
                                    bound="clopper_pearson", delta=cfg.alpha / 2,
                                    min_audit=cfg.min_audit)
    cst = assign_contamination_strata(data)
    ci = compute_clean_intervals(data, u=wb.u, u_lower=wb.u_lower, alpha=cfg.alpha / 2,
                                 concentration="eb", simultaneity="bonferroni",
                                 contam_mode="fresh_only", fresh_mask=cst.fresh_mask)
    return certify_partial_order(ci, reference=ci.table["a_minus"])


def _metrics(cert, theta, rc):
    M = len(theta)
    cov = float(((cert.rank_min <= rc) & (rc <= cert.rank_max)).all())
    edges = np.argwhere(cert.dominance)
    wrong = sum(1 for m, j in edges if theta[m] <= theta[j])
    has_false = float(wrong > 0)
    return cov, has_false, len(edges)


def trial(cfg, seed):
    rng = np.random.default_rng(seed)
    data, theta, Z = _generate(cfg, rng)
    rc = _clean_ranks(theta)
    audit_df, ast = _audit(data, Z, cfg.audit_budget, cfg.audit_by, rng)
    cfg2 = SemiSimConfig(**{**cfg.__dict__, "extra": {"seed": seed}})
    out = {}
    methods = {
        "naive_bootstrap": _naive_cert(data, cfg.alpha),
        "mogstad":         mogstad_partial_order(data, cfg.alpha, n_boot=500, seed=seed),
        "rank_intervals":  rank_intervals_partial_order(data, cfg.alpha),
        "ppi_ranking":     ppi_ranking_partial_order(data, audit_df, cfg.alpha),
        "ranksentry":        _ranksentry_cert(data, Z, cfg2),
    }
    for name, cert in methods.items():
        cov, fd, ne = _metrics(cert, theta, rc)
        out[name] = (cov, fd, ne)
    return out


def run_regime(cfg, n_trials, n_jobs, seed0):
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(trial)(cfg, seed0 + t) for t in range(n_trials))
    methods = res[0].keys()
    agg = {}
    for name in methods:
        cov = np.mean([r[name][0] for r in res])
        fd = np.mean([r[name][1] for r in res])
        ne = np.mean([r[name][2] for r in res])
        agg[name] = (cov, fd, ne)
    return agg


TARGETS = {"naive_bootstrap": "raw", "mogstad": "raw", "rank_intervals": "raw",
           "ppi_ranking": "judge-debiased", "ranksentry": "clean"}

def main():
    common = dict(M=12, n=1200, theta_lo=0.15, theta_hi=0.85, audit_budget=500,
                  audit_by=("model",), leak_frac=0.5, min_audit=10, alpha=0.05)
    regimes = {
        "clean":        SemiSimConfig(**common, c_true=0.0, fp_true=0.0),
        "hetero bias":  SemiSimConfig(**common, c_true=0.10, c_hetero=True,
                                      fp_true=0.10, fp_hetero=True, fp_slope=0.6),
        "adversarial":  SemiSimConfig(**common, c_true=0.20, c_hetero=True,
                                      fp_true=0.12, fp_hetero=True, fp_slope=0.9),
        "contamination":SemiSimConfig(**common, c_true=0.30, c_hetero=True,
                                      fp_true=0.0),
    }
    rows = []
    for rname, cfg in regimes.items():
        agg = run_regime(cfg, N_TRIALS, N_JOBS, seed0=5000)
        for mname, (cov, fd, ne) in agg.items():
            rows.append({"regime": rname, "method": mname,
                         "clean_rank_cov": round(float(cov), 3),
                         "false_dom_rate": round(float(fd), 3),
                         "mean_cert_edges": round(float(ne), 1),
                         "targets": TARGETS[mname]})
            print(f"  {rname:12s} {mname:16s} clean_cov={cov:.3f} false_dom={fd:.3f} edges={ne:.1f}")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/baseline_bakeoff.csv", index=False)
    print(f"\nsaved -> {OUTDIR}/baseline_bakeoff.csv")


if __name__ == "__main__":
    main()
