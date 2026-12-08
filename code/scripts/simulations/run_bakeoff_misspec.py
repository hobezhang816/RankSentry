"""Misspecification stress test (semi-sim) of RankSentry's coverage guarantee.

The measured quantity is RankSentry's GUARANTEED object -- simultaneous interval coverage of the
clean estimand theta^clean (Theorem 1) -- and family-wise false-dominance, under
bias structures RankSentry does NOT assume, plus one regime that violates a RankSentry
assumption outright:

  * neg-skill FP (motivating)  -- weaker agents inflate FP more. Valid.
  * pos-skill FP (reversed)    -- STRONGER agents inflate FP more. RankSentry must stay
                                 valid: the audit bounds whatever FP is present,
                                 regardless of its correlation with skill.
  * skill-independent FP       -- FP heterogeneity uncorrelated with skill. Valid.
  * homogeneous contamination  -- equal inflation; fresh-only handles it. Valid.
  * incomplete audit (A1)      -- the audit detects only a fraction of true FPs
                                 (audit_miss>0), so its measured FP is a LOWER bound
                                 on the truth (the real SWE-ABS caveat). u^+ then
                                 UNDER-bounds the true FP, the debiased floor is
                                 over-credited, and simultaneous interval coverage
                                 must drop below 1-alpha. This is the negative control
                                 for rows 1-4.

Result: RankSentry's interval coverage stays >= 1-alpha across every
FP/contamination *shape* as long as A1-A3 hold (rows 1-4), and DROPS exactly when
A1 is knowingly broken (row 5). The naive bootstrap makes false clean-dominance
claims even in regimes where RankSentry is valid.

Writes outputs/bakeoff_misspec.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.audit.bounds import compute_weak_oracle_bounds
from ranksentry.certify.intervals import compute_clean_intervals
from ranksentry.certify.partial_order import certify_partial_order
from ranksentry.contamination.strata_assign import assign_contamination_strata
from ranksentry.sim.semisim import SemiSimConfig, _audit, _generate
from run_bakeoff import _clean_ranks, _metrics, _naive_cert

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
N_TRIALS = int(os.environ.get("RC_TRIALS", "300"))
N_JOBS = int(os.environ.get("RC_JOBS", "16"))


def _ranksentry_intervals_and_cert(data, Z, cfg):
    rng = np.random.default_rng(cfg.extra.get("seed", 0))
    audit_df, ast = _audit(data, Z, cfg.audit_budget, cfg.audit_by, rng,
                           miss=cfg.audit_miss)
    wb = compute_weak_oracle_bounds(data, audit_df, ast, method="stratum",
                                    bound="clopper_pearson", delta=cfg.alpha / 2,
                                    min_audit=cfg.min_audit)
    cst = assign_contamination_strata(data)
    # A3 (false-negative) handling: when v_true>0, RankSentry is given the matching
    # false-negative upper bound v; v=0 (default) disables the correction -- a no-op
    # for every regime that does not set v_true, so rows 1-5 are unchanged.
    v = np.full_like(data.Y, cfg.v_true, dtype=float) if cfg.v_true > 0 else None
    ci = compute_clean_intervals(data, u=wb.u, u_lower=wb.u_lower, v=v, alpha=cfg.alpha / 2,
                                 concentration="eb", simultaneity="bonferroni",
                                 contam_mode="fresh_only", fresh_mask=cst.fresh_mask)
    cert = certify_partial_order(ci, reference=ci.table["a_minus"])
    return ci, cert


def trial(cfg, seed):
    rng = np.random.default_rng(seed)
    data, theta, Z = _generate(cfg, rng)
    rc = _clean_ranks(theta)
    cfg2 = SemiSimConfig(**{**cfg.__dict__, "extra": {"seed": seed}})
    ci, cert = _ranksentry_intervals_and_cert(data, Z, cfg2)
    # Theorem-1 object: simultaneous interval coverage of theta^clean.
    rc_int_cov = float(((ci.L <= theta) & (theta <= ci.U)).all())
    _, rc_false_dom, rc_edges = _metrics(cert, theta, rc)
    # bias-blind reference
    _, nb_false_dom, _ = _metrics(_naive_cert(data, cfg.alpha), theta, rc)
    return rc_int_cov, rc_false_dom, rc_edges, nb_false_dom


def run_regime(cfg, n_trials, n_jobs, seed0):
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(trial)(cfg, seed0 + t) for t in range(n_trials))
    res = np.array(res, dtype=float)
    return res.mean(axis=0)  # (rc_int_cov, rc_false_dom, rc_edges, nb_false_dom)


def main():
    common = dict(M=12, n=2000, theta_lo=0.15, theta_hi=0.85, audit_budget=4000,
                  audit_by=("model",), leak_frac=0.5, min_audit=10, alpha=0.05)
    regimes = [
        ("neg-skill FP (motivating)", "valid",
         dict(c_true=0.0, fp_true=0.20, fp_hetero=True, fp_slope=0.6, fp_skill_corr="neg")),
        ("pos-skill FP (reversed)", "valid",
         dict(c_true=0.0, fp_true=0.20, fp_hetero=True, fp_slope=0.6, fp_skill_corr="pos")),
        ("skill-independent FP", "valid",
         dict(c_true=0.0, fp_true=0.20, fp_hetero=True, fp_slope=0.6, fp_skill_corr="none")),
        ("homogeneous contamination", "valid",
         dict(c_true=0.20, c_hetero=False, fp_true=0.0)),
        ("incomplete audit (A1 violated)", "must-break",
         dict(c_true=0.0, fp_true=0.30, fp_hetero=True, fp_slope=0.6, audit_miss=0.6)),
        # A3 stress: the weak oracle also UNDER-counts (false negatives, fn_true>0),
        # so observed scores deflate below theta^clean. The upper bound g=Y+v(1-Y)
        # covers theta^clean only if v bounds Pr(Z=1|Y=0) -- the chance an observed
        # FAILURE was truly correct -- which is large for strong agents (up to 0.36 at
        # theta=0.85 here). With v_true=0 the ceiling a_plus=Y cannot reach theta and
        # simultaneous interval coverage must drop; supplying a valid bound restores it.
        ("test false-neg (A3 violated)", "must-break",
         dict(c_true=0.0, fp_true=0.0, fn_true=0.10, v_true=0.0)),
        ("test false-neg, A3 bounded (valid v)", "valid",
         dict(c_true=0.0, fp_true=0.0, fn_true=0.10, v_true=0.45)),
    ]
    rows = []
    for label, expect, kw in regimes:
        cfg = SemiSimConfig(**common, **kw)
        cov, fd, ne, nb_fd = run_regime(cfg, N_TRIALS, N_JOBS, seed0=9000)
        rows.append({"regime": label, "expectation": expect,
                     "ranksentry_interval_cov": round(float(cov), 3),
                     "ranksentry_false_dom": round(float(fd), 3),
                     "ranksentry_edges": round(float(ne), 1),
                     "naive_false_dom": round(float(nb_fd), 3)})
        print(f"  {label:32s} [{expect:10s}] RC int-cov={cov:.3f} "
              f"RC false-dom={fd:.3f} RC edges={ne:.1f} | naive false-dom={nb_fd:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/bakeoff_misspec.csv", index=False)
    print(f"\nsaved -> {OUTDIR}/bakeoff_misspec.csv")


if __name__ == "__main__":
    main()
