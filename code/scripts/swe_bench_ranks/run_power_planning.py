"""Sample-size / audit-budget planning via a minimum-detectable-effect (MDE) sweep.

At n=500 the SWE-bench Verified top tier is a single statistical tie, so the planning
question is how large a benchmark (and audit) has to be to certify a given clean-score
gap.

Setup: two agents with clean scores theta and theta+Delta (theta=0.72, the real
top-tier level), weak-oracle FP=0.18 (the SWE-ABS median), audit budget = n/2 of
the passing patches, alpha=0.05. For each benchmark size n, the smallest
gap Delta that RankSentry certifies as a dominance with >=80% power over trials is
reported.

Result: at n=500 no gap up to the 0.20 cap reaches 80% power; the MDE falls to 0.18 at
n=1000, 0.08 at n=5000 and 0.04 at n=20000, so the 1-2 point gaps that separate real
leaderboard neighbours are out of reach at every size swept here.

Writes outputs/power_planning.csv.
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

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
N_TRIALS = int(os.environ.get("RC_TRIALS", "200"))
N_JOBS = int(os.environ.get("RC_JOBS", "16"))

N_GRID = (500, 1000, 2000, 5000, 10000, 20000)
DELTA_GRID = tuple(round(d, 3) for d in np.arange(0.01, 0.201, 0.01))
THETA = 0.72
FP = 0.18
POWER_TARGET = 0.80


def _certifies(n, delta, seed):
    cfg = SemiSimConfig(M=2, n=n, theta_clean=np.array([THETA, THETA + delta]),
                        c_true=0.0, fp_true=FP, fp_hetero=False,
                        audit_budget=max(20, n // 2), audit_by=("model",),
                        leak_frac=0.0, min_audit=10, alpha=0.05)
    rng = np.random.default_rng(seed)
    data, theta, Z = _generate(cfg, rng)
    audit_df, ast = _audit(data, Z, cfg.audit_budget, cfg.audit_by, rng)
    wb = compute_weak_oracle_bounds(data, audit_df, ast, method="stratum",
                                    bound="clopper_pearson", delta=cfg.alpha / 2,
                                    min_audit=cfg.min_audit)
    cst = assign_contamination_strata(data)
    ci = compute_clean_intervals(data, u=wb.u, u_lower=wb.u_lower, alpha=cfg.alpha / 2,
                                 concentration="eb", simultaneity="bonferroni",
                                 contam_mode="none")
    cert = certify_partial_order(ci, reference=ci.table["a_minus"])
    # agent 1 (index 1) is the stronger; certified iff it dominates agent 0
    return bool(cert.dominance[1, 0])


def _power(n, delta):
    from joblib import Parallel, delayed
    hits = Parallel(n_jobs=N_JOBS)(
        delayed(_certifies)(n, delta, 12000 + t) for t in range(N_TRIALS))
    return float(np.mean(hits))


def main():
    rows = []
    for n in N_GRID:
        mde = None
        powers = {}
        for d in DELTA_GRID:
            p = _power(n, d)
            powers[d] = p
            if mde is None and p >= POWER_TARGET:
                mde = d
                break
        rows.append({"n": n, "mde_gap_at_80pct_power": mde if mde is not None else float("nan"),
                     "max_delta_tried": DELTA_GRID[-1]})
        print(f"  n={n:6d}  MDE(80% power) = "
              f"{('%.3f' % mde) if mde is not None else '> %.2f' % DELTA_GRID[-1]}")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/power_planning.csv", index=False)
    print(f"\nsaved -> {OUTDIR}/power_planning.csv")


if __name__ == "__main__":
    main()
