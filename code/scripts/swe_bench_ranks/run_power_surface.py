"""MDE surface: minimum detectable clean gap over (theta, FP, n).

run_power_planning.py fixes one operating point (theta=0.72, FP=0.18). Benchmark
designers operate at other top-tier levels and audit qualities, so a small grid is
swept, reporting per cell the smallest clean gap Delta that RankSentry certifies as a
dominance at >=80% power. Deltas are capped at min(0.20, 1-theta) so theta+Delta<=1;
cells where no Delta in range reaches 80% power are reported as ">cap" (unreached).

Writes outputs/power_surface.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.audit.bounds import compute_weak_oracle_bounds
from ranksentry.certify.intervals import compute_clean_intervals
from ranksentry.certify.partial_order import certify_partial_order
from ranksentry.sim.semisim import SemiSimConfig, _audit, _generate

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
N_TRIALS = int(os.environ.get("RC_TRIALS", "150"))
N_JOBS = int(os.environ.get("RC_JOBS", "16"))

THETAS = (0.50, 0.70, 0.85)
FPS = (0.0, 0.18, 0.35)
NS = (500, 2000, 10000)
POWER_TARGET = 0.80


def _certifies(n, theta, fp, delta, seed):
    cfg = SemiSimConfig(M=2, n=n, theta_clean=np.array([theta, theta + delta]),
                        c_true=0.0, fp_true=fp, fp_hetero=False,
                        audit_budget=max(20, n // 2), audit_by=("model",),
                        leak_frac=0.0, min_audit=10, alpha=0.05)
    rng = np.random.default_rng(seed)
    data, th, Z = _generate(cfg, rng)
    audit_df, ast = _audit(data, Z, cfg.audit_budget, cfg.audit_by, rng)
    wb = compute_weak_oracle_bounds(data, audit_df, ast, method="stratum",
                                    bound="clopper_pearson", delta=cfg.alpha / 2,
                                    min_audit=cfg.min_audit)
    ci = compute_clean_intervals(data, u=wb.u, u_lower=wb.u_lower, alpha=cfg.alpha / 2,
                                 concentration="eb", simultaneity="bonferroni",
                                 contam_mode="none")
    cert = certify_partial_order(ci, reference=ci.table["a_minus"])
    return bool(cert.dominance[1, 0])


def _power(n, theta, fp, delta):
    from joblib import Parallel, delayed
    hits = Parallel(n_jobs=N_JOBS)(
        delayed(_certifies)(n, theta, fp, delta, 30000 + t) for t in range(N_TRIALS))
    return float(np.mean(hits))


def main():
    rows = []
    for theta in THETAS:
        cap = round(min(0.20, 1.0 - theta - 0.01), 3)
        grid = [round(d, 3) for d in np.arange(0.02, cap + 1e-9, 0.02)]
        for fp in FPS:
            for n in NS:
                mde = None
                for d in grid:
                    if _power(n, theta, fp, d) >= POWER_TARGET:
                        mde = d
                        break
                rows.append({"theta": theta, "fp": fp, "n": n,
                             "mde_gap_80pct": mde if mde is not None else float("nan"),
                             "delta_cap": cap})
                tag = f"{mde:.2f}" if mde is not None else f">{cap:.2f}"
                print(f"  theta={theta} FP={fp:.2f} n={n:6d}  MDE(80%)= {tag}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/power_surface.csv", index=False)
    print(f"\nsaved -> {OUTDIR}/power_surface.csv")


if __name__ == "__main__":
    main()
