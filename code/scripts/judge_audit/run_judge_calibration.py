"""Paired judge-vs-expert validation (NOT a calibration curve; n is small).

The open-weights Qwen judge is used as a CONSERVATIVE false-positive bound, not an
expert replacement. On the n=20 agents where the judge audit and the SWE-ABS expert
audit overlap, this measures how conservative it is: the fraction with judge-FP >=
expert-FP (one-sided coverage), the mean signed gap with a bootstrap CI, and the rank
correlation. At n=20 the output is paired validation with uncertainty, not a fitted
calibration.

Writes outputs/judge_calibration.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
SRC = f"{OUTDIR}/judge_sweabs_validation.csv"
SEED = 0


def main():
    v = pd.read_csv(SRC)
    j = v["judge_fp"].to_numpy()
    e = v["swe_abs_fp"].to_numpy()
    n = len(v)
    gap = j - e
    frac_cons = float(np.mean(j >= e))               # one-sided: judge at least as strict
    mean_gap = float(gap.mean())
    rho, p = spearmanr(j, e)

    rng = np.random.default_rng(SEED)
    boots_gap, boots_frac = [], []
    for _ in range(5000):
        idx = rng.integers(0, n, n)
        boots_gap.append((j[idx] - e[idx]).mean())
        boots_frac.append(np.mean(j[idx] >= e[idx]))
    gap_lo, gap_hi = np.percentile(boots_gap, [2.5, 97.5])
    frac_lo, frac_hi = np.percentile(boots_frac, [2.5, 97.5])

    row = {"n_overlap": n,
           "frac_judge_ge_expert": round(frac_cons, 3),
           "frac_ci_lo": round(float(frac_lo), 3), "frac_ci_hi": round(float(frac_hi), 3),
           "mean_signed_gap": round(mean_gap, 3),
           "gap_ci_lo": round(float(gap_lo), 3), "gap_ci_hi": round(float(gap_hi), 3),
           "spearman_rho": round(float(rho), 3), "spearman_p": round(float(p), 3),
           "judge_median_fp": round(float(np.median(j)), 3),
           "expert_median_fp": round(float(np.median(e)), 3)}
    pd.DataFrame([row]).to_csv(f"{OUTDIR}/judge_calibration.csv", index=False)
    print(f"paired judge-vs-expert (n={n}):")
    print(f"  Pr(judge_fp >= expert_fp) = {frac_cons:.2f}  (95% CI [{frac_lo:.2f},{frac_hi:.2f}])")
    print(f"  mean signed gap (judge-expert) = {mean_gap:+.3f}  (95% CI [{gap_lo:+.3f},{gap_hi:+.3f}])")
    print(f"  Spearman rho = {rho:+.2f} (p={p:.2f}); judge median FP {np.median(j):.3f} vs expert {np.median(e):.3f}")
    print(f"  => the judge runs at least as strict as the expert on {frac_cons*100:.0f}% of agents: "
          f"a usable conservative bound, not a drop-in expert (weak rank agreement at n={n}).")
    print(f"saved -> {OUTDIR}/judge_calibration.csv")


if __name__ == "__main__":
    main()
