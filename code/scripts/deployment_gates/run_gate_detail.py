"""Per-agent detail of the real deployment gate at tau=0.60.

Names the single survivor and its nearest non-survivors among the 29 SWE-ABS-audited
top agents. The survivor is selected not on raw pass rate (it ties at the top) but on
having the lowest detected false-positive rate. Source: real Verified outcomes +
SWE-ABS detected FP.

Writes outputs/gate_detail.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.audit.bounds import weak_oracle_u_from_audit_counts
from ranksentry.certify.selection import certified_gate
from ranksentry.data import loaders

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
TAU = 0.60


def main():
    lb = loaders.build_leaderboard("verified", min_resolved=5)
    abs_df = loaders.load_swe_abs_audit()
    aud = [m for m in lb.models if m in set(abs_df["model"])]
    sub = lb.subset_models(aud)
    u = weak_oracle_u_from_audit_counts(sub, abs_df, delta=0.05, bound="clopper_pearson")
    g = certified_gate(sub, TAU, alpha=0.10, u=u, contam_mode="none")

    raw = sub.raw_scores().to_numpy()
    ubar = u.mean(axis=1)                       # per-agent detected-FP CP-upper bound
    debiased = raw * (1.0 - ubar)               # debiased lower contribution mean
    df = pd.DataFrame({
        "model": sub.models, "raw_pass_rate": np.round(raw, 3),
        "detected_fp_ub": np.round(ubar, 3),
        "debiased_score": np.round(debiased, 3),
        "evalue": np.round(g.evalues, 2),
        "certified": g.selected,
    }).sort_values("debiased_score", ascending=False).reset_index(drop=True)

    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 48)
    print(f"tau={TAU}: {int(g.selected.sum())} of {sub.M} certified\n")
    print(df.head(6).to_string(index=False))
    df.to_csv(f"{OUTDIR}/gate_detail.csv", index=False)
    print(f"\nsaved -> {OUTDIR}/gate_detail.csv")


if __name__ == "__main__":
    main()
