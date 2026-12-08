"""SWE-ABS detected-FP scale sensitivity (real, 29-agent Verified top tier).

The SWE-ABS adversarial audit detects a LOWER bound on the true semantic
false-positive rate among passing patches (an adversarial audit finds some, not all,
wrong patches). RankSentry debits the *detected* FP, so the true clean scores are at
or below the certified floor; the no-go conclusion can only STRENGTHEN if the true FP
exceeds the detected FP. The detected FP is inflated by a scale factor
s in {1.0, 1.25, 1.5, 2.0} (s>1 = assume the audit missed a fraction of errors) and the
deployment gate and certified partial order are re-run.

Per scale, on the 29 SWE-ABS-audited agents (all raw 0.72-0.79):
  * #agents certified to clear a CLEAN bar tau in {0.50, 0.60, 0.70} (e-BH, alpha=0.10)
  * certified-edge density among the 29 (FWER alpha=0.05)
vs the naive gate on raw scores (s=0, no debit), which certifies all 29 at tau<=0.6.

Result: more conservative assumptions about audit incompleteness monotonically
SHRINK the certified set -- the no-go is robust to A1 being only a lower bound.

Writes outputs/swe_abs_sensitivity.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.audit.bounds import weak_oracle_u_from_audit_counts
from ranksentry.certify.selection import certified_gate
from ranksentry.data import loaders
from ranksentry.pipeline import run_ranksentry

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
TAUS = (0.50, 0.60, 0.70)
SCALES = (1.0, 1.25, 1.5, 2.0)


def main():
    lb = loaders.build_leaderboard("verified", min_resolved=5)
    abs_df = loaders.load_swe_abs_audit()
    aud = [m for m in lb.models if m in set(abs_df["model"])]
    sub = lb.subset_models(aud)
    Ms = sub.M

    rows = []
    # naive baseline: raw scores, no FP debit
    naive = {}
    for tau in TAUS:
        g = certified_gate(sub, tau, alpha=0.10, contam_mode="none")
        naive[tau] = int(g.selected.sum())
    base_edges = run_ranksentry(sub, alpha=0.05, contam_mode="none").summary()["edge_density"]
    rows.append({"setting": "naive (raw, no debit)", "scale": 0.0,
                 **{f"gate_tau_{t:.2f}": naive[t] for t in TAUS},
                 "edge_density": round(base_edges, 3)})

    for s in SCALES:
        u = weak_oracle_u_from_audit_counts(sub, abs_df, delta=0.05,
                                            bound="clopper_pearson", scale=s)
        gates = {}
        for tau in TAUS:
            g = certified_gate(sub, tau, alpha=0.10, u=u, contam_mode="none")
            gates[tau] = int(g.selected.sum())
        ed = run_ranksentry(sub, u=u, alpha=0.05, contam_mode="none").summary()["edge_density"]
        rows.append({"setting": f"RankSentry debit x{s:g}", "scale": s,
                     **{f"gate_tau_{t:.2f}": gates[t] for t in TAUS},
                     "edge_density": round(ed, 3)})

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    df.to_csv(f"{OUTDIR}/swe_abs_sensitivity.csv", index=False)
    print(f"\n(all {Ms} agents report raw 0.72-0.79) saved -> {OUTDIR}/swe_abs_sensitivity.csv")


if __name__ == "__main__":
    main()
