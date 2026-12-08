"""Fine bar-grid deployment-gate sweep on real SWE-bench Verified.

The gate tables report three bars (tau in {0.50, 0.60, 0.70}). This script sweeps a
fine grid of clean bars and reports, at each bar, how many agents the gate certifies --
a deployment curve for both directions:

  * NO-GO / reject (theta_clean < tau): A1-FREE. Valid on the FULL 172-agent board (uses
    only the FP lower bound u^- an adversarial audit supplies for free). Reported with the
    raw ceiling (u^-=0, assumption-free), the SWE-ABS u^-, and the repo-block cluster e-value.

  * ADMIT (theta_clean > tau): needs an FP UPPER bound (Assumption A1), which exists ONLY
    for the 29 SWE-ABS-audited agents (A1-conditional) and the 20 randomly-audited agents
    (A1-discharged). Admit is therefore reported ONLY on those audited tiers, with no
    u^+=0 admit for the 143 un-audited agents (that would falsely assert they have zero
    false positives). The A1-free no-go scales to the whole board; admit does not.

Output: outputs/gate_sweep.csv  (one row per (direction, scope, tau)).
CPU-only, published SWE-ABS audit + externally supplied random-audit u^+ (no GPU/API).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.audit.bounds import (_fp_interval, weak_oracle_u_from_audit_counts)
from ranksentry.certify.selection import certified_gate, certified_reject_gate
from ranksentry.data import loaders

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
ALPHA = 0.10
DELTA_AUD = 0.05
# fine bar grid from 0.40 to 0.75 in 0.025 steps
TAUS = tuple(round(t, 3) for t in np.arange(0.40, 0.7501, 0.025))


def _u_lower_from_abs(data, abs_df, delta=DELTA_AUD):
    """Per-model (M,n) FP LOWER bound (Clopper-Pearson) on SWE-ABS detected FPs; 0 where
    no audit -> a valid lower bound on the true FP (true FP >= detected >= CP-lower)."""
    M, n = data.Y.shape
    ul = np.zeros((M, n))
    cmap = {r.model: (int(r.fp_count), int(r.n_resolved)) for r in abs_df.itertuples()}
    for a, mn in enumerate(data.models):
        if mn in cmap:
            fp, nr = cmap[mn]
            ul[a, :] = _fp_interval(fp, nr, delta, "clopper_pearson")[0]
    return ul


def _repo_clusters(data):
    return np.array([iid.rsplit("-", 1)[0] for iid in data.instance_ids])


def _human_uplus(data, human_df, col):
    """Per-model (M,n) FP UPPER bound from an externally supplied random audit.
    Models without an audit label get fallback 1.0 (no admit credit)."""
    M, n = data.Y.shape
    u = np.full((M, n), 1.0)
    cmap = {r.model: float(getattr(r, col)) for r in human_df.itertuples()}
    for a, mn in enumerate(data.models):
        if mn in cmap:
            u[a, :] = cmap[mn]
    return u


def main():
    lb = loaders.build_leaderboard("verified", min_resolved=5)
    abs_df = loaders.load_swe_abs_audit()
    audited = [m for m in lb.models if m in set(abs_df["model"])]
    sub29 = lb.subset_models(audited, name="verified_sweabs")

    ul172 = _u_lower_from_abs(lb, abs_df)
    clu172 = _repo_clusters(lb)
    u29 = weak_oracle_u_from_audit_counts(sub29, abs_df, delta=DELTA_AUD,
                                          bound="clopper_pearson")

    # random-audit u^+ (A1-discharged admit) on the 20 patch-shipping agents
    human = None
    hp = f"{OUTDIR}/random_audit_uplus.csv"
    if os.path.exists(hp):
        human = pd.read_csv(hp)
        h20 = [m for m in sub29.models if m in set(human["model"])]
        sub20 = lb.subset_models(h20, name="verified_human")
        uH_pm = _human_uplus(sub20, human, "human_u_plus_cp")
        uH_bf = _human_uplus(sub20, human, "human_u_plus_bonf")

    rows = []
    for tau in TAUS:
        # ---- A1-free NO-GO on the FULL 172 board (valid everywhere) ----
        n_raw = int(certified_reject_gate(lb, tau, alpha=ALPHA, u_lower=None).selected.sum())
        n_abs = int(certified_reject_gate(lb, tau, alpha=ALPHA, u_lower=ul172).selected.sum())
        n_clu = int(certified_reject_gate(lb, tau, alpha=ALPHA, u_lower=ul172,
                                          clusters=clu172).selected.sum())
        rows.append(dict(direction="no_go", scope="full_172", tau=tau,
                         M=lb.M, n_raw_ceiling=n_raw, n_sweabs=n_abs, n_cluster=n_clu))
        # ---- ADMIT only where an FP upper bound exists ----
        a_naive = int(certified_gate(sub29, tau, alpha=ALPHA, u=None,
                                     contam_mode="none").selected.sum())
        a_abs = int(certified_gate(sub29, tau, alpha=ALPHA, u=u29,
                                   contam_mode="none").selected.sum())
        row = dict(direction="admit", scope="audited_29", tau=tau, M=sub29.M,
                   n_naive=a_naive, n_sweabs=a_abs)
        if human is not None:
            row["n_human_permodel"] = int(certified_gate(
                sub20, tau, alpha=ALPHA, u=uH_pm, contam_mode="none").selected.sum())
            row["n_human_bonf"] = int(certified_gate(
                sub20, tau, alpha=ALPHA, u=uH_bf, contam_mode="none").selected.sum())
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/gate_sweep.csv", index=False)

    # console summary
    ng = df[df.direction == "no_go"]
    print("=== A1-free NO-GO across the full 172-agent board (fine bar grid) ===")
    for r in ng.itertuples():
        print(f"  tau={r.tau:.3f}: raw={int(r.n_raw_ceiling):3d}  "
              f"+SWE-ABS u^-={int(r.n_sweabs):3d}  "
              f"repo-cluster={int(r.n_cluster):3d}   (of {int(r.M)})")
    ad = df[df.direction == "admit"]
    print("\n=== ADMIT on audited tiers only (A1 / A1-discharged) ===")
    for r in ad.itertuples():
        extra = ""
        hpm = getattr(r, "n_human_permodel", np.nan)
        if "n_human_permodel" in df.columns and not (isinstance(hpm, float) and np.isnan(hpm)):
            extra = (f"  human-permodel={int(r.n_human_permodel):2d}/20  "
                     f"human-bonf={int(r.n_human_bonf):2d}/20")
        print(f"  tau={r.tau:.3f}: naive={int(r.n_naive):2d}/29  "
              f"SWE-ABS u^+={int(r.n_sweabs):2d}/29{extra}")
    print(f"\nsaved -> {OUTDIR}/gate_sweep.csv  ({len(df)} rows, {len(TAUS)} bars)")


if __name__ == "__main__":
    main()
