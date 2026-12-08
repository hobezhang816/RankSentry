"""Resampling SENSITIVITY of the real SWE-bench Verified deployment gate.

The real gate (outputs/fdr_gate_real.csv) reports a point result: at a tau=0.50 clean bar
RankSentry e-BH certifies 26 of 29 audited agents; at tau=0.60 exactly one survives. The
betting e-value is order-sensitive and the audit FP counts are estimated, so the result
is stressed four ways (resampling SENSITIVITY, not a new guarantee):

  * instance bootstrap   -- resample the 500 tasks with replacement (audit u fixed),
  * repo-block bootstrap -- resample whole repositories (respects task dependence),
  * order permutation    -- re-shuffle the instance order the betting e-value consumes,
  * SWE-ABS FP perturb   -- resample each agent's detected-FP count ~ Binomial(n_resolved,
                            p_hat) and re-derive u (audit estimation error).
An ORDER-ROBUST variant is also reported: the permutation-averaged e-value (the mean of
e-values is itself a valid e-value), which removes the order dependence by construction.

Result: the tau=0.50 certified set is stable (mean set size 17.0-26.0 across the four
stresses, Jaccard 0.60-0.90, the order-robust gate reproduces 26); the lone tau=0.60
survivor is order-sensitive (selected in <=43% of random orders). All positives are
conditional on treating SWE-ABS as a valid FP bound (A1); only the no-go/abstention
conclusions are unconditional.

Writes outputs/gate_stability.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.audit.bounds import weak_oracle_u_from_audit_counts
from ranksentry.certify.selection import _lower_contrib, certified_gate, e_bh, ev_mean_exceeds
from ranksentry.data import loaders

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
B = int(os.environ.get("RC_BOOT", "400"))
KPERM = int(os.environ.get("RC_KPERM", "64"))
ALPHA = 0.10
SEED = 0


def _sel_from_f(fmat, tau, order=None):
    M, n = fmat.shape
    if order is not None:
        fmat = fmat[:, order]
    ev = np.array([ev_mean_exceeds(fmat[m], tau, 0.0, 1.0) for m in range(M)])
    return e_bh(ev, ALPHA)


def _stats(sets, canon, sidx, total_runs):
    sizes = [len(s) for s in sets]
    surv = np.mean([sidx in s for s in sets]) if sidx is not None else float("nan")
    jac = []
    for s in sets:
        u = canon | s
        jac.append(len(canon & s) / len(u) if u else 1.0)
    return (round(float(np.mean(sizes)), 1), int(np.percentile(sizes, 5)),
            int(np.percentile(sizes, 95)), round(float(surv), 3), round(float(np.mean(jac)), 3))


def main():
    lb = loaders.build_leaderboard("verified", min_resolved=5)
    abs_df = loaders.load_swe_abs_audit()
    aud = [m for m in lb.models if m in set(abs_df["model"])]
    sub = lb.subset_models(aud, name="v")
    M, n = sub.Y.shape
    u = weak_oracle_u_from_audit_counts(sub, abs_df, delta=0.05, bound="clopper_pearson")
    f = _lower_contrib(sub, u, None, "none")
    repos = sub.instance_meta["repo"].to_numpy()
    uniq_repos = np.unique(repos)
    rng = np.random.default_rng(SEED)
    # audit table indexed for FP perturbation
    am = abs_df.set_index("model").reindex(sub.models)
    fp_hat = (am["fp_count"] / am["n_resolved"]).to_numpy()
    n_res = am["n_resolved"].to_numpy()

    rows = []
    for tau in (0.50, 0.60):
        canon_mask = certified_gate(sub, tau, alpha=ALPHA, u=u, contam_mode="none").selected
        canon = set(np.where(canon_mask)[0])
        # canonical tau=0.60 survivor (if any) is the agent tracked for selection freq
        sidx = (sorted(canon)[0] if (tau == 0.60 and canon) else
                (list(np.where(certified_gate(sub, 0.60, alpha=ALPHA, u=u, contam_mode="none").selected)[0]) or [None])[0])
        rows.append({"tau": tau, "method": "canonical (instance-id order)",
                     "mean_set_size": len(canon), "size_p05": len(canon), "size_p95": len(canon),
                     "survivor_freq": 1.0 if (sidx in canon) else 0.0, "mean_jaccard": 1.0})

        # order-robust permutation-averaged e-value (mean of e-values is a valid e-value)
        evbar = np.zeros(M)
        for k in range(KPERM):
            evbar += np.array([ev_mean_exceeds(f[m][rng.permutation(n)], tau, 0.0, 1.0) for m in range(M)])
        pa = set(np.where(e_bh(evbar / KPERM, ALPHA))[0])
        rows.append({"tau": tau, "method": "order-robust (perm-averaged e-val)",
                     "mean_set_size": len(pa), "size_p05": len(pa), "size_p95": len(pa),
                     "survivor_freq": 1.0 if (sidx in pa) else 0.0,
                     "mean_jaccard": round(len(canon & pa) / len(canon | pa) if (canon | pa) else 1.0, 3)})

        # instance bootstrap (u fixed: audit is aggregate)
        sets = [set(np.where(_sel_from_f(f[:, rng.integers(0, n, n)], tau))[0]) for _ in range(B)]
        m_, lo_, hi_, sv_, jc_ = _stats(sets, canon, sidx, B)
        rows.append({"tau": tau, "method": "instance bootstrap", "mean_set_size": m_,
                     "size_p05": lo_, "size_p95": hi_, "survivor_freq": sv_, "mean_jaccard": jc_})

        # repo-block (cluster) bootstrap
        sets = []
        for _ in range(B):
            chosen = rng.choice(uniq_repos, size=len(uniq_repos), replace=True)
            idx = np.concatenate([np.where(repos == r)[0] for r in chosen])
            sets.append(set(np.where(_sel_from_f(f[:, idx], tau))[0]))
        m_, lo_, hi_, sv_, jc_ = _stats(sets, canon, sidx, B)
        rows.append({"tau": tau, "method": "repo-block bootstrap", "mean_set_size": m_,
                     "size_p05": lo_, "size_p95": hi_, "survivor_freq": sv_, "mean_jaccard": jc_})

        # order permutation (u fixed)
        sets = [set(np.where(_sel_from_f(f, tau, order=rng.permutation(n)))[0]) for _ in range(B)]
        m_, lo_, hi_, sv_, jc_ = _stats(sets, canon, sidx, B)
        rows.append({"tau": tau, "method": "order permutation", "mean_set_size": m_,
                     "size_p05": lo_, "size_p95": hi_, "survivor_freq": sv_, "mean_jaccard": jc_})

        # SWE-ABS detected-FP count perturbation (audit estimation error) -> re-derive u
        sets = []
        for _ in range(B):
            fp_pert = rng.binomial(n_res.astype(int), np.clip(fp_hat, 0, 1))
            ap = am.copy(); ap["fp_count"] = fp_pert
            up = weak_oracle_u_from_audit_counts(sub, ap.reset_index(), delta=0.05, bound="clopper_pearson")
            sets.append(set(np.where(_sel_from_f(_lower_contrib(sub, up, None, "none"), tau))[0]))
        m_, lo_, hi_, sv_, jc_ = _stats(sets, canon, sidx, B)
        rows.append({"tau": tau, "method": "SWE-ABS FP-count perturb", "mean_set_size": m_,
                     "size_p05": lo_, "size_p95": hi_, "survivor_freq": sv_, "mean_jaccard": jc_})

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    df.to_csv(f"{OUTDIR}/gate_stability.csv", index=False)
    print(f"\nsaved -> {OUTDIR}/gate_stability.csv")


if __name__ == "__main__":
    main()
