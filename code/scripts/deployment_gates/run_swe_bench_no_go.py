"""Robust deployment gate: A1-free no-go, breakdown points, cluster-robust e-values.

Three design upgrades to the deployment gate, all on the real SWE-bench Verified board
(SWE-ABS-audited 29-agent top tier + the full 172-agent board):

(1a) A1-FREE CERTIFIED NO-GO (reject) GATE.  The admit gate (theta_clean > tau) needs
     the audit to be a valid FP *upper* bound (Assumption A1), which an adversarial
     detect-only audit cannot guarantee. Its dual -- certifying theta_clean < tau, a
     deployment NO-GO -- bets on the score *ceiling* g = Y(1-u^-) and needs only the FP
     *lower* bound u^-, which SWE-ABS supplies for free (true FP >= detected FP), so the
     reject set holds even if A1 fails. Reported with the raw ceiling (u^-=0,
     assumption-free) and with the SWE-ABS u^- (more power, still A1-free).  -> outputs/reject_gate.csv

(1b) PER-ADMISSION BREAKDOWN POINT (Rosenbaum-style sensitivity).  For each agent in the
     tau=0.50 admit set, the largest FP-inflation factor s_m at which its e-BH certificate
     still survives -- a robustness margin ("survives the audit under-detecting by up to
     s_m x").
     -> outputs/gate_breakdown.csv

(1c) CLUSTER-ROBUST e-VALUE.  Each betting e-value is a product over instances, but
     SWE-bench instances cluster by repository (django = 231/500). The bet is on per-repo
     block means instead, making the e-value a supermartingale over the *repo* filtration
     -- valid under arbitrary within-repo dependence. Low-powered (12 repos, one
     dominant); tests whether the admit set is cluster-robust.
     -> outputs/gate_cluster.csv

Plus a compact semi-sim VALIDITY check (known clean target): the reject gate controls the
false-rejection FDR and the cluster admit gate controls the admit FDR.
-> outputs/robust_gate_validity.csv

CPU-only, real published SWE-ABS audit (no GPU/API).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.audit.bounds import (_fp_interval, compute_weak_oracle_bounds,
                                   weak_oracle_u_from_audit_counts)
from ranksentry.certify.selection import certified_gate, certified_reject_gate
from ranksentry.data import loaders

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
ALPHA = 0.10
TAUS = (0.50, 0.60, 0.70)
DELTA_AUD = 0.05
N_TRIALS = int(os.environ.get("RC_TRIALS", "200"))
N_JOBS = int(os.environ.get("RC_JOBS", "16"))


def _u_lower_from_abs(data, abs_df, delta=DELTA_AUD):
    """Per-model (M,n) FP LOWER bound (Clopper-Pearson) on the SWE-ABS detected FPs; 0
    where no audit. Valid lower bound on the TRUE FP: true FP >= detected >= CP-lower."""
    M, n = data.Y.shape
    ul = np.zeros((M, n))
    cmap = {r.model: (int(r.fp_count), int(r.n_resolved)) for r in abs_df.itertuples()}
    for a, mn in enumerate(data.models):
        if mn in cmap:
            fp, nr = cmap[mn]
            ul[a, :] = _fp_interval(fp, nr, delta, "clopper_pearson")[0]
    return ul


def _repo_clusters(data):
    """SWE-bench instance id 'org__repo-NNNN' -> repo block 'org__repo'."""
    return np.array([iid.rsplit("-", 1)[0] for iid in data.instance_ids])


def _granularity_clusters(data, level):
    """Cluster labels at a chosen DEPENDENCE granularity. Whole-repo treats each repo as
    one dependent blob (ultra-conservative); module/file clusters bet on the level where
    dependence plausibly lives, parsed from the gold patch's primary edited path. A cluster
    e-value is valid under CROSS-cluster independence, so module-level is a weaker assumption
    than iid (cross-instance) and stronger than whole-repo (cross-repo)."""
    import re
    inst = loaders.load_instances("verified")
    def repo(iid):
        return iid.rsplit("-", 1)[0]
    def firstfile(iid):
        gp = str(inst.loc[iid, "gold_patch"]) if iid in inst.index else ""
        m = re.search(r"diff --git a/(\S+)", gp) or re.search(r"\+\+\+ b/(\S+)", gp)
        return m.group(1) if m else ""
    def lab(iid):
        if level == "repo":
            return repo(iid)
        k = {"module": 2, "file": 99}[level]
        seg = "/".join(firstfile(iid).split("/")[:k])
        return f"{repo(iid)}::{seg}" if seg else repo(iid)
    return np.array([lab(i) for i in data.instance_ids])


def cluster_granularity_table(sub29, abs_df):
    """Admit count vs the assumed dependence granularity: whole-repo is
    over-conservative; module-level recovers a valid cluster-robust admit."""
    u = weak_oracle_u_from_audit_counts(sub29, abs_df, delta=DELTA_AUD, bound="clopper_pearson")
    taus = (0.40, 0.45, 0.50, 0.55, 0.60)
    rows = []
    levels = [("whole-repo", "repo"), ("repo x module", "module"),
              ("repo x file", "file"), ("iid (no cluster)", None)]
    for name, lvl in levels:
        clu = None if lvl is None else _granularity_clusters(sub29, lvl)
        ncl = sub29.n if clu is None else int(len(np.unique(clu)))
        adm = {t: int(certified_gate(sub29, t, alpha=ALPHA, u=u, contam_mode="none",
                                     clusters=clu).selected.sum()) for t in taus}
        rows.append({"granularity": name, "n_clusters": ncl,
                     **{f"admit_tau_{t:.2f}": adm[t] for t in taus}})
        print(f"  [granularity] {name:18s} clusters={ncl:4d}  admit "
              + " ".join(f"{t}={adm[t]}" for t in taus))
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/gate_cluster_granularity.csv", index=False)
    return df


def reject_granularity_table(sub29, lb172, abs_df):
    """No-go count vs dependence granularity.

    This mirrors the admit-granularity table but for the A1-free reject gate. It
    separates two claims that are easy to conflate in prose: the 29-agent audited
    tier has a strong iid/file-level no-go at tau=0.70, while the full-board
    no-go remains non-vacuous even under the most conservative whole-repo block
    e-value.
    """
    rows = []
    levels = [("whole-repo", "repo"), ("repo x module", "module"),
              ("repo x file", "file"), ("iid (no cluster)", None)]
    for scope, data in [("29 audited tier", sub29), ("full board (172)", lb172)]:
        ul = _u_lower_from_abs(data, abs_df)
        for name, lvl in levels:
            clu = None if lvl is None else _granularity_clusters(data, lvl)
            ncl = data.n if clu is None else int(len(np.unique(clu)))
            nogo = {t: int(certified_reject_gate(data, t, alpha=ALPHA, u_lower=ul,
                                                 clusters=clu).selected.sum())
                    for t in TAUS}
            rows.append({"scope": scope, "granularity": name, "n_clusters": ncl,
                         **{f"reject_tau_{t:.2f}": nogo[t] for t in TAUS}})
            print(f"  [reject granularity] {scope:18s} {name:18s} clusters={ncl:4d}  "
                  + " ".join(f"{t}={nogo[t]}" for t in TAUS))
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/reject_gate_granularity.csv", index=False)
    return df


# ---------------------------------------------------------------- (1a) reject gate
def reject_gate_table(sub29, lb172, abs_df):
    ul29 = _u_lower_from_abs(sub29, abs_df)
    ul172 = _u_lower_from_abs(lb172, abs_df)
    clu29, clu172 = _repo_clusters(sub29), _repo_clusters(lb172)
    rows = []
    for scope, data, ul, clu in [("29 audited tier", sub29, ul29, clu29),
                                 ("full board (172)", lb172, ul172, clu172)]:
        for tau in TAUS:
            n_raw = int(certified_reject_gate(data, tau, alpha=ALPHA, u_lower=None).selected.sum())
            n_aud = int(certified_reject_gate(data, tau, alpha=ALPHA, u_lower=ul).selected.sum())
            n_clu = int(certified_reject_gate(data, tau, alpha=ALPHA, u_lower=ul,
                                              clusters=clu).selected.sum())
            rows.append({"scope": scope, "tau": tau, "M": data.M,
                         "n_belowbar_raw_ceiling": n_raw,
                         "n_belowbar_sweabs_uminus": n_aud,
                         "n_belowbar_cluster": n_clu})
            print(f"  [reject A1-free] {scope:18s} tau={tau:.2f}: certified below = "
                  f"{n_raw} (raw) -> {n_aud} (+SWE-ABS u^-) -> {n_clu} (repo-cluster)")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/reject_gate.csv", index=False)
    return df


# ---------------------------------------------------------------- (1b) breakdown point
def breakdown_table(sub29, abs_df, tau=0.50):
    scales = np.round(np.arange(1.0, 3.001, 0.05), 2)
    raw = sub29.raw_scores().to_numpy()
    # detected FP point rate per model (for reporting)
    cmap = {r.model: r.fp_count / r.n_resolved for r in abs_df.itertuples()}
    detfp = np.array([cmap.get(m, np.nan) for m in sub29.models])
    # admit set at each scale
    admit_at = {}
    for s in scales:
        u = weak_oracle_u_from_audit_counts(sub29, abs_df, delta=DELTA_AUD,
                                            bound="clopper_pearson", scale=s)
        admit_at[s] = certified_gate(sub29, tau, alpha=ALPHA, u=u,
                                     contam_mode="none").selected
    base = admit_at[1.0]
    rows = []
    for a, m in enumerate(sub29.models):
        if not base[a]:
            continue
        surv = [s for s in scales if admit_at[s][a]]
        bp = max(surv) if surv else 1.0
        rows.append({"agent": m, "raw": round(float(raw[a]), 3),
                     "detected_fp": round(float(detfp[a]), 3),
                     "breakdown_scale": float(bp)})
    df = pd.DataFrame(rows).sort_values("breakdown_scale", ascending=False)
    df.to_csv(f"{OUTDIR}/gate_breakdown.csv", index=False)
    n0 = int(base.sum())
    for thr in (1.25, 1.5, 2.0):
        k = int((df["breakdown_scale"] >= thr - 1e-9).sum())
        print(f"  [breakdown tau={tau}] of {n0} admitted, {k} survive FP-inflation x{thr}")
    print(f"  [breakdown] median breakdown factor = {df['breakdown_scale'].median():.2f} "
          f"(max grid {scales.max():g})")
    return df, n0


# ---------------------------------------------------------------- (1c) cluster e-value
def cluster_table(sub29, abs_df):
    u = weak_oracle_u_from_audit_counts(sub29, abs_df, delta=DELTA_AUD,
                                        bound="clopper_pearson")
    clu = _repo_clusters(sub29)
    rows = []
    for tau in TAUS:
        n_iid = int(certified_gate(sub29, tau, alpha=ALPHA, u=u, contam_mode="none").selected.sum())
        n_clu = int(certified_gate(sub29, tau, alpha=ALPHA, u=u, contam_mode="none",
                                   clusters=clu).selected.sum())
        rows.append({"tau": tau, "n_repos": int(len(np.unique(clu))),
                     "ranksentry_admit_iid": n_iid, "ranksentry_admit_cluster": n_clu})
        print(f"  [cluster admit] tau={tau:.2f}: iid e-value {n_iid} -> "
              f"repo-block e-value {n_clu}")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/gate_cluster.csv", index=False)
    return df


# ---------------------------------------------------------------- validity semi-sim
def _validity_trial(cfg, tau, seed):
    from ranksentry.sim.semisim import _audit, _generate
    rng = np.random.default_rng(seed)
    data, theta, Z = _generate(cfg, rng)
    above = theta >= tau                     # null for the reject gate / truth for admit
    audit_df, ast = _audit(data, Z, cfg.audit_budget, cfg.audit_by, rng)
    wb = compute_weak_oracle_bounds(data, audit_df, ast, method="stratum",
                                    bound="clopper_pearson", delta=cfg.alpha / 2,
                                    min_audit=cfg.min_audit)
    out = {}
    # reject gate: certify theta < tau; false rejection = selected but actually >= tau
    for name, ul in [("reject_raw", None), ("reject_audit", wb.u_lower)]:
        sel = certified_reject_gate(data, tau, alpha=cfg.alpha, u_lower=ul).selected
        ns = int(sel.sum())
        out[f"{name}_fdr"] = float((sel & above).sum() / ns) if ns else 0.0
        out[f"{name}_n"] = ns
    # cluster admit gate FDR under synthetic blocks (admit FDR = selected but clean<=tau)
    n = data.Y.shape[1]
    clusters = np.arange(n) // max(1, n // 12)
    for name, cl in [("admit_iid", None), ("admit_cluster", clusters)]:
        sel = certified_gate(data, tau, alpha=cfg.alpha, u=wb.u, contam_mode="none",
                             clusters=cl).selected
        ns = int(sel.sum())
        out[f"{name}_fdr"] = float((sel & ~above).sum() / ns) if ns else 0.0
        out[f"{name}_n"] = ns
    return out


def validity_table(tau=0.5):
    from joblib import Parallel, delayed

    from ranksentry.sim.semisim import SemiSimConfig
    common = dict(M=12, n=1200, theta_lo=0.15, theta_hi=0.85, audit_budget=500,
                  audit_by=("model",), leak_frac=0.4, min_audit=10, alpha=ALPHA)
    regimes = {
        "clean": SemiSimConfig(**common, c_true=0.0, fp_true=0.0),
        "adversarial": SemiSimConfig(**common, c_true=0.20, c_hetero=True, fp_true=0.12,
                                     fp_hetero=True, fp_slope=0.9),
    }
    rows = []
    for rname, cfg in regimes.items():
        res = Parallel(n_jobs=N_JOBS)(delayed(_validity_trial)(cfg, tau, 9000 + t)
                                      for t in range(N_TRIALS))
        agg = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
        rows.append({"regime": rname,
                     "reject_raw_FDR": round(agg["reject_raw_fdr"], 3),
                     "reject_audit_FDR": round(agg["reject_audit_fdr"], 3),
                     "reject_audit_n": round(agg["reject_audit_n"], 1),
                     "admit_iid_FDR": round(agg["admit_iid_fdr"], 3),
                     "admit_cluster_FDR": round(agg["admit_cluster_fdr"], 3),
                     "admit_iid_n": round(agg["admit_iid_n"], 1),
                     "admit_cluster_n": round(agg["admit_cluster_n"], 1),
                     "fdr_target": ALPHA})
        print(f"  [validity {rname}] reject-FDR raw={rows[-1]['reject_raw_FDR']:.3f} "
              f"audit={rows[-1]['reject_audit_FDR']:.3f} | admit-FDR "
              f"iid={rows[-1]['admit_iid_FDR']:.3f} cluster={rows[-1]['admit_cluster_FDR']:.3f} "
              f"(target {ALPHA})")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/robust_gate_validity.csv", index=False)
    return df


def main():
    lb = loaders.build_leaderboard("verified", min_resolved=5)
    abs_df = loaders.load_swe_abs_audit()
    audited = [m for m in lb.models if m in set(abs_df["model"])]
    sub29 = lb.subset_models(audited, name="verified_sweabs")

    print("\n=== (1a) A1-free certified NO-GO (reject) gate ===")
    reject_gate_table(sub29, lb, abs_df)
    print("\n=== (1b) per-admission breakdown point (A1 robustness margin), tau=0.50 ===")
    breakdown_table(sub29, abs_df, tau=0.50)
    print("\n=== (1c) cluster-robust (repo-block) admit e-value ===")
    cluster_table(sub29, abs_df)
    print("\n=== (1d) cluster granularity sensitivity (repo vs module vs file vs iid) ===")
    cluster_granularity_table(sub29, abs_df)
    print("\n=== (1e) no-go granularity sensitivity (repo vs module vs file vs iid) ===")
    reject_granularity_table(sub29, lb, abs_df)
    print("\n=== validity semi-sim (known clean target) ===")
    validity_table(tau=0.5)
    print(f"\nsaved -> {OUTDIR}/{{reject_gate,reject_gate_granularity,"
          "gate_breakdown,gate_cluster,robust_gate_validity}}.csv")


if __name__ == "__main__":
    main()
