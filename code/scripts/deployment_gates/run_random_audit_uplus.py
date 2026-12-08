"""Derive a per-model u^+ from the random-sample audit labels and re-run the gates.

Reads the random-sample audit data and keeps rows whose
``human_label`` is filled: 1 = genuine fix, 0 = semantic false positive. The sample
is a uniform random draw of each agent's passing patches, so the per-model FP count
is unbiased and a one-sided Clopper-Pearson UPPER bound is a valid u^+.

Writes three CSVs:
  * outputs/random_audit_meta.csv   -- coverage counts, overall FP rate, the two
    reviewer columns' agreement / Cohen's kappa (when both are present), and the
    median u^+ at both levels
  * outputs/random_audit_uplus.csv  -- per model: n, FP count/rate, CP u^+ at delta
    and at the Bonferroni level delta/M, CP u^-, and the SWE-ABS rate for contrast
  * outputs/gate_uplus.csv          -- at tau in {0.50, 0.60, 0.70}: admit counts
    under the per-model / Bonferroni / repo-block-cluster u^+, plus the reject
    (below-bar) count from the u^- ceiling as a cross-check

Run from code/: python scripts/deployment_gates/run_random_audit_uplus.py --labels PATH
Audit data is supplied separately and is not bundled with the public code.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ranksentry.audit.bounds import _fp_interval, _fp_upper
from ranksentry.certify.selection import certified_gate, certified_reject_gate
from ranksentry.data import loaders

OUTDIR = "outputs"
ROOT = Path(__file__).resolve().parents[2]
ALPHA = 0.10
DELTA_AUD = 0.05
TAUS = (0.50, 0.60, 0.70)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    audit_dir = Path(os.environ.get("RANKSENTRY_AUDIT_DIR", str(ROOT / "human_audit")))
    parser.add_argument(
        "--labels", type=Path, default=audit_dir / "swe_random_sample_labels.csv",
        help="External random-sample labels CSV (defaults to RANKSENTRY_AUDIT_DIR).",
    )
    args = parser.parse_args()
    if not args.labels.is_file():
        parser.error(
            f"Missing audit input: {args.labels}. Audit data is not bundled; "
            "supply --labels or RANKSENTRY_AUDIT_DIR."
        )
    df = pd.read_csv(args.labels)
    os.makedirs(OUTDIR, exist_ok=True)
    lab = df[pd.to_numeric(df["human_label"], errors="coerce").notna()].copy()
    lab["human_label"] = lab["human_label"].astype(int)
    if lab.empty:
        raise SystemExit("no labelled rows yet (fill human_label = 0/1).")

    # audit metadata: coverage + agreement / Cohen's kappa between the two reviewer
    # columns (if present)
    n_lab = len(lab); n_fp = int((lab["human_label"] == 0).sum())
    n_agents_audited = lab["model"].nunique()
    n_agents_nopatch = df["model"].nunique() - n_agents_audited
    meta = {"n_labelled": n_lab, "n_fp": n_fp, "fp_rate": round(n_fp / n_lab, 4),
            "n_agents_audited": n_agents_audited, "n_agents_nopatch": n_agents_nopatch}
    rev = [c for c in ("reviewer_a_label", "reviewer_b_label") if c in df.columns]
    if len(rev) == 2:
        b = df[df[rev[0]].notna() & df[rev[1]].notna()]
        a1 = b[rev[0]].astype(int); a2 = b[rev[1]].astype(int)
        po = float((a1 == a2).mean())
        pe = float(a1.mean() * a2.mean() + (1 - a1.mean()) * (1 - a2.mean()))
        meta["reviewer_agreement"] = round(po, 4)
        meta["reviewer_kappa"] = round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0
    pd.DataFrame([meta]).to_csv(f"{OUTDIR}/random_audit_meta.csv", index=False)
    print(f"[meta] {meta}")
    lb = loaders.build_leaderboard("verified", min_resolved=5)
    abs_df = loaders.load_swe_abs_audit().dropna(subset=["model"])
    absfp = {r.model: (int(r.fp_count), int(r.n_resolved)) for r in abs_df.itertuples()}

    # per-model FP count k / labelled n  ->  CP upper (valid u^+) and lower (u^-).
    # u_plus_cp is the per-model 95% bound (delta); u_plus_bonf is the SIMULTANEOUS bound at
    # the Bonferroni level delta/M_audited, needed for a family-wise A1-discharge claim.
    M_aud = lab["model"].nunique()
    rows = []
    for m, g in lab.groupby("model"):
        n = len(g)
        k = int((g["human_label"] == 0).sum())          # FP = labelled-not-genuine
        u_plus = _fp_upper(k, n, DELTA_AUD, "clopper_pearson")
        u_plus_bonf = _fp_upper(k, n, DELTA_AUD / M_aud, "clopper_pearson")
        u_minus = _fp_interval(k, n, DELTA_AUD, "clopper_pearson")[0]
        sfp, snr = absfp.get(m, (0, 0))
        rows.append({"model": m, "n_labelled": n, "human_fp_count": k,
                     "human_fp_rate": round(k / n, 3),
                     "human_u_plus_cp": round(float(u_plus), 3),
                     "human_u_plus_bonf": round(float(u_plus_bonf), 3),
                     "human_u_minus_cp": round(float(u_minus), 3),
                     "sweabs_fp_rate": round(sfp / snr, 3) if snr else np.nan})
    up = pd.DataFrame(rows).sort_values("human_fp_rate", ascending=False)
    up.to_csv(f"{OUTDIR}/random_audit_uplus.csv", index=False)
    print(up.to_string(index=False))
    n_audited = up["model"].nunique()
    print(f"\n[u+] {n_audited}/29 agents have a valid u^+ "
          f"(median {up['human_u_plus_cp'].median():.3f}); "
          f"mean audit FP {up['human_fp_rate'].mean():.3f} vs SWE-ABS "
          f"{up['sweabs_fp_rate'].mean():.3f}")

    # build (M,n) u^+ / u^- matrices on the audited subset, then re-run the gates
    sub = lb.subset_models([m for m in lb.models if m in set(up["model"])],
                           name="verified_humanaudit")
    M, ncol = sub.Y.shape
    upm = {r["model"]: r for _, r in up.iterrows()}
    U_plus = np.zeros((M, ncol)); U_bonf = np.zeros((M, ncol)); U_minus = np.zeros((M, ncol))
    for a, m in enumerate(sub.models):
        U_plus[a, :] = upm[m]["human_u_plus_cp"]
        U_bonf[a, :] = upm[m]["human_u_plus_bonf"]
        U_minus[a, :] = upm[m]["human_u_minus_cp"]
    meta["uplus_median_permodel"] = round(float(up["human_u_plus_cp"].median()), 3)
    meta["uplus_median_bonferroni"] = round(float(up["human_u_plus_bonf"].median()), 3)
    pd.DataFrame([meta]).to_csv(f"{OUTDIR}/random_audit_meta.csv", index=False)

    clu = np.array([iid.rsplit("-", 1)[0] for iid in sub.instance_ids])
    grows = []
    for tau in TAUS:
        admit = int(certified_gate(sub, tau, alpha=ALPHA, u=U_plus,
                                   contam_mode="none").selected.sum())
        admit_bonf = int(certified_gate(sub, tau, alpha=ALPHA, u=U_bonf,
                                        contam_mode="none").selected.sum())
        admit_clu = int(certified_gate(sub, tau, alpha=ALPHA, u=U_plus,
                                       contam_mode="none", clusters=clu).selected.sum())
        reject = int(certified_reject_gate(sub, tau, alpha=ALPHA,
                                           u_lower=U_minus).selected.sum())
        grows.append({"tau": tau, "n_audited_agents": M,
                      "admit_A1_discharged_permodel": admit,
                      "admit_A1_discharged_bonferroni": admit_bonf,
                      "admit_A1_discharged_cluster": admit_clu,
                      "reject_belowbar": reject})
        print(f"  [gate w/ audit u^+] tau={tau:.2f}: A1-discharged admit per-model={admit} "
              f"simultaneous(Bonf)={admit_bonf} cluster={admit_clu}  reject={reject}")
    pd.DataFrame(grows).to_csv(f"{OUTDIR}/gate_uplus.csv", index=False)
    print(f"\nsaved -> {OUTDIR}/random_audit_uplus.csv, {OUTDIR}/gate_uplus.csv")


if __name__ == "__main__":
    main()
