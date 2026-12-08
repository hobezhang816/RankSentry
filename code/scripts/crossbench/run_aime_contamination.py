"""AIME (math, numeric answer-matching) board: contamination certificate + RankSentry.

Weak oracle Y = final integer answer matches gold. Clean Z = correct DERIVATION (audited
separately by run_aime_audit.py -> u^+; read here if present, else u^+=0). The
numeric-match verifier admits two FP modes RankSentry targets: right-answer-wrong-reasoning
and memorized answers. Contamination uses the staggered model-cutoff design: a problem is
stale (potentially trained-on) for model m iff its AIME year <= m's cutoff. Two-way
problem x model fixed effects identify the stale effect within problem (difficulty) and
within model (skill); placebo shuffles cutoffs.

Writes outputs/aime_fe.csv, aime_loo.csv, aime_board.csv.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from ranksentry.data.loaders import DATA_STORE
from ranksentry.data.schema import LeaderboardData
from ranksentry.pipeline import run_ranksentry

DS = DATA_STORE / "reasoning"
GEN = DS / "gen"
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
SEED = 0


def main():
    roster = {m["name"]: m for m in json.load(open(DS / "model_roster.json"))}
    rows = []
    for gp in sorted(GEN.glob("aime__*.parquet")):
        name = gp.name[len("aime__"):-len(".parquet")]
        d = pd.read_parquet(gp)[["qid", "year", "gold", "pred", "correct"]].copy()
        d["model"] = name
        rows.append(d)
    if not rows:
        print("no AIME generations yet"); return
    long = pd.concat(rows, ignore_index=True)
    models = sorted(long["model"].unique())
    print(f"AIME board: {len(models)} models x {long['qid'].nunique()} problems; "
          f"acc by model:\n" + long.groupby('model')['correct'].mean().round(3).to_string())

    long["cutoff"] = long["model"].map(lambda m: int(roster[m]["cutoff"][:4]))
    long["stale"] = (long["year"] <= long["cutoff"]).astype(int)
    rng = np.random.default_rng(SEED)

    def fe_coef(df):
        m = smf.ols("correct ~ stale + C(qid) + C(model)", data=df).fit(
            cov_type="cluster", cov_kwds={"groups": df["qid"]})
        lo, hi = m.conf_int().loc["stale"]
        return float(m.params["stale"]), float(lo), float(hi), float(m.pvalues["stale"])
    coef, lo, hi, pv = fe_coef(long)
    cutoffs = [roster[m]["cutoff"][:4] for m in models]
    placebo = []
    for _ in range(20):
        perm = list(rng.permutation([int(c) for c in cutoffs]))
        cmap = {m: perm[i] for i, m in enumerate(models)}
        d2 = long.copy(); d2["stale"] = (d2["year"] <= d2["model"].map(cmap)).astype(int)
        try: placebo.append(fe_coef(d2)[0])
        except Exception: pass
    fe_rows = [{"spec": "two-way FE (problem+model), real", "stale_coef": round(coef, 4),
                "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "p_value": round(pv, 4), "n_obs": int(len(long))},
               {"spec": "placebo (shuffled cutoffs)", "stale_coef": round(float(np.mean(placebo)), 4),
                "ci_lo": np.nan, "ci_hi": np.nan, "p_value": np.nan, "n_obs": int(len(long))}]
    # leave-one-model-out
    loo = []
    for drop in models:
        try:
            c2, _, _, p2 = fe_coef(long[long["model"] != drop])
            loo.append({"dropped": drop, "stale_coef": round(c2, 4), "p_value": round(p2, 4)})
        except Exception: pass
    pd.DataFrame(fe_rows).to_csv(f"{OUTDIR}/aime_fe.csv", index=False)
    pd.DataFrame(loo).to_csv(f"{OUTDIR}/aime_loo.csv", index=False)
    print(f"\nPRIMARY two-way FE stale coef = {coef:+.4f} (95% CI [{lo:+.4f},{hi:+.4f}], p={pv:.3f}); "
          f"placebo = {np.mean(placebo):+.4f}; LOO range [{min(r['stale_coef'] for r in loo):+.4f},"
          f"{max(r['stale_coef'] for r in loo):+.4f}]")

    # ---- RankSentry board (Y matrix) with optional reasoning-audit u^+ and contam debit ----
    qids = sorted(long["qid"].unique()); qi = {q: j for j, q in enumerate(qids)}
    Y = np.full((len(models), len(qids)), np.nan)
    yr = np.zeros(len(qids))
    for _, r in long.iterrows():
        Y[models.index(r["model"]), qi[r["qid"]]] = r["correct"]; yr[qi[r["qid"]]] = r["year"]
    keep = ~np.isnan(Y).any(axis=0)
    Yk = Y[:, keep].astype(int); qk = [q for q, k in zip(qids, keep) if k]; yrk = yr[keep]
    lb = LeaderboardData(models, qk, Yk, model_meta=pd.DataFrame({"model": models}), name="aime")
    # reasoning-audit u^+ if available (per-model), else 0
    audit_p = Path(f"{OUTDIR}/aime_audit.csv")
    if audit_p.exists():
        au = pd.read_csv(audit_p).set_index("model")
        uvec = np.array([float(au["u_plus_cp"].get(m, 0.0)) for m in models])
    else:
        uvec = np.zeros(len(models))
    M, n = Yk.shape
    U = np.broadcast_to(uvec[:, None], (M, n)).copy()
    raw = run_ranksentry(lb, alpha=0.05, contam_mode="none").summary()        # no audit
    base = run_ranksentry(lb, u=U, alpha=0.05, contam_mode="none").summary()  # + reasoning audit u^+
    # contamination debit: subtract the (conservative) FE stale effect on each model's stale cells
    cstar = max(0.0, hi)  # one-sided upper CI of the pooled stale effect (conservative)
    C = np.zeros((M, n))
    for i, m in enumerate(models):
        C[i, yrk <= int(roster[m]["cutoff"][:4])] = cstar
    deb = run_ranksentry(lb, u=U, c=C, alpha=0.05, contam_mode="subtract").summary()
    pd.DataFrame([
        {"config": "finite-sample only", "edge_density": round(raw["edge_density"], 3),
         "adj_cert_frac": round(raw["frac_adjacent_certified"], 4), "mean_rank_width": round(raw["mean_rank_width"], 1)},
        {"config": "+ reasoning audit u^+", "edge_density": round(base["edge_density"], 3),
         "adj_cert_frac": round(base["frac_adjacent_certified"], 4), "mean_rank_width": round(base["mean_rank_width"], 1)},
        {"config": "+ contamination debit", "edge_density": round(deb["edge_density"], 3),
         "adj_cert_frac": round(deb["frac_adjacent_certified"], 4), "mean_rank_width": round(deb["mean_rank_width"], 1)},
    ]).to_csv(f"{OUTDIR}/aime_board.csv", index=False)
    print(f"AIME board ({M} models x {n} problems): edge density {raw['edge_density']:.3f} (raw) -> "
          f"{base['edge_density']:.3f} (+u^+) -> {deb['edge_density']:.3f} (+contam debit, c*={cstar:.3f}); "
          f"u^+ median {np.median(uvec):.3f}")
    print(f"saved -> {OUTDIR}/aime_fe.csv, aime_loo.csv, aime_board.csv")


if __name__ == "__main__":
    main()
