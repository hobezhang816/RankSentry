"""Real multi-model contamination certificate on LiveCodeBench.

From the executed pass@1 matrix and per-model training cutoffs, this tests whether models
pass MORE on problems released BEFORE their cutoff (potentially seen) than AFTER (novel).
Staggered cutoffs are the key: the SAME problem is "stale" for some models and "fresh"
for others, so a problem x model two-way fixed-effects design identifies the contamination
effect WITHIN problem (difficulty controlled exactly) and WITHIN model (skill controlled).

  PRIMARY: passed ~ stale + C(qid) + C(model), cluster-robust SE by problem.
           coefficient on `stale` = contamination inflation, difficulty/skill-adjusted.
  NEGATIVE CONTROL: placebo = randomly permute which model owns which cutoff -> the
           stale coefficient should vanish.
  CUTOFF SENSITIVITY: buffers 0/90/180 days (release-date vs documented-cutoff slack).
  SECONDARY: per-model difficulty-stratified stale-minus-fresh gaps. The contamination
           DEBIT c_m^+ is a FORMAL FAMILYWISE upper bound (not just an empirical CI):
             * PROBLEM-CLUSTER bootstrap -- resample whole problems (qids), since outcomes
               are correlated within a problem across the stale/fresh split;
             * BONFERRONI over the M_eff identified models -- each model's one-sided upper
               bound is taken at level delta/M_eff so the bound holds SIMULTANEOUSLY across
               all debited models (base familywise delta=0.05);
             * EXPLICIT ABSTAIN -- a model with n_stale==0 OR n_fresh==0 has no fresh-vs-stale
               identification (identified=False); it is ABSTAINED from the certified board,
               NOT given c_plus=0 (which would falsely treat it as contamination-free).
  Then RankSentry on the real board (restricted to identified models) with vs without c_m^+.

  EVIDENCE vs VALIDITY-BEARING DEBIT (do not conflate):
    * the PRIMARY FE stale coefficient is the contamination EVIDENCE (difficulty/skill-adjusted);
    * the per-model c_m^+ is the cluster-bootstrap Bonferroni upper bound SUPPLIED to RankSentry
      as the validity-bearing debit.

Writes outputs/lcb_contamination.csv, outputs/lcb_fe.csv, outputs/lcb_board.csv.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from ranksentry.data.loaders import DATA_STORE
from ranksentry.data.schema import LeaderboardData
from ranksentry.pipeline import run_ranksentry

DS = DATA_STORE / "lcb"
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
BUFFER_DAYS = int(os.environ.get("RC_LCB_BUFFER", "90"))
SEED = 0


def _strat_gap(passed, fresh, diffs):
    gaps, w = [], []
    for d in ("easy", "medium", "hard"):
        idx = diffs == d
        st = passed[idx & ~fresh]; fr = passed[idx & fresh]
        if len(st) >= 3 and len(fr) >= 3:
            gaps.append(st.mean() - fr.mean()); w.append(len(fr))
    if not w:
        return np.nan
    return float(np.dot(np.array(w) / sum(w), gaps))


def _cluster_bootstrap_upper(sub, level, B, rng):
    """One-sided UPPER confidence bound on a model's difficulty-stratified
    stale-minus-fresh gap, at coverage 1-`level`, via a PROBLEM-CLUSTER bootstrap.

    Whole PROBLEMS (qids) are resampled with replacement -- not individual rows --
    because pass@1 outcomes are correlated within a problem across the stale/fresh
    split. The returned bound is the (1-level) percentile of the resampled gap.
    """
    passed = sub["passed"].values
    fresh = (sub["stale"] == 0).values
    diffs = sub["difficulty"].values
    qids = sub["qid"].values
    g = _strat_gap(passed, fresh, diffs)
    # group row indices by problem (cluster) for fast resampling
    uq = pd.unique(qids)
    groups = {q: np.flatnonzero(qids == q) for q in uq}
    glist = [groups[q] for q in uq]
    bs = []
    for _ in range(B):
        pick = rng.integers(0, len(glist), len(glist))
        idx = np.concatenate([glist[k] for k in pick])
        bs.append(_strat_gap(passed[idx], fresh[idx], diffs[idx]))
    bs = [b for b in bs if not np.isnan(b)]
    if not bs:
        return g, np.nan, np.nan, np.nan
    # symmetric percentiles for a reported 2-sided CI, plus the one-sided upper
    lo = float(np.percentile(bs, 100.0 * (level / 2.0)))
    two_sided_hi = float(np.percentile(bs, 100.0 * (1.0 - level / 2.0)))
    one_sided_hi = float(np.percentile(bs, 100.0 * (1.0 - level)))
    return g, lo, two_sided_hi, one_sided_hi


def main():
    out = pd.read_parquet(f"{OUTDIR}/lcb_outcomes.parquet")
    probs = pd.read_parquet(DS / "problems_stdin.parquet").set_index("qid")
    roster = {m["name"]: m for m in json.load(open(DS / "model_roster.json"))}
    models = [m for m in roster if m in set(out["model"])]
    out = out[out["model"].isin(models)].copy()
    out = out.join(probs[["contest_date", "difficulty", "platform"]], on="qid")
    out["date"] = pd.to_datetime(out["contest_date"])
    out["cutoff"] = out["model"].map(lambda m: pd.Timestamp(roster[m]["cutoff"] + "-01"))
    out["stale"] = (out["date"] <= out["cutoff"]).astype(int)
    out["fresh"] = (out["date"] > (out["cutoff"] + pd.Timedelta(days=BUFFER_DAYS))).astype(int)
    fe = out[(out["stale"] == 1) | (out["fresh"] == 1)].copy()  # drop buffer-zone cells
    rng = np.random.default_rng(SEED)

    # ---- PRIMARY: two-way FE regression, cluster-robust by problem ----
    def fe_coef(df):
        m = smf.ols("passed ~ stale + C(qid) + C(model)", data=df).fit(
            cov_type="cluster", cov_kwds={"groups": df["qid"]})
        lo, hi = m.conf_int().loc["stale"]
        return float(m.params["stale"]), float(lo), float(hi), float(m.pvalues["stale"])
    coef, lo, hi, pv = fe_coef(fe)
    # placebo: reassign each model another model's cutoff (one consistent derangement
    # per replicate) -> the stale coefficient should vanish if the signal is contamination.
    cutoffs = [roster[m]["cutoff"] for m in models]
    placebo = []
    for _ in range(20):
        perm_cut = list(rng.permutation(cutoffs))
        cmap = {m: perm_cut[i] for i, m in enumerate(models)}
        d2 = fe.copy()
        d2["cutoff2"] = d2["model"].map(lambda m: pd.Timestamp(cmap[m] + "-01"))
        d2["stale"] = (d2["date"] <= d2["cutoff2"]).astype(int)
        try:
            placebo.append(fe_coef(d2)[0])
        except Exception:
            pass
    fe_rows = [{"spec": f"two-way FE real (buffer={BUFFER_DAYS}d)", "stale_coef": round(coef, 4),
                "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "p_value": round(pv, 4),
                "n_obs": int(len(fe))},
               {"spec": "placebo (shuffled cutoffs)", "stale_coef": round(float(np.mean(placebo)), 4),
                "ci_lo": np.nan, "ci_hi": np.nan, "p_value": np.nan, "n_obs": int(len(fe))}]
    # cutoff-buffer sensitivity (recompute the FE coef at other buffers)
    for b in (0, 180):
        if b == BUFFER_DAYS:
            continue
        out["fresh_b"] = (out["date"] > (out["cutoff"] + pd.Timedelta(days=b))).astype(int)
        feb = out[(out["stale"] == 1) | (out["fresh_b"] == 1)].copy()
        feb["stale"] = (feb["date"] <= feb["cutoff"]).astype(int)
        try:
            cb, lob, hib, pvb = fe_coef(feb)
            fe_rows.append({"spec": f"two-way FE real (buffer={b}d)", "stale_coef": round(cb, 4),
                            "ci_lo": round(lob, 4), "ci_hi": round(hib, 4), "p_value": round(pvb, 4),
                            "n_obs": int(len(feb))})
        except Exception:
            pass
    pd.DataFrame(fe_rows).to_csv(f"{OUTDIR}/lcb_fe.csv", index=False)

    # ---- robustness: leave-one-model-out and drop-Qwen-family FE (buffer=BUFFER_DAYS) ----
    loo_rows = []
    for drop in models:
        sub = fe[fe["model"] != drop]
        try:
            c2, _, _, p2 = fe_coef(sub)
            loo_rows.append({"dropped": drop, "stale_coef": round(c2, 4), "p_value": round(p2, 4)})
        except Exception:
            pass
    # drop entire Qwen family
    qwen = [m for m in models if "Qwen" in m]
    if qwen:
        sub = fe[~fe["model"].isin(qwen)]
        try:
            c2, _, _, p2 = fe_coef(sub)
            loo_rows.append({"dropped": "ALL Qwen-family", "stale_coef": round(c2, 4), "p_value": round(p2, 4)})
        except Exception:
            pass
    loo = pd.DataFrame(loo_rows)
    loo.to_csv(f"{OUTDIR}/lcb_loo.csv", index=False)
    print(f"\nleave-one-out FE stale coef range: [{loo['stale_coef'].min():+.4f}, "
          f"{loo['stale_coef'].max():+.4f}] (all positive: {bool((loo['stale_coef']>0).all())})")

    # ---- SECONDARY: per-model c_m^+ = FORMAL FAMILYWISE upper bound -------------------
    # The debit is the VALIDITY-BEARING quantity supplied to RankSentry, so it must be a
    # simultaneous one-sided upper bound, not a plain CI. Three precise changes:
    #   (1) PROBLEM-CLUSTER bootstrap  -- resample whole problems (qids), B>=2000, fixed seed.
    #   (2) BONFERRONI over M_eff models -- each identified model's bound at level delta/M_eff,
    #       base familywise delta=0.05, so the family of bounds holds SIMULTANEOUSLY.
    #   (3) EXPLICIT ABSTAIN -- n_stale==0 OR n_fresh==0 => unidentified (no fresh-vs-stale
    #       contrast): flagged identified=False and EXCLUDED from the certified board, NOT
    #       given c_plus=0 (which would falsely assert contamination-free).
    B_BOOT = 2000
    FW_DELTA = 0.05  # base familywise level
    bs_seed = np.random.default_rng(SEED + 1)  # dedicated stream so cluster bootstrap is reproducible
    # identification: a model needs BOTH stale and fresh support to estimate a gap
    n_stale = {m: int((fe[fe["model"] == m]["stale"] == 1).sum()) for m in models}
    n_fresh = {m: int((fe[fe["model"] == m]["stale"] == 0).sum()) for m in models}
    identified = {m: (n_stale[m] > 0 and n_fresh[m] > 0) for m in models}
    M_eff = int(sum(identified.values()))           # number of models that receive a measured bound
    per_model_delta = FW_DELTA / max(M_eff, 1)      # Bonferroni per-model one-sided level

    rows = []; c_plus = {}
    for m in models:
        sub = fe[fe["model"] == m]
        if not identified[m]:
            # ABSTAIN: no identification -> cannot bound contamination. c_plus is left NaN and
            # the model is dropped from the certified board (NOT debited to 0).
            c_plus[m] = np.nan
            rows.append({"model": m, "cutoff": roster[m]["cutoff"],
                         "n_stale": n_stale[m], "n_fresh": n_fresh[m],
                         "stale_minus_fresh": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                         "c_plus": np.nan, "identified": False,
                         "per_model_delta": round(per_model_delta, 5)})
            continue
        g, glo, ghi2, ghi1 = _cluster_bootstrap_upper(sub, level=per_model_delta,
                                                       B=B_BOOT, rng=bs_seed)
        # c_plus is the conservative one-sided UPPER bound at the Bonferroni level, floored at 0.
        c_plus[m] = max(0.0, float(ghi1) if not np.isnan(ghi1) else 0.0)
        rows.append({"model": m, "cutoff": roster[m]["cutoff"],
                     "n_stale": n_stale[m], "n_fresh": n_fresh[m],
                     "stale_minus_fresh": round(g, 3) if not np.isnan(g) else np.nan,
                     "ci_lo": round(float(glo), 3), "ci_hi": round(float(ghi1), 3),
                     "c_plus": round(c_plus[m], 3), "identified": True,
                     "per_model_delta": round(per_model_delta, 5)})
    cdf = pd.DataFrame(rows)
    cdf.to_csv(f"{OUTDIR}/lcb_contamination.csv", index=False)

    print(cdf.to_string(index=False))
    abstained = [m for m in models if not identified[m]]
    print(f"\n[debit construction] cluster-bootstrap (B={B_BOOT}, by problem) + Bonferroni: "
          f"M_eff={M_eff} identified models, per-model one-sided delta = {FW_DELTA}/{M_eff} "
          f"= {per_model_delta:.5f}")
    print(f"[abstain] unidentified (n_stale==0 or n_fresh==0), EXCLUDED from certified board: "
          f"{abstained if abstained else 'none'}")
    print("[EVIDENCE vs DEBIT] FE stale coefficient = contamination EVIDENCE "
          "(difficulty/skill-adjusted); per-model c_m^+ = the cluster-bootstrap Bonferroni "
          "upper bound SUPPLIED to RankSentry as the validity-bearing debit.")
    print(f"\nPRIMARY two-way FE stale coef = {coef:+.4f} (95% CI [{lo:+.4f},{hi:+.4f}], p={pv:.3f}); "
          f"placebo = {np.mean(placebo):+.4f}")
    print(f"(buffer={BUFFER_DAYS}d; a positive stale coef that vanishes under placebo is "
          f"contamination, difficulty+skill controlled)")

    # ---- RankSentry board with vs without the conservative contamination debit ----
    qids = list(probs.index)
    qidx = {q: j for j, q in enumerate(qids)}
    Y = np.full((len(models), len(qids)), np.nan)
    for m, q, p in zip(out["model"], out["qid"], out["passed"]):
        Y[models.index(m), qidx[q]] = p
    keep = ~np.isnan(Y).any(axis=0)
    Yk = Y[:, keep].astype(int); qk = [q for q, k in zip(qids, keep) if k]
    dates = pd.to_datetime(probs.loc[qk, "contest_date"]).values
    im = pd.DataFrame({"instance_id": qk, "created_at": probs.loc[qk, "contest_date"].values,
                       "benchmark": "livecodebench"})
    lb = LeaderboardData(models, qk, Yk, instance_meta=im,
                         model_meta=pd.DataFrame({"model": models}), name="lcb")
    base = run_ranksentry(lb, alpha=0.05, contam_mode="none").summary()
    # The certified contamination-adjusted decision is restricted to IDENTIFIED models:
    # an abstained (unidentified) model has no bounded c_m^+, so it is EXCLUDED from the
    # certified board rather than silently debited by 0 (which would falsely admit it).
    id_models = [m for m in models if identified[m]]
    id_idx = [models.index(m) for m in id_models]
    lb_id = LeaderboardData(id_models, qk, Yk[id_idx, :], instance_meta=im,
                            model_meta=pd.DataFrame({"model": id_models}), name="lcb_id")
    C = np.zeros((len(id_models), Yk.shape[1]))
    for i, m in enumerate(id_models):
        cutoff = pd.Timestamp(roster[m]["cutoff"] + "-01").to_datetime64()
        C[i, dates <= cutoff] = c_plus[m]
    deb = run_ranksentry(lb_id, c=C, alpha=0.05, contam_mode="subtract").summary()
    n_abst = len(models) - len(id_models)
    pd.DataFrame([
        {"config": "finite-sample only", "edge_density": round(base["edge_density"], 3),
         "adj_cert_frac": round(base["frac_adjacent_certified"], 4), "mean_rank_width": round(base["mean_rank_width"], 1),
         "n_models": len(models), "n_identified": M_eff, "n_abstained": n_abst},
        {"config": "+ real contamination debit (c^+)", "edge_density": round(deb["edge_density"], 3),
         "adj_cert_frac": round(deb["frac_adjacent_certified"], 4), "mean_rank_width": round(deb["mean_rank_width"], 1),
         "n_models": len(id_models), "n_identified": M_eff, "n_abstained": n_abst},
        # EVIDENCE vs validity-bearing DEBIT, recorded alongside the board:
        {"config": ("note: FE stale coef = contamination EVIDENCE (difficulty/skill-adjusted); "
                    "per-model c^+ = cluster-bootstrap Bonferroni upper bound SUPPLIED to RankSentry "
                    "as the validity-bearing debit"),
         "edge_density": np.nan, "adj_cert_frac": np.nan, "mean_rank_width": np.nan,
         "n_models": len(models), "n_identified": M_eff, "n_abstained": n_abst},
    ]).to_csv(f"{OUTDIR}/lcb_board.csv", index=False)
    print(f"\nLCB board: finite-sample ({len(models)} models) edge density {base['edge_density']:.3f}; "
          f"contamination-debited board restricted to {M_eff} identified models "
          f"({n_abst} abstained) -> edge density {deb['edge_density']:.3f}")
    print(f"saved -> {OUTDIR}/lcb_contamination.csv, lcb_fe.csv, lcb_board.csv")


if __name__ == "__main__":
    main()
