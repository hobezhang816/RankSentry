"""LCB contamination bridge: reconcile the SIGNIFICANT global fixed-effects stale coefficient
(+4.6pp) with the per-model debit used in the board (most per-model point gaps are ~0 or
negative, board uses per-model upper-CI c^+). The global FE is the *evidence*
contamination exists (within-problem, within-model); the RankSentry debit is a
*conservative upper bound* applied per model. This script shows four
debit constructions side by side on the SAME board:
  (1) no debit  (2) global-FE debit (uniform pp on every model's stale cells)
  (3) per-model point gap debit (max(0,gap))  (4) per-model upper-CI debit c^+ (the board's).
plus a placebo (shuffled-cutoff) debit that should be ~inert.

Writes outputs/lcb_bridge.csv.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from ranksentry.data.loaders import DATA_STORE
from ranksentry.data.schema import LeaderboardData
from ranksentry.pipeline import run_ranksentry

DS = DATA_STORE / "lcb"
OUTDIR = "outputs"
BUFFER_DAYS = 90


def main():
    out = pd.read_parquet(f"{OUTDIR}/lcb_outcomes.parquet")
    probs = pd.read_parquet(DS / "problems_stdin.parquet").set_index("qid")
    roster = {m["name"]: m for m in json.load(open(DS / "model_roster.json"))}
    models = sorted(out["model"].unique())

    # board Y (models x problems with full coverage)
    qids = list(probs.index); qidx = {q: j for j, q in enumerate(qids)}
    Y = np.full((len(models), len(qids)), np.nan)
    for m, q, p in zip(out["model"], out["qid"], out["passed"]):
        if q in qidx:
            Y[models.index(m), qidx[q]] = p
    keep = ~np.isnan(Y).any(axis=0)
    Yk = Y[:, keep].astype(int); qk = [q for q, k in zip(qids, keep) if k]
    dates = pd.to_datetime(probs.loc[qk, "contest_date"]).values
    im = pd.DataFrame({"instance_id": qk, "created_at": probs.loc[qk, "contest_date"].values,
                       "benchmark": "lcb"})
    lb = LeaderboardData(models, qk, Yk, instance_meta=im,
                         model_meta=pd.DataFrame({"model": models}), name="lcb")

    cont = pd.read_csv(f"{OUTDIR}/lcb_contamination.csv").set_index("model")
    fe = pd.read_csv(f"{OUTDIR}/lcb_fe.csv")
    global_fe = float(fe[fe["spec"].str.contains("buffer=90")]["stale_coef"].iloc[0])

    def stale_mask(m):
        cutoff = pd.Timestamp(roster[m]["cutoff"] + "-01").to_datetime64()
        return dates <= cutoff

    def board_with(debit_fn, tag):
        C = np.zeros(Yk.shape)
        for i, m in enumerate(models):
            C[i, stale_mask(m)] = debit_fn(m)
        mode = "none" if tag == "no debit" else "subtract"
        s = run_ranksentry(lb, c=(None if tag == "no debit" else C), alpha=0.05,
                         contam_mode=mode).summary()
        return {"debit": tag, "edge_density": round(s["edge_density"], 3),
                "mean_rank_width": round(s["mean_rank_width"], 1)}

    rng = np.random.default_rng(0)
    perm = list(rng.permutation(models))
    placebo_cut = {m: roster[perm[i]]["cutoff"] for i, m in enumerate(models)}

    def stale_mask_placebo(m):
        cutoff = pd.Timestamp(placebo_cut[m] + "-01").to_datetime64()
        return dates <= cutoff

    rows = [
        board_with(lambda m: 0.0, "no debit"),
        board_with(lambda m: max(0.0, global_fe), "global-FE debit (+4.6pp all)"),
        board_with(lambda m: max(0.0, float(cont.loc[m, "stale_minus_fresh"])
                                  if not pd.isna(cont.loc[m, "stale_minus_fresh"]) else 0.0),
                   "per-model point gap"),
        board_with(lambda m: float(cont.loc[m, "c_plus"]), "per-model upper-CI c^+ (board)"),
    ]
    # placebo upper-CI debit
    C = np.zeros(Yk.shape)
    for i, m in enumerate(models):
        C[i, stale_mask_placebo(m)] = float(cont.loc[m, "c_plus"])
    sp = run_ranksentry(lb, c=C, alpha=0.05, contam_mode="subtract").summary()
    rows.append({"debit": "real c^+ on shuffled cutoffs (placebo)",
                 "edge_density": round(sp["edge_density"], 3),
                 "mean_rank_width": round(sp["mean_rank_width"], 1)})

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/lcb_bridge.csv", index=False)
    print(f"global FE stale coef (buffer 90d) = {global_fe:+.4f}")
    print(df.to_string(index=False))
    print(f"\nsaved -> {OUTDIR}/lcb_bridge.csv")


if __name__ == "__main__":
    main()
