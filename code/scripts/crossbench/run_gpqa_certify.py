"""Certified GPQA-diamond multiple-choice board with option-shuffle robustness (u^+).

The weak oracle on a 4-option MCQ is Y = (model's chosen letter == gold letter) in the
PRIMARY option order. This oracle has a well-known false-positive mode: a model can land
on the correct letter by position bias or lucky guessing rather than by knowing the
answer. It is detected by re-presenting every question with a
DIFFERENT random option permutation (RC_SHUFFLE_SEED=1, generated to gpqa_s1__*.parquet)
and asking: among a model's primary-order CORRECT cells, what fraction FLIP to wrong when
the same question's options are shuffled? That flip fraction is a conservative lower bound
on non-robust (luck/position) correctness -> per-model detected FP -> u^+ (Clopper-Pearson
upper, familywise delta = 0.05/M) which debits the RankSentry floor.

Writes outputs/gpqa_robustness.csv (per-model raw acc, shuffled acc, flip rate, u^+) and
outputs/gpqa_board.csv (finite-sample vs + shuffle-audit u^+ certified board).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import beta

from ranksentry.data.loaders import DATA_STORE
from ranksentry.data.schema import LeaderboardData
from ranksentry.pipeline import run_ranksentry

DS = DATA_STORE / "reasoning"
GEN = DS / "gen"
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
ALPHA = 0.05


def _cp_upper(k, n, delta):
    if n == 0:
        return 0.0
    return 1.0 if k >= n else float(beta.ppf(1 - delta, k + 1, n - k))


def main():
    prim = sorted(GEN.glob("gpqa__*.parquet"))
    models = [g.name[len("gpqa__"):-len(".parquet")] for g in prim]
    M = len(models)
    if M == 0:
        print("no GPQA generations yet"); return
    delta = ALPHA / M

    # primary-order outcome matrix Y (models x questions)
    base = {m: pd.read_parquet(GEN / f"gpqa__{m}.parquet").set_index("qid")["correct"]
            for m in models}
    qids = sorted(base[models[0]].index)
    Y = np.array([[int(base[m].get(q, 0)) for q in qids] for m in models])

    # shuffle-order correctness (same qids, different option permutation)
    rows = []
    have_shuf = all((GEN / f"gpqa_s1__{m}.parquet").exists() for m in models)
    if have_shuf:
        shuf = {m: pd.read_parquet(GEN / f"gpqa_s1__{m}.parquet").set_index("qid")["correct"]
                for m in models}
    for i, m in enumerate(models):
        raw_acc = Y[i].mean()
        if have_shuf:
            sc = shuf[m]
            # among primary-CORRECT cells, fraction that flip to wrong under shuffle
            corr_q = [q for q in qids if base[m].get(q, 0) == 1]
            flips = sum(1 for q in corr_q if int(sc.get(q, 0)) == 0)
            n_corr = len(corr_q)
            flip_rate = flips / n_corr if n_corr else 0.0
            shuf_acc = float(sc.reindex(qids).fillna(0).mean())
            u = _cp_upper(flips, n_corr, delta)
        else:
            flips = n_corr = 0; flip_rate = shuf_acc = np.nan; u = 0.0
        rows.append({"model": m, "raw_acc": round(raw_acc, 3),
                     "shuffled_acc": round(shuf_acc, 3) if have_shuf else np.nan,
                     "n_correct": n_corr, "flips": flips,
                     "flip_rate": round(flip_rate, 3) if have_shuf else np.nan,
                     "u_plus_cp": round(u, 3)})
    rob = pd.DataFrame(rows)
    rob.to_csv(f"{OUTDIR}/gpqa_robustness.csv", index=False)

    # ---- certified board: finite-sample vs + shuffle-audit u^+ ----
    lb = LeaderboardData(models, [str(q) for q in qids], Y,
                         model_meta=pd.DataFrame({"model": models}), name="gpqa")
    uvec = rob.set_index("model").loc[models, "u_plus_cp"].to_numpy()
    n = len(qids)
    U = np.broadcast_to(uvec[:, None], (M, n)).copy()

    sb = run_ranksentry(lb, alpha=ALPHA, contam_mode="none").summary()
    sc = run_ranksentry(lb, u=U, alpha=ALPHA, contam_mode="none").summary()
    board = pd.DataFrame([
        {"config": "finite-sample only", "edge_density": round(sb["edge_density"], 3),
         "adj_cert_frac": round(sb["frac_adjacent_certified"], 4),
         "mean_rank_width": round(sb["mean_rank_width"], 1)},
        {"config": "+ shuffle-audit u^+", "edge_density": round(sc["edge_density"], 3),
         "adj_cert_frac": round(sc["frac_adjacent_certified"], 4),
         "mean_rank_width": round(sc["mean_rank_width"], 1)},
    ])
    board.to_csv(f"{OUTDIR}/gpqa_board.csv", index=False)

    print(f"GPQA-diamond board ({M} models x {n} questions); shuffle audit "
          f"{'PRESENT' if have_shuf else 'MISSING (u^+=0)'}:")
    print(rob.to_string(index=False))
    print("\n" + board.to_string(index=False))
    if have_shuf:
        print(f"\nmedian flip rate = {rob['flip_rate'].median():.3f}; "
              f"median u^+ (familywise CP, delta={delta:.4f}) = {rob['u_plus_cp'].median():.3f}")
    print(f"edge density {sb['edge_density']:.3f} -> {sc['edge_density']:.3f} after shuffle-audit debit")
    print(f"saved -> {OUTDIR}/gpqa_robustness.csv, {OUTDIR}/gpqa_board.csv")


if __name__ == "__main__":
    main()
