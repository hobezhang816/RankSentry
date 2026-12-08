"""Audit-budget sensitivity sweep: does the certified conclusion depend on HOW MANY audit
cells are drawn? Separates abstention / edge removal caused by a loose Clopper-Pearson
upper bound at small audit budget k from that caused by a genuinely unreliable oracle:
subsample the ALREADY-JUDGED audit cells at
k in {8,16,32,all}, recompute the familywise CP u^+ and the RankSentry board, and report how
edge density / gate / mean rank width move as k grows.

Uses the locally generated audit-cell CSVs for IFEval (genuine) and AIME (valid).
For each k: 200 resamples per model, median u^+ and resulting board metric.

Writes outputs/audit_budget_sweep.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import beta

from ranksentry.data.loaders import DATA_STORE
from ranksentry.data.schema import LeaderboardData
from ranksentry.pipeline import run_ranksentry

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
ALPHA = 0.05
N_RESAMPLE = 200
SEED = 0


def _cp_upper(k, n, delta):
    if n == 0:
        return 0.0
    return 1.0 if k >= n else float(beta.ppf(1 - delta, k + 1, n - k))


def _board_Y(kind):
    """Return (models, Y) for the weak-oracle board."""
    if kind == "ifeval":
        SCORED = DATA_STORE / "ifeval" / "scored"
        models = sorted(p.stem for p in SCORED.glob("*.parquet"))
        base = {m: pd.read_parquet(SCORED / f"{m}.parquet").set_index("key")["follow"] for m in models}
        keys = sorted(base[models[0]].index)
        Y = np.array([[int(base[m].get(k, 0)) for k in keys] for m in models])
        return models, Y
    if kind == "aime":
        GEN = DATA_STORE / "reasoning" / "gen"
        gens = sorted(GEN.glob("aime__*.parquet"))
        models = [g.name[len("aime__"):-len(".parquet")] for g in gens]
        base = {m: pd.read_parquet(GEN / f"aime__{m}.parquet").set_index("qid")["correct"] for m in models}
        qids = sorted(set.intersection(*[set(base[m].index) for m in models]))
        Y = np.array([[int(base[m].get(q, 0)) for q in qids] for m in models])
        return models, Y
    raise ValueError(kind)


def _edge_density(res):
    return res.summary()["edge_density"]


def sweep(kind, cells_csv, flag_col, ks):
    cells = pd.read_csv(cells_csv)
    cells["fp"] = 1 - cells[flag_col]
    models, Y = _board_Y(kind)
    M, n = Y.shape
    delta = ALPHA / M
    rng = np.random.default_rng(SEED)
    by_model = {m: cells[cells["model"] == m]["fp"].to_numpy() for m in models}
    rows = []
    for k in ks:
        dens, widths, ups = [], [], []
        reps = 1 if k == "all" else N_RESAMPLE
        for _ in range(reps):
            uvec = np.zeros(M)
            for i, m in enumerate(models):
                fps = by_model.get(m, np.array([]))
                if len(fps) == 0:
                    continue
                kk = len(fps) if k == "all" else min(k, len(fps))
                samp = fps if k == "all" else rng.choice(fps, kk, replace=False)
                uvec[i] = _cp_upper(int(samp.sum()), kk, delta)
            lb = LeaderboardData(models, [str(j) for j in range(n)], Y,
                                 model_meta=pd.DataFrame({"model": models}), name=kind)
            U = np.broadcast_to(uvec[:, None], (M, n)).copy()
            s = run_ranksentry(lb, u=U, alpha=ALPHA, contam_mode="none").summary()
            dens.append(s["edge_density"]); widths.append(s["mean_rank_width"]); ups.append(np.median(uvec))
        rows.append({"board": kind, "k": k, "median_u_plus": round(float(np.median(ups)), 3),
                     "edge_density": round(float(np.median(dens)), 3),
                     "mean_rank_width": round(float(np.median(widths)), 2),
                     "n_resamples": reps})
    return rows


def main():
    # finite-sample (no audit) baseline per board
    out = []
    for kind in ("ifeval", "aime"):
        models, Y = _board_Y(kind)
        lb = LeaderboardData(models, [str(j) for j in range(Y.shape[1])], Y,
                             model_meta=pd.DataFrame({"model": models}), name=kind)
        s0 = run_ranksentry(lb, alpha=ALPHA, contam_mode="none").summary()
        out.append({"board": kind, "k": "0 (no audit)", "median_u_plus": 0.0,
                    "edge_density": round(s0["edge_density"], 3),
                    "mean_rank_width": round(s0["mean_rank_width"], 2), "n_resamples": 1})
    out += sweep("ifeval", f"{OUTDIR}/ifeval_audit_cells.csv", "genuine", [8, 16, 32, "all"])
    out += sweep("aime", f"{OUTDIR}/aime_audit_cells.csv", "valid", [8, 16, 32, "all"])
    df = pd.DataFrame(out)
    df.to_csv(f"{OUTDIR}/audit_budget_sweep.csv", index=False)
    print(df.to_string(index=False))
    print(f"\nsaved -> {OUTDIR}/audit_budget_sweep.csv")


if __name__ == "__main__":
    main()
