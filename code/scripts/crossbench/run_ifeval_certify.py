"""Certified IFEval instruction-following board: does the strong-oracle reasoning audit
(u^+) CHANGE the certified conclusions a naive leaderboard would make? A NON-CODE
weak-oracle-audit case.

Weak oracle Y_{m,i} = official format verifier says model m followed all instructions of
prompt i. u^+ (from run_ifeval_audit.py) = strong 72B judge's detected substance-FP among
weak-passed cells. The comparison is:
  - finite-sample RankSentry board + FDR deployment gate (naive, audit-blind), vs
  - + audit u^+ (debited floor)  -> certified partial order + gate change.

Writes outputs/ifeval_board.csv, outputs/ifeval_gate.csv, outputs/ifeval_scores.csv.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from ranksentry.data.loaders import DATA_STORE
from ranksentry.certify.selection import certified_gate
from ranksentry.data.schema import LeaderboardData
from ranksentry.pipeline import run_ranksentry

DS = DATA_STORE / "ifeval"
SCORED = DS / "scored"
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
ALPHA = 0.05


def main():
    models = sorted(p.stem for p in SCORED.glob("*.parquet"))
    if not models:
        print("no IFEval scored models yet"); return
    base = {m: pd.read_parquet(SCORED / f"{m}.parquet").set_index("key")["follow"] for m in models}
    keys = sorted(base[models[0]].index)
    Y = np.array([[int(base[m].get(k, 0)) for k in keys] for m in models])
    M, n = Y.shape
    lb = LeaderboardData(models, [str(k) for k in keys], Y,
                         model_meta=pd.DataFrame({"model": models}), name="ifeval")
    raw = Y.mean(1)

    # audit u^+
    ap = Path(f"{OUTDIR}/ifeval_audit.csv")
    if ap.exists():
        au = pd.read_csv(ap).set_index("model")
        uvec = np.array([float(au["u_plus_cp"].get(m, 0.0)) for m in models])
    else:
        uvec = np.zeros(M)
    U = np.broadcast_to(uvec[:, None], (M, n)).copy()

    sb = run_ranksentry(lb, alpha=ALPHA, contam_mode="none").summary()
    sc = run_ranksentry(lb, u=U, alpha=ALPHA, contam_mode="none").summary()
    pd.DataFrame([
        {"config": "finite-sample only", "edge_density": round(sb["edge_density"], 3),
         "adj_cert_frac": round(sb["frac_adjacent_certified"], 4), "mean_rank_width": round(sb["mean_rank_width"], 1)},
        {"config": "+ reasoning audit u^+", "edge_density": round(sc["edge_density"], 3),
         "adj_cert_frac": round(sc["frac_adjacent_certified"], 4), "mean_rank_width": round(sc["mean_rank_width"], 1)},
    ]).to_csv(f"{OUTDIR}/ifeval_board.csv", index=False)

    # FDR deployment gate: who is certifiably above a clean follow-rate bar tau?
    rows = []
    for tau in (0.30, 0.40, 0.50, 0.60):
        gn = certified_gate(lb, tau, alpha=0.10, contam_mode="none")
        gr = certified_gate(lb, tau, alpha=0.10, u=U, contam_mode="none")
        rows.append({"tau": tau, "naive_certified": int(gn.selected.sum()),
                     "ranksentry_certified": int(gr.selected.sum()),
                     "removed_by_audit": int(gn.selected.sum() - gr.selected.sum())})
    gate = pd.DataFrame(rows)
    gate.to_csv(f"{OUTDIR}/ifeval_gate.csv", index=False)

    sc_df = pd.DataFrame({"model": models, "raw_follow": raw.round(3),
                          "u_plus": uvec.round(3),
                          "debiased_floor": (raw * (1 - uvec)).round(3)}).sort_values(
        "raw_follow", ascending=False)
    sc_df.to_csv(f"{OUTDIR}/ifeval_scores.csv", index=False)

    print(f"IFEval board ({M} models x {n} prompts):")
    print(sc_df.to_string(index=False))
    print("\nboard:  edge density {:.3f} -> {:.3f} after audit".format(sb["edge_density"], sc["edge_density"]))
    print("\nFDR deployment gate (clean follow-rate bar tau, alpha=0.10):")
    print(gate.to_string(index=False))
    print(f"\nu^+ median = {np.median(uvec):.3f}; saved -> outputs/ifeval_board.csv, ifeval_gate.csv, ifeval_scores.csv")


if __name__ == "__main__":
    main()
