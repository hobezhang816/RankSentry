"""Cross-domain leaderboard #2: Arena-Hard (LLM-judge), a non-coding board with the
SAME weak-oracle structure as SWE-bench.

Here the "weak oracle" is the GPT-4-1106 judge: for each of 500 questions it decides
whether model m's answer beats a fixed baseline (gpt-4-0314). Y_{m,q}=1 iff the judge
calls a win (winner==model_b; ties/losses -> 0). The judge is incomplete in exactly the
RankCert sense: it can be FOOLED into a "win" by a more verbose / stylish but not better
answer (a one-sided false positive), and the prompts are public (contamination). So the
raw win-rate over-credits judge-gaming models, and a certified leaderboard should debit
the judge's detected false positives and abstain on distinctions it cannot support.

This script builds the base board (35 models x 500 questions) and runs the audit-free
RankCert picture vs the naive bootstrap. The weak-oracle AUDIT (re-judging with a
stronger panel on GPU) is run_arenahard_audit.py.

Data: cornfieldrm/arena-hard_judgments_gpt4-turbo_position-averaged_debugged (HF),
cached under $RANKCERT_DATA/arena. Writes outputs/arena_leaderboard.csv.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
from rankcert.data.schema import LeaderboardData
from rankcert.pipeline import naive_bootstrap_rank_ci, run_rankcert

DS = Path(os.environ.get("RANKCERT_DATA", str(Path.cwd() / "rankcert" / "data_store"))) / "arena"
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
REPO = "cornfieldrm/arena-hard_judgments_gpt4-turbo_position-averaged_debugged"
ALPHA = 0.05


def build_arena_leaderboard(min_q: int = 100) -> LeaderboardData:
    DS.mkdir(parents=True, exist_ok=True)
    cache = DS / "arena_hard_judgments.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
    else:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(REPO, "data/train-00000-of-00001.parquet", repo_type="dataset",
                            endpoint=os.environ["HF_ENDPOINT"])
        df = pd.read_parquet(p)
        df.to_parquet(cache)
    df = df.copy()
    df["win"] = (df["winner"] == "model_b").astype(int)   # model beats fixed baseline
    models = sorted(df["model"].unique())
    qids = sorted(df["question_id"].unique())
    qidx = {q: j for j, q in enumerate(qids)}
    midx = {m: i for i, m in enumerate(models)}
    Y = np.full((len(models), len(qids)), np.nan)
    for m, q, w in zip(df["model"], df["question_id"], df["win"]):
        Y[midx[m], qidx[q]] = w
    # keep only fully-judged questions (every model judged) for a clean rectangular board
    full = ~np.isnan(Y).any(axis=0)
    Y = Y[:, full].astype(int)
    qids = [q for q, k in zip(qids, full) if k]
    im = pd.DataFrame({"instance_id": qids, "benchmark": "arena-hard"})
    mm = pd.DataFrame({"model": models})
    lb = LeaderboardData(models, qids, Y, instance_meta=im, model_meta=mm, name="arena_hard")
    return lb


def main():
    lb = build_arena_leaderboard()
    M, n = lb.Y.shape
    raw = lb.Y.mean(axis=1)
    order = np.argsort(-raw)
    print(f"Arena-Hard board: {M} models x {n} questions (LLM-judge weak oracle)")
    print(f"  win-rate range {raw.min():.3f}..{raw.max():.3f}; top: {lb.models[order[0]]} ({raw[order[0]]:.3f})")

    boot = naive_bootstrap_rank_ci(lb, n_boot=2000, alpha=ALPHA)
    res = run_rankcert(lb, alpha=ALPHA, contam_mode="none")
    s = res.summary()
    t = res.cert.table.sort_values("point_rank").iloc[0]
    top1 = f"[{int(t['rank_min'])},{int(t['rank_max'])}]"
    row = {"benchmark": "Arena-Hard", "M": M, "n": n,
           "boot_rank_width": round(float(boot["boot_rank_width"].mean()), 1),
           "rankcert_rank_width": round(s["mean_rank_width"], 1),
           "rankcert_top1_set": top1,
           "adj_cert_frac": round(s["frac_adjacent_certified"], 4),
           "edge_density": round(s["edge_density"], 3)}
    pd.DataFrame([row]).to_csv(f"{OUTDIR}/arena_leaderboard.csv", index=False)
    print(f"  naive boot rank width {row['boot_rank_width']} vs RankCert {row['rankcert_rank_width']} "
          f"(#1 set {top1}); adjacent certifiable {row['adj_cert_frac']*100:.1f}%, edge density {row['edge_density']}")
    print(f"saved -> {OUTDIR}/arena_leaderboard.csv")


if __name__ == "__main__":
    main()
