"""REAL LLM-judge weak-oracle audit on SWE-bench Verified (open-weights).

Fetches each agent's candidate patch from the public swe-bench-submissions S3 bucket
(``verified/<sub>/logs/<instance_id>/patch.diff``), pairs it with the issue text +
gold patch (from the HF dataset parquet via $HF_ENDPOINT -- no `datasets` lib), and judges *semantic* correctness with a local
Qwen2.5-Coder-32B-Instruct-AWQ on the GPUs. Writes per-(agent,instance) Z labels +
per-model false-positive rates -> outputs/judge_audit_verified{,_relaxed}.csv.

Run (ranksentry_gpu env)::

  RC_PROMPT=relaxed \
    ./ranksentry_gpu/bin/python scripts/judge_audit/run_judge_audit.py
"""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ranksentry.audit.llm_judge import (
    JUDGE_SYSTEM, JUDGE_SYSTEM_RELAXED, LLMJudge, build_prompt, fetch_patch,
    fetch_patches_for,
)
from ranksentry.data import loaders

BENCH = "verified"
SPLIT = "verified"
N_AGENTS = int(os.environ.get("RC_NAGENTS", 18))
BUDGET = int(os.environ.get("RC_BUDGET", 40))
MODEL = os.environ.get("RC_JUDGE_MODEL", "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ")
TP = int(os.environ.get("RC_TP", 4))
PROMPT = os.environ.get("RC_PROMPT", "strict")
SYSTEM = JUDGE_SYSTEM_RELAXED if PROMPT == "relaxed" else JUDGE_SYSTEM
CACHE = loaders.DATA_STORE / "preds"
OUT = f"outputs/judge_audit_verified{'_relaxed' if PROMPT == 'relaxed' else ''}.csv"


def main():
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    lb = loaders.build_leaderboard(BENCH, min_resolved=5)
    inst = loaders.load_instances(BENCH)        # HF parquet (gold patch + issue)
    raw = lb.raw_scores()
    mi = {m: i for i, m in enumerate(lb.models)}

    # one resolved instance per submission, to probe whether it ships patches
    def first_resolved(m):
        a = mi[m]
        for j, iid in enumerate(lb.instance_ids):
            if lb.Y[a, j] == 1:
                return iid
        return None

    print(f"[judge] probing S3 for patches across {lb.M} submissions ...", flush=True)
    probes = {m: first_resolved(m) for m in lb.models}
    with ThreadPoolExecutor(max_workers=24) as ex:
        has = dict(zip(lb.models,
                       ex.map(lambda m: (probes[m] is not None
                                         and fetch_patch(m, SPLIT, probes[m], CACHE) is not None),
                              lb.models)))
    with_patches = [m for m in lb.models if has[m]]
    print(f"[judge] {len(with_patches)} submissions ship patches", flush=True)

    # select agents spanning the score range (stratified by raw score)
    ordered = sorted(with_patches, key=lambda m: -raw[m])
    if len(ordered) > N_AGENTS:
        idxs = sorted(set(np.linspace(0, len(ordered) - 1, N_AGENTS).round().astype(int)))
        agents = [ordered[i] for i in idxs]
    else:
        agents = ordered
    print(f"[judge] auditing {len(agents)} agents:\n  " + "\n  ".join(agents), flush=True)

    # stratified sample of passing instances per agent, then fetch those patches
    rng = np.random.default_rng(0)
    prompts, keep = [], []
    for m in agents:
        a = mi[m]
        passing = [iid for j, iid in enumerate(lb.instance_ids) if lb.Y[a, j] == 1]
        k = min(BUDGET, len(passing))
        chosen = rng.choice(passing, k, replace=False).tolist() if k else []
        patches = fetch_patches_for(m, SPLIT, chosen, CACHE)
        for iid in chosen:
            patch = patches.get(iid)
            if not patch or iid not in inst.index:
                continue
            row = inst.loc[iid]
            prompts.append(build_prompt(row.get("problem_statement", ""),
                                        row.get("gold_patch", ""), patch))
            keep.append((m, iid))
    print(f"[judge] {len(prompts)} patches to judge; loading {MODEL} (tp={TP}) ...", flush=True)

    judge = LLMJudge(model=MODEL, tensor_parallel_size=TP, quantization="awq_marlin",
                     max_model_len=16384, gpu_mem_util=0.90, system_prompt=SYSTEM)
    verdicts = judge.judge_batch(prompts)

    rows = [{"model": m, "instance_id": iid, "z": v["correct"],
             "confidence": v["confidence"], "reason": v["reason"]}
            for (m, iid), v in zip(keep, verdicts)]
    adf = pd.DataFrame(rows)
    os.makedirs("outputs", exist_ok=True)
    adf.to_csv(OUT, index=False)

    fp = adf.assign(fp=1 - adf["z"]).groupby("model").agg(n=("z", "size"), fp=("fp", "sum"))
    fp["judge_fp_rate"] = fp["fp"] / fp["n"]
    print("\n[judge] per-model judged false-positive rate:\n" + fp.to_string(), flush=True)
    print(f"\n[judge] {PROMPT}: median FP = {fp['judge_fp_rate'].median():.3f}; saved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
