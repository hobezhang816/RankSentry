"""Expanded judge<->expert validation: run the open-weights judge on the agents the
SWE-ABS expert audit also covers, to maximize the overlap for cross-validation.

Of the 29 SWE-ABS-audited agents, 20 ship candidate patches. Those are judged with the
relaxed rubric (matching SWE-ABS's "resolves-the-issue" standard) and the per-agent
judged FP rate is compared to the SWE-ABS expert FP rate over the full overlap.

  RC_BUDGET=40 RC_TP=1 \
    RC_JUDGE_MODEL=<local model> python scripts/judge_audit/run_judge_swe_abs.py
Writes outputs/judge_audit_sweabs_relaxed.csv + outputs/judge_sweabs_validation.csv.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

from ranksentry.data import loaders
from ranksentry.audit.llm_judge import (LLMJudge, JUDGE_SYSTEM_RELAXED, build_prompt,
                                      fetch_patch, fetch_patches_for)

BUD = int(os.environ.get("RC_BUDGET", 40))
TP = int(os.environ.get("RC_TP", 1))
CHUNK = int(os.environ.get("RC_CHUNK", 240))
MODEL = os.environ["RC_JUDGE_MODEL"]
CACHE = loaders.DATA_STORE / "preds"
OUT = "outputs/judge_audit_sweabs_relaxed.csv"

os.makedirs("outputs", exist_ok=True)
lb = loaders.build_leaderboard("verified", min_resolved=5)
inst = loaders.load_instances("verified")
abs_df = loaders.load_swe_abs_audit()
mi = {m: i for i, m in enumerate(lb.models)}
audited = [m for m in lb.models if m in set(abs_df["model"])]

def first_res(m):
    a = mi[m]
    for j, iid in enumerate(lb.instance_ids):
        if lb.Y[a, j] == 1:
            return iid
    return None
with ThreadPoolExecutor(16) as ex:
    ships = dict(zip(audited, ex.map(
        lambda m: first_res(m) is not None and fetch_patch(m, "verified", first_res(m), CACHE) is not None,
        audited)))
agents = [m for m in audited if ships[m]]
print(f"[swe-abs val] judging {len(agents)} SWE-ABS agents that ship patches", flush=True)

rng = np.random.default_rng(0)
prompts, keep = [], []
for m in agents:
    a = mi[m]
    passing = [iid for j, iid in enumerate(lb.instance_ids) if lb.Y[a, j] == 1]
    chosen = rng.choice(passing, min(BUD, len(passing)), replace=False).tolist()
    patches = fetch_patches_for(m, "verified", chosen, CACHE)
    for iid in chosen:
        p = patches.get(iid)
        if p and iid in inst.index:
            prompts.append(build_prompt(inst.loc[iid].get("problem_statement", ""),
                                        inst.loc[iid].get("gold_patch", ""), p))
            keep.append((m, iid))
print(f"[swe-abs val] {len(prompts)} prompts; loading model ...", flush=True)

judge = LLMJudge(model=MODEL, tensor_parallel_size=TP, quantization="awq_marlin",
                 max_model_len=16384, gpu_mem_util=0.85, system_prompt=JUDGE_SYSTEM_RELAXED)
rows = []
for s in range(0, len(prompts), CHUNK):
    verds = judge.judge_batch(prompts[s:s + CHUNK])
    for (m, iid), v in zip(keep[s:s + CHUNK], verds):
        rows.append({"model": m, "instance_id": iid, "z": v["correct"],
                     "confidence": v["confidence"], "reason": v["reason"]})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"[swe-abs val] judged {len(rows)}/{len(prompts)}", flush=True)

adf = pd.DataFrame(rows)
jfp = adf.assign(fp=1 - adf["z"]).groupby("model")["fp"].mean()
am = abs_df.set_index("model")
sfp = (am["fp_count"] / am["n_resolved"])
both = [m for m in agents if m in sfp.index and m in jfp.index]
comp = pd.DataFrame({"swe_abs_fp": sfp.reindex(both).values,
                     "judge_fp": jfp.reindex(both).values}, index=both)
comp["abs_diff"] = (comp["judge_fp"] - comp["swe_abs_fp"]).abs()
comp.to_csv("outputs/judge_sweabs_validation.csv", index_label="model")
mad = comp["abs_diff"].mean()
rho = spearmanr(comp["swe_abs_fp"], comp["judge_fp"]).statistic
r = pearsonr(comp["swe_abs_fp"], comp["judge_fp"])[0]
print(f"\n[swe-abs val] overlap n={len(both)} | mean|dFP|={mad:.3f} | "
      f"Spearman={rho:+.3f} | Pearson={r:+.3f} | judge median {jfp.median():.3f} vs SWE-ABS {sfp.reindex(both).median():.3f}")
print(comp.round(3).to_string())
print(f"\nsaved -> {OUT}, outputs/judge_sweabs_validation.csv")
