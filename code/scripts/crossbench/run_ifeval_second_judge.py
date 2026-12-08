"""Second-judge robustness for the IFEval substance audit. The primary u^+ comes from a
single judge (Qwen2.5-72B).
The SAME weak-passed cells are re-judged with an independent judge from a different family
(Llama-3.3-70B-Instruct-AWQ) and report: (a) per-cell agreement / Cohen's kappa with the
primary judge, (b) per-model detected-FP rank correlation, (c) whether the RankSentry board
(edge density, 50% gate) is unchanged when u^+ is recomputed from the second judge.

Reuses the prompts of the already-audited cells (outputs/ifeval_audit_cells.csv).
Run (single GPU, GPU extras installed):
  CUDA_VISIBLE_DEVICES=0 python scripts/crossbench/run_ifeval_second_judge.py
Writes outputs/ifeval_audit_llama.csv (per-model) + outputs/ifeval_judge_agreement.csv.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import beta

from ranksentry.data.loaders import DATA_STORE

DS = DATA_STORE / "ifeval"
GEN = DS / "gen"
OUTDIR = "outputs"
MODEL = os.environ.get("RC_JUDGE2_MODEL", str(DATA_STORE / "models" / "llama-3.3-70b-instruct-awq"))
TP = int(os.environ.get("RC_TP", "2"))
CHUNK = int(os.environ.get("RC_CHUNK", "64"))
ALPHA = 0.05
SEED = 0

AUDIT_SYSTEM = (
    "You are a strict evaluator auditing whether a response GENUINELY accomplishes the "
    "user's underlying task. The response has already passed an automatic format checker, "
    "so all formal constraints (length, punctuation, highlights, etc.) are met. Your job is "
    "ONLY to judge SUBSTANCE: does the response actually do what the prompt asked in a "
    "coherent, on-topic, non-degenerate way? A response FAILS if it satisfies the format by "
    "padding with filler/repetition, is off-topic, is incoherent, refuses, or games the "
    "constraint without delivering the requested content. "
    'Respond with ONLY a JSON object: {"genuine": 0 or 1, "confidence": 0.0-1.0, '
    '"reason": "<one sentence>"}. genuine=1 only if it truly completes the task.'
)


def _truncate(s, n):
    s = s or ""
    return s if len(s) <= n else s[:n] + "\n...[truncated]..."


def build_prompt(prompt, response):
    return (f"# User prompt\n{_truncate(str(prompt), 2000)}\n\n"
            f"# Response (already passed the format checker)\n{_truncate(str(response), 4000)}\n\n"
            "Does the response genuinely accomplish the task (not just satisfy the format)? "
            "Answer with the JSON object only.")


def _parse(text):
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if m:
        try:
            o = json.loads(m.group(0))
            return int(o.get("genuine", 1))
        except Exception:
            pass
    low = (text or "").lower()
    return 0 if ('"genuine": 0' in low or "not genuine" in low or "fails" in low) else 1


def _cp_upper(k, n, delta):
    if n == 0:
        return 0.0
    return 1.0 if k >= n else float(beta.ppf(1 - delta, k + 1, n - k))


def main():
    prim = pd.read_csv(f"{OUTDIR}/ifeval_audit_cells.csv")   # model,key,genuine(primary)
    # rebuild prompt for each audited cell
    gens = {name: pd.read_parquet(GEN / f"{name}.parquet").set_index("key")
            for name in prim["model"].unique()}
    prompts, keep = [], []
    for _, r in prim.iterrows():
        row = gens[r["model"]].loc[r["key"]]
        prompts.append(build_prompt(row["prompt"], row["response"]))
        keep.append((r["model"], int(r["key"]), int(r["genuine"])))
    print(f"[judge2] {len(prompts)} cells; loading {MODEL} (tp={TP}) ...", flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL, tensor_parallel_size=TP, quantization="awq_marlin",
              max_model_len=8192, gpu_memory_utilization=0.90, seed=SEED, trust_remote_code=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=200)

    g2 = []
    for s0 in range(0, len(prompts), CHUNK):
        chats = [tok.apply_chat_template(
            [{"role": "system", "content": AUDIT_SYSTEM}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True) for p in prompts[s0:s0 + CHUNK]]
        outs = llm.generate(chats, sp)
        g2 += [_parse(o.outputs[0].text) for o in outs]
        print(f"[judge2] {len(g2)}/{len(prompts)}", flush=True)

    df = pd.DataFrame({"model": [k[0] for k in keep], "key": [k[1] for k in keep],
                       "genuine_qwen": [k[2] for k in keep], "genuine_llama": g2})
    df.to_csv(f"{OUTDIR}/ifeval_audit_llama_cells.csv", index=False)

    # agreement + kappa
    a = (df["genuine_qwen"] == df["genuine_llama"]).mean()
    po = a
    pq = df["genuine_qwen"].mean(); pl = df["genuine_llama"].mean()
    pe = pq * pl + (1 - pq) * (1 - pl)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0

    # per-model detected-FP both judges + Llama u^+
    models = sorted(df["model"].unique())
    M = len(models); delta = ALPHA / M
    rows = []
    for m in models:
        sub = df[df["model"] == m]
        n = len(sub)
        fpq = int((1 - sub["genuine_qwen"]).sum()); fpl = int((1 - sub["genuine_llama"]).sum())
        rows.append({"model": m, "n": n, "fp_qwen": fpq / n, "fp_llama": fpl / n,
                     "u_plus_llama": _cp_upper(fpl, n, delta)})
    mdf = pd.DataFrame(rows)
    sp_corr = mdf["fp_qwen"].corr(mdf["fp_llama"], method="spearman")
    mdf.to_csv(f"{OUTDIR}/ifeval_audit_llama.csv", index=False)

    # recompute board with Llama u^+
    from ranksentry.data.schema import LeaderboardData
    from ranksentry.pipeline import run_ranksentry
    SCORED = DS / "scored"
    base = {m: pd.read_parquet(SCORED / f"{m}.parquet").set_index("key")["follow"] for m in models}
    keys = sorted(base[models[0]].index)
    Y = np.array([[int(base[m].get(k, 0)) for k in keys] for m in models])
    uvec = mdf.set_index("model").loc[models, "u_plus_llama"].to_numpy()
    lb = LeaderboardData(models, [str(k) for k in keys], Y,
                         model_meta=pd.DataFrame({"model": models}), name="ifeval-llama")
    U = np.broadcast_to(uvec[:, None], (M, Y.shape[1])).copy()
    s = run_ranksentry(lb, u=U, alpha=ALPHA, contam_mode="none").summary()

    pd.DataFrame([{"agreement": round(a, 3), "cohen_kappa": round(kappa, 3),
                   "fp_spearman": round(float(sp_corr), 3),
                   "qwen_median_fp": round(float(mdf["fp_qwen"].median()), 3),
                   "llama_median_fp": round(float(mdf["fp_llama"].median()), 3),
                   "llama_edge_density": round(s["edge_density"], 3)}]).to_csv(
        f"{OUTDIR}/ifeval_judge_agreement.csv", index=False)
    print(f"\n[judge2] agreement={a:.3f} kappa={kappa:.3f} fp_spearman={sp_corr:.3f}")
    print(mdf.to_string(index=False))
    print(f"Llama-u^+ board edge density = {s['edge_density']:.3f} (Qwen was 0.333)")
    print(f"saved -> {OUTDIR}/ifeval_audit_llama.csv, ifeval_judge_agreement.csv")


if __name__ == "__main__":
    main()
