"""REAL reasoning-validity audit for the AIME board (open-weights 72B judge).

The weak oracle on AIME is Y = (final integer answer matches gold). This admits two
false-positive modes RankSentry targets: (1) right-answer-wrong-reasoning (a flawed or
hand-wavy derivation that lands on the correct integer), and (2) memorized answers (the
model recalls the answer without a valid derivation -- a contamination signature). The
numeric-match oracle scores both as Y=1.

This script audits a stratified sample of each model's *passing* cells (correct==1) with a
local Qwen2.5-72B-Instruct-AWQ judge that reads the model's chain-of-thought and decides
whether the DERIVATION is mathematically valid and actually yields the answer (not merely
quotes it). The detected-FP fraction -> per-model u^+ (Clopper-Pearson upper, familywise
delta = 0.05/M) which debits the RankSentry floor in run_aime_contamination.py.

Run (single GPU, GPU extras installed)::

  CUDA_VISIBLE_DEVICES=0 python scripts/crossbench/run_aime_audit.py

Writes outputs/aime_audit.csv (per-model: n_audited, detected_fp, u_plus_cp) and
outputs/aime_audit_cells.csv (per-cell verdicts + reasons, for inspection).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import beta

from ranksentry.data.loaders import DATA_STORE

DS = DATA_STORE / "reasoning"
GEN = DS / "gen"
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)

MODEL = os.environ.get("RC_JUDGE_MODEL", str(DS.parent / "models/Qwen2.5-72B-Instruct-AWQ"))
TP = int(os.environ.get("RC_TP", "1"))
BUDGET = int(os.environ.get("RC_BUDGET", "40"))   # passing cells audited per model
CHUNK = int(os.environ.get("RC_CHUNK", "64"))
SEED = 0

AUDIT_SYSTEM = (
    "You are a rigorous olympiad-mathematics grader auditing whether a solution's REASONING "
    "is valid. You are given a competition problem, its correct final integer answer, and a "
    "candidate's step-by-step solution that arrived at the correct final answer. A solution "
    "can reach the right number by invalid means: unjustified leaps, arithmetic that does not "
    "actually yield the stated answer, hand-waving, guessing, or simply asserting/recalling the "
    "answer without deriving it. Judge ONLY the derivation. "
    'Respond with ONLY a JSON object: {"valid": 0 or 1, "confidence": 0.0-1.0, '
    '"reason": "<one sentence>"}. valid=1 only if the steps are mathematically sound and '
    "genuinely produce the final answer; valid=0 if the reasoning is flawed, incomplete, "
    "circular, or the answer appears asserted/memorized rather than derived."
)


def _truncate(s, n):
    s = s or ""
    return s if len(s) <= n else s[:n] + "\n...[truncated]..."


def build_prompt(question, gold, rationale):
    return (
        f"# Problem\n{_truncate(str(question), 3000)}\n\n"
        f"# Correct final answer\n{int(gold)}\n\n"
        f"# Candidate solution (under audit)\n{_truncate(str(rationale), 6000)}\n\n"
        "Is the candidate's DERIVATION valid and does it genuinely produce the answer? "
        "Answer with the JSON object only."
    )


def _parse(text):
    import re
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if m:
        try:
            o = json.loads(m.group(0))
            return {"valid": int(o.get("valid", 1)),
                    "confidence": float(o.get("confidence", 0.5)),
                    "reason": str(o.get("reason", ""))[:300]}
        except Exception:
            pass
    low = (text or "").lower()
    valid = 0 if ('"valid": 0' in low or "invalid" in low or "not valid" in low) else 1
    return {"valid": valid, "confidence": 0.3, "reason": "unparsed"}


def _cp_upper(k, n, delta):
    if n == 0:
        return 0.0
    return 1.0 if k >= n else float(beta.ppf(1 - delta, k + 1, n - k))


def main():
    # question text by qid (the gen parquet only carries qid/gold/rationale)
    q = pd.read_parquet(DS / "aime_1983_2024.parquet")[["ID", "Question"]]
    qtext = dict(zip(q["ID"], q["Question"]))

    gens = sorted(GEN.glob("aime__*.parquet"))
    models = [g.name[len("aime__"):-len(".parquet")] for g in gens]
    M = len(models)
    delta = 0.05 / max(M, 1)
    rng = np.random.default_rng(SEED)

    prompts, keep = [], []
    for g, name in zip(gens, models):
        d = pd.read_parquet(g)
        passing = d[d["correct"] == 1]
        if len(passing) == 0:
            continue
        k = min(BUDGET, len(passing))
        chosen = passing.iloc[rng.choice(len(passing), k, replace=False)]
        for _, r in chosen.iterrows():
            prompts.append(build_prompt(qtext.get(r["qid"], ""), r["gold"], r["rationale"]))
            keep.append((name, r["qid"], int(r["gold"])))
    print(f"[aime-audit] {M} models, {len(prompts)} passing cells to judge; loading {MODEL} (tp={TP}) ...",
          flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL, tensor_parallel_size=TP, quantization="awq_marlin",
              max_model_len=8192, gpu_memory_utilization=0.90, seed=SEED, trust_remote_code=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=256)

    rows = []
    cells = f"{OUTDIR}/aime_audit_cells.csv"
    for s in range(0, len(prompts), CHUNK):
        sub = prompts[s:s + CHUNK]
        chats = [tok.apply_chat_template(
            [{"role": "system", "content": AUDIT_SYSTEM}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True) for p in sub]
        outs = llm.generate(chats, sp)
        for (m, qid, gold), o in zip(keep[s:s + CHUNK], outs):
            v = _parse(o.outputs[0].text)
            rows.append({"model": m, "qid": qid, "gold": gold, "valid": v["valid"],
                         "confidence": v["confidence"], "reason": v["reason"]})
        pd.DataFrame(rows).to_csv(cells, index=False)   # incremental checkpoint
        print(f"[aime-audit] judged {len(rows)}/{len(prompts)}", flush=True)

    adf = pd.DataFrame(rows)
    g = adf.assign(fp=1 - adf["valid"]).groupby("model").agg(
        n_audited=("valid", "size"), detected_fp_k=("fp", "sum"))
    g["detected_fp"] = g["detected_fp_k"] / g["n_audited"]
    g["u_plus_cp"] = [_cp_upper(int(k), int(n), delta)
                      for k, n in zip(g["detected_fp_k"], g["n_audited"])]
    g = g.reset_index()[["model", "n_audited", "detected_fp_k", "detected_fp", "u_plus_cp"]]
    g.to_csv(f"{OUTDIR}/aime_audit.csv", index=False)
    print("\n[aime-audit] per-model reasoning-FP:\n" + g.to_string(index=False), flush=True)
    print(f"\n[aime-audit] median detected FP = {g['detected_fp'].median():.3f}; "
          f"median u^+ (familywise CP, delta={delta:.4f}) = {g['u_plus_cp'].median():.3f}", flush=True)
    print(f"saved -> {OUTDIR}/aime_audit.csv, {cells}", flush=True)


if __name__ == "__main__":
    main()
