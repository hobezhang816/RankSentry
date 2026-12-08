"""IFEval strong-oracle reasoning audit (72B): the weak oracle (run_ifeval_score.py) only
checks FORM. A response can satisfy every formal constraint (>=300 words, no commas, 3
highlights) while being semantically empty -- filler, repetition, or not actually doing
the task the prompt asked. That is a weak-oracle false positive. Here a strong judge
(Qwen2.5-72B-Instruct) reads each prompt + the weak-PASSED response and decides whether the
response GENUINELY completes the underlying task (not just satisfies the format). The
detected-FP fraction per model -> u^+ (Clopper-Pearson upper, familywise delta=0.05/M),
which debits the RankSentry floor in run_ifeval_certify.py.

Run (single GPU, GPU extras installed):
  CUDA_VISIBLE_DEVICES=0 python scripts/crossbench/run_ifeval_audit.py
Writes ifeval/audit.csv (per-model u^+) + ifeval/audit_cells.csv.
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
SCORED = DS / "scored"
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
MODEL = os.environ.get("RC_JUDGE_MODEL", str(DATA_STORE / "models" / "Qwen2.5-72B-Instruct-AWQ"))
TP = int(os.environ.get("RC_TP", "1"))
BUDGET = int(os.environ.get("RC_BUDGET", "60"))   # weak-pass cells audited per model
CHUNK = int(os.environ.get("RC_CHUNK", "64"))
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
            return {"genuine": int(o.get("genuine", 1)),
                    "confidence": float(o.get("confidence", 0.5)),
                    "reason": str(o.get("reason", ""))[:300]}
        except Exception:
            pass
    low = (text or "").lower()
    g = 0 if ('"genuine": 0' in low or "not genuine" in low or "fails" in low) else 1
    return {"genuine": g, "confidence": 0.3, "reason": "unparsed"}


def _cp_upper(k, n, delta):
    if n == 0:
        return 0.0
    return 1.0 if k >= n else float(beta.ppf(1 - delta, k + 1, n - k))


def main():
    models = sorted(p.stem for p in SCORED.glob("*.parquet"))
    M = len(models)
    delta = 0.05 / max(M, 1)
    rng = np.random.default_rng(SEED)

    prompts, keep = [], []
    for name in models:
        g = pd.read_parquet(GEN / f"{name}.parquet").set_index("key")
        s = pd.read_parquet(SCORED / f"{name}.parquet")
        passed = s[s["follow"] == 1]["key"].tolist()   # only audit weak-PASSED cells
        if not passed:
            continue
        k = min(BUDGET, len(passed))
        chosen = rng.choice(passed, k, replace=False).tolist()
        for key in chosen:
            row = g.loc[key]
            prompts.append(build_prompt(row["prompt"], row["response"]))
            keep.append((name, int(key)))
    print(f"[ifeval-audit] {M} models, {len(prompts)} weak-pass cells; loading {MODEL} (tp={TP}) ...",
          flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL, tensor_parallel_size=TP, quantization="awq_marlin",
              max_model_len=8192, gpu_memory_utilization=0.90, seed=SEED, trust_remote_code=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=200)

    rows = []
    cells = f"{OUTDIR}/ifeval_audit_cells.csv"
    for s0 in range(0, len(prompts), CHUNK):
        sub = prompts[s0:s0 + CHUNK]
        chats = [tok.apply_chat_template(
            [{"role": "system", "content": AUDIT_SYSTEM}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True) for p in sub]
        outs = llm.generate(chats, sp)
        for (m, key), o in zip(keep[s0:s0 + CHUNK], outs):
            v = _parse(o.outputs[0].text)
            rows.append({"model": m, "key": key, "genuine": v["genuine"],
                         "confidence": v["confidence"], "reason": v["reason"]})
        pd.DataFrame(rows).to_csv(cells, index=False)
        print(f"[ifeval-audit] judged {len(rows)}/{len(prompts)}", flush=True)

    adf = pd.DataFrame(rows)
    g = adf.assign(fp=1 - adf["genuine"]).groupby("model").agg(
        n_audited=("genuine", "size"), detected_fp_k=("fp", "sum"))
    g["detected_fp"] = g["detected_fp_k"] / g["n_audited"]
    g["u_plus_cp"] = [_cp_upper(int(k), int(n), delta)
                      for k, n in zip(g["detected_fp_k"], g["n_audited"])]
    g = g.reset_index()[["model", "n_audited", "detected_fp_k", "detected_fp", "u_plus_cp"]]
    g.to_csv(f"{OUTDIR}/ifeval_audit.csv", index=False)
    print("\n[ifeval-audit] per-model substance-FP:\n" + g.to_string(index=False), flush=True)
    print(f"\n[ifeval-audit] median detected FP = {g['detected_fp'].median():.3f}; "
          f"median u^+ = {g['u_plus_cp'].median():.3f}; saved -> outputs/ifeval_audit.csv", flush=True)


if __name__ == "__main__":
    main()
