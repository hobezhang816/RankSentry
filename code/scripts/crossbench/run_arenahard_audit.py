"""Weak-oracle audit of the Arena-Hard LLM-judge board.

The board's weak oracle is the GPT-4-1106 judge (Y_{m,q}=1 iff it calls a model win vs
the fixed baseline). LLM judges are NOT one-sided: they have both false positives (call a
win when the answer is not better) and false negatives (miss a real win). A stratified
sample is therefore re-adjudicated with a PRESPECIFIED stronger open-model panel
(Qwen2.5-72B-Instruct-AWQ), position-averaged, and estimate, per model:

  u^+_m = Pr( panel: NOT a win | weak judge: win )    -- detected false positives
  v^+_m = Pr( panel: win       | weak judge: no win)  -- detected false negatives

with Clopper-Pearson upper bounds. The clean estimand is "win under the panel"
(panel-clean); u^+/v^+ are disagreement-based DETECTED rates (lower bounds on the true
rates only insofar as the panel is at least as reliable as the weak judge -- they are
recorded as detected, like SWE-ABS, with a sensitivity scale swept). u^+ debits the floor and
v^+ inflates the ceiling in RankCert (Eqs. 3-4), so the panel disagreement propagates
into the certified board.

Writes outputs/arena_audit.csv (per-model detected u^+/v^+ + CP bounds).
Env: RC_AUDIT_POS / RC_AUDIT_NEG per-model sample sizes; RC_JUDGE model path.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
DS = Path(os.environ.get("RANKCERT_DATA", str(Path.cwd() / "rankcert" / "data_store")))
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
JUDGE = os.environ.get("RC_JUDGE", str(DS / "models" / "Qwen2.5-72B-Instruct-AWQ"))
N_POS = int(os.environ.get("RC_AUDIT_POS", "16"))
N_NEG = int(os.environ.get("RC_AUDIT_NEG", "16"))
TP = int(os.environ.get("RC_TP", "2"))
SEED = 0

SYS = ("You are an impartial expert judge. You will see a user question and two "
       "assistant answers, A and B. Decide which answer is better on correctness, "
       "helpfulness, depth, and adherence to the request. Ignore length and style "
       "unless they affect quality. Respond with EXACTLY one verdict token on the last "
       "line: [[A>B]] if A is better, [[B>A]] if B is better, or [[A=B]] if they are "
       "roughly equal.")
TMpl = "<|User question|>\n{q}\n\n<|Assistant A|>\n{a}\n\n<|Assistant B|>\n{b}\n\nYour verdict:"


def _ans(conv):
    try:
        msgs = list(conv)
        return msgs[1]["content"] if len(msgs) > 1 else msgs[0]["content"]
    except Exception:
        return str(conv)


def _q(conv):
    try:
        return list(conv)[0]["content"]
    except Exception:
        return ""


def _parse(text):
    m = re.findall(r"\[\[([AB])([><=])([AB])\]\]", text or "")
    if not m:
        return 0  # unparseable -> treat as tie (no win), conservative for FP detection
    a, op, b = m[-1]
    if op == "=":
        return 0
    return 1 if (a == "A") == (op == ">") else -1   # +1 => A better, -1 => B better


def cp_upper(k, n, delta=0.05):
    if n == 0:
        return 1.0
    return 1.0 if k == n else float(beta.ppf(1 - delta, k + 1, n - k))


def main():
    from vllm import LLM, SamplingParams
    # --- data ---
    jt = pd.read_parquet(DS / "arena" / "arena_hard_judgments.parquet")
    jt["win"] = (jt["winner"] == "model_b").astype(int)
    rng = np.random.default_rng(SEED)
    # stratified sample of weak-positive and weak-negative cells per model
    jobs = []   # (model, qid, baseline_ans, model_ans, weak_label)
    for model, g in jt.groupby("model"):
        pos = g[g["win"] == 1]; neg = g[g["win"] == 0]
        for _, r in pos.sample(min(N_POS, len(pos)), random_state=int(rng.integers(1e9))).iterrows():
            jobs.append((model, r["question_id"], _q(r["conversation_a"]),
                         _ans(r["conversation_a"]), _ans(r["conversation_b"]), 1))
        for _, r in neg.sample(min(N_NEG, len(neg)), random_state=int(rng.integers(1e9))).iterrows():
            jobs.append((model, r["question_id"], _q(r["conversation_a"]),
                         _ans(r["conversation_a"]), _ans(r["conversation_b"]), 0))
    print(f"[audit] {len(jobs)} cells; re-judging position-averaged with {Path(JUDGE).name}")

    # --- build prompts (both orderings: baseline=A/model=B and model=A/baseline=B) ---
    llm = LLM(model=JUDGE, tensor_parallel_size=TP, gpu_memory_utilization=0.85,
              max_model_len=8192, quantization="awq_marlin", trust_remote_code=True,
              enforce_eager=True)
    tok = llm.get_tokenizer()

    def chat(q, A, B):
        msgs = [{"role": "system", "content": SYS},
                {"role": "user", "content": TMpl.format(q=q[:6000], a=A[:5000], b=B[:5000])}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    prompts, meta = [], []
    for (model, qid, q, base, mod, weak) in jobs:
        prompts.append(chat(q, base, mod)); meta.append((model, qid, weak, "base_first"))  # A=base,B=model
        prompts.append(chat(q, mod, base)); meta.append((model, qid, weak, "model_first")) # A=model,B=base
    sp = SamplingParams(temperature=0.0, max_tokens=512, seed=SEED)
    outs = llm.generate(prompts, sp)
    verdicts = [_parse(o.outputs[0].text) for o in outs]

    # --- position-average -> per-cell panel "model wins" ---
    cell = {}
    for (model, qid, weak, order), v in zip(meta, verdicts):
        # convert to "model-favoring" sign: base_first => B is model (+v means A=base better => model worse)
        s = (-v) if order == "base_first" else (v)   # +1 => model better
        cell.setdefault((model, qid, weak), []).append(s)
    rows_cell = []
    for (model, qid, weak), ss in cell.items():
        net = np.mean(ss)
        panel_win = 1 if net > 0 else 0   # strict: net-positive => model win; tie/neg => no win
        rows_cell.append({"model": model, "qid": qid, "weak_win": weak, "panel_win": panel_win})
    cdf = pd.DataFrame(rows_cell)

    # --- per-model detected u^+ (FP among weak wins) and v^+ (FN among weak no-wins) ---
    rows = []
    for model, g in cdf.groupby("model"):
        wp = g[g["weak_win"] == 1]; wn = g[g["weak_win"] == 0]
        fp_k = int((wp["panel_win"] == 0).sum()); fp_n = len(wp)
        fn_k = int((wn["panel_win"] == 1).sum()); fn_n = len(wn)
        rows.append({"model": model,
                     "n_pos_audited": fp_n, "detected_fp": round(fp_k / fp_n, 3) if fp_n else np.nan,
                     "u_plus_cp": round(cp_upper(fp_k, fp_n), 3),
                     "n_neg_audited": fn_n, "detected_fn": round(fn_k / fn_n, 3) if fn_n else np.nan,
                     "v_plus_cp": round(cp_upper(fn_k, fn_n), 3)})
    df = pd.DataFrame(rows).sort_values("detected_fp", ascending=False)
    out_csv = os.environ.get("RC_AUDIT_OUT", f"{OUTDIR}/arena_audit.csv")
    # also keep per-cell panel verdicts for inter-judge agreement analysis
    cdf.to_csv(out_csv.replace(".csv", "_cells.csv"), index=False)
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print(f"\nmedian detected FP={df['detected_fp'].median():.3f}  median detected FN={df['detected_fn'].median():.3f}")
    print(f"saved -> {OUTDIR}/arena_audit.csv")


if __name__ == "__main__":
    main()
