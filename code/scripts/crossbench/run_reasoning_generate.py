"""Generate and score one model on AIME, GPQA Diamond or MMLU-Pro.

Usage:  CUDA_VISIBLE_DEVICES=k python scripts/crossbench/run_reasoning_generate.py <board> <model_name>
  board in {aime, gpqa, mmlupro}; model_name a key in reasoning/model_roster.json.

Chain-of-thought generation; keeps the full rationale (for the AIME reasoning-validity
audit), the extracted answer, and correctness. Caches to reasoning/gen/<board>__<model>.parquet.
"""
from __future__ import annotations

import argparse
import json
import os
import re

import pandas as pd

from ranksentry.data.loaders import DATA_STORE

os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
os.environ.setdefault("VLLM_USE_MODELSCOPE", "False")
DS = DATA_STORE / "reasoning"
GEN = DS / "gen"; GEN.mkdir(parents=True, exist_ok=True)
LETTERS = "ABCDEFGHIJ"

AIME_PROMPT = ("Solve this AIME problem. Think step by step, then give the final integer "
               "answer (0-999) on the last line as \\boxed{{answer}}.\n\n{q}")
MMLU_PROMPT = ("Answer the following multiple-choice question. Think step by step, then end "
               "with a line 'Answer: X' where X is the letter of the correct option.\n\n"
               "{q}\n\nOptions:\n{opts}")


def _aime_extract(text):
    m = re.findall(r"\\boxed\{\s*(-?\d+)", text or "")
    if m:
        try: return int(m[-1]) % 1000
        except Exception: return None
    m = re.findall(r"(?:answer|Answer)\D{0,8}(\d{1,3})\b", text or "")
    return int(m[-1]) if m else None


def _mc_extract(text, n):
    m = re.findall(r"[Aa]nswer\s*[:is]*\s*\(?([A-J])\)?", text or "")
    if m:
        i = LETTERS.index(m[-1])
        return i if i < n else None
    m = re.findall(r"\\boxed\{\s*([A-J])", text or "")
    return LETTERS.index(m[-1]) if m and LETTERS.index(m[-1]) < n else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", choices=("aime", "gpqa", "mmlupro"))
    parser.add_argument("model_name")
    args = parser.parse_args()
    board, name = args.board, args.model_name
    roster = {m["name"]: m for m in json.load(open(DS / "model_roster.json"))}
    spec = roster[name]
    from vllm import LLM, SamplingParams
    llm = LLM(model=spec.get("local") or spec["repo"], tensor_parallel_size=spec.get("tp", 1),
              gpu_memory_utilization=0.68, max_model_len=4096, enforce_eager=True,
              trust_remote_code=True, download_dir=str(DS / "hfcache"))
    tok = llm.get_tokenizer()

    maxn = int(os.environ.get("RC_MAXN", "0"))
    if board == "aime":
        df = pd.read_parquet(DS / "aime_1983_2024.parquet")
        if maxn: df = df.head(maxn)
        prompts, meta = [], []
        for _, r in df.iterrows():
            g = re.match(r"\s*0*(\d{1,3})", str(r["Answer"]))  # some answers are "080 or 081 (...)"
            if g is None:
                continue
            msg = [{"role": "user", "content": AIME_PROMPT.format(q=str(r["Question"])[:4000])}]
            prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
            meta.append((r["ID"], int(g.group(1)) % 1000, int(r["Year"])))
    elif board == "gpqa":
        import numpy as np
        df = pd.read_parquet(DS / "gpqa_diamond.parquet").reset_index(drop=True)
        if maxn: df = df.head(maxn)
        shuf = int(os.environ.get("RC_SHUFFLE_SEED", "0"))   # 0=primary order, 1=shuffled (robustness audit)
        prompts, meta = [], []
        for qid, r in df.iterrows():
            opts = [str(r["Correct Answer"]), str(r["Incorrect Answer 1"]),
                    str(r["Incorrect Answer 2"]), str(r["Incorrect Answer 3"])]
            perm = np.random.default_rng(1000 * shuf + qid).permutation(4)
            shown = [opts[i] for i in perm]
            gold = int(np.where(perm == 0)[0][0])   # position of the correct answer after shuffle
            ostr = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(shown))
            msg = [{"role": "user", "content": MMLU_PROMPT.format(q=str(r["Question"])[:3000], opts=ostr)}]
            prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
            meta.append((int(qid), gold, 4, str(r.get("High-level domain", "?"))))
    else:
        df = pd.read_parquet(DS / "mmlu_pro_subset.parquet")
        if maxn: df = df.head(maxn)
        prompts, meta = [], []
        for _, r in df.iterrows():
            opts = list(r["options"])
            ostr = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
            msg = [{"role": "user", "content": MMLU_PROMPT.format(q=str(r["question"])[:3000], opts=ostr)}]
            prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
            meta.append((int(r["question_id"]), int(r["answer_index"]), len(opts), r["category"]))

    sp = SamplingParams(temperature=0.0, max_tokens=3072, seed=0)
    outs = llm.generate(prompts, sp)
    rows = []
    for (info, out) in zip(meta, outs):
        text = out.outputs[0].text
        if board == "aime":
            qid, gold, year = info
            pred = _aime_extract(text)
            rows.append({"qid": qid, "year": year, "gold": gold, "pred": pred,
                         "correct": int(pred is not None and pred == gold), "rationale": text})
        else:
            qid, gold, n, cat = info
            pred = _mc_extract(text, n)
            rows.append({"qid": qid, "category": cat, "n_opts": n, "gold": gold, "pred": pred,
                         "correct": int(pred is not None and pred == gold), "rationale": text})
    out_df = pd.DataFrame(rows)
    # shuffled GPQA (RC_SHUFFLE_SEED!=0) goes to a distinct file so it never clobbers
    # the primary-order parquet (option-shuffle robustness audit, u^+).
    suf = ""
    if board == "gpqa":
        s = int(os.environ.get("RC_SHUFFLE_SEED", "0"))
        if s:
            suf = f"_s{s}"
    out_df.to_parquet(GEN / f"{board}{suf}__{name}.parquet")
    print(f"[{board}/{name}] acc = {out_df['correct'].mean():.3f}  (n={len(out_df)})", flush=True)


if __name__ == "__main__":
    main()
