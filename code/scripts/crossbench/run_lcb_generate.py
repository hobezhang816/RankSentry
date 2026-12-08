"""Generate LiveCodeBench stdin solutions for ONE model (vllm, greedy pass@1).

Run per-model so models can be parallelized across GPUs / run in background:
    CUDA_VISIBLE_DEVICES=3 python scripts/crossbench/run_lcb_generate.py <model_name>
where <model_name> is a key in ranksentry/data_store/lcb/model_roster.json.

Caches raw generations to ranksentry/data_store/lcb/gen/<model_name>.parquet (qid, completion)
so execution/analysis are reproducible without re-running inference.
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

from ranksentry.data.loaders import DATA_STORE

os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
DS = DATA_STORE / "lcb"
GEN = DS / "gen"
GEN.mkdir(parents=True, exist_ok=True)
MAXLEN = int(os.environ.get("RC_LCB_MAXLEN", "0"))   # 0 = all problems

PROMPT = (
    "You are an expert competitive programmer. Solve the following problem.\n"
    "Read the input from standard input (stdin) and write the answer to standard "
    "output (stdout). Output a single complete Python 3 program inside one ```python "
    "code block, with no explanation.\n\n"
    "### Problem ({platform}, {difficulty})\n{title}\n\n{statement}\n\n### Solution\n")


def main():
    name = sys.argv[1]
    roster = {m["name"]: m for m in json.load(open(DS / "model_roster.json"))}
    spec = roster[name]
    probs = pd.read_parquet(DS / "problems_stdin.parquet")
    if MAXLEN:
        probs = probs.head(MAXLEN)
    out_path = GEN / f"{name}.parquet"

    from vllm import LLM, SamplingParams
    model_path = spec.get("local") or spec["repo"]
    llm = LLM(model=model_path, tensor_parallel_size=spec.get("tp", 1),
              gpu_memory_utilization=0.85, max_model_len=8192,
              enforce_eager=True, trust_remote_code=True, download_dir=str(DS / "hfcache"))
    tok = llm.get_tokenizer()

    prompts = []
    for _, r in probs.iterrows():
        msg = [{"role": "user", "content": PROMPT.format(
            platform=r["platform"], difficulty=r["difficulty"], title=r["title"],
            statement=r["statement"][:7000])}]
        try:
            prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        except Exception:
            prompts.append(PROMPT.format(platform=r["platform"], difficulty=r["difficulty"],
                                         title=r["title"], statement=r["statement"][:7000]))
    sp = SamplingParams(temperature=0.0, max_tokens=2048, seed=0)
    outs = llm.generate(prompts, sp)
    rows = [{"qid": qid, "completion": o.outputs[0].text}
            for qid, o in zip(probs["qid"], outs)]
    pd.DataFrame(rows).to_parquet(out_path)
    print(f"[{name}] generated {len(rows)} solutions -> {out_path}")


if __name__ == "__main__":
    main()
