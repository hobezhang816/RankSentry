"""Generate one model's responses to all IFEval prompts (instruction-following board).

Usage: CUDA_VISIBLE_DEVICES=k python scripts/crossbench/run_ifeval_generate.py <model_name>
where <model_name> is a key in ifeval/model_roster.json. Greedy decoding, long max_tokens
(IFEval prompts demand long structured answers). Caches to ifeval/gen/<model>.parquet.
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

from ranksentry.data.loaders import DATA_STORE

os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
os.environ.setdefault("VLLM_USE_MODELSCOPE", "False")
DS = DATA_STORE / "ifeval"
GEN = DS / "gen"; GEN.mkdir(parents=True, exist_ok=True)


def _resolve_local(repo):
    """Map a repo id to its local snapshot dir in the reasoning hfcache (offline)."""
    hc = DATA_STORE / "reasoning" / "hfcache"
    d = hc / ("models--" + repo.replace("/", "--"))
    snaps = sorted((d / "snapshots").glob("*")) if (d / "snapshots").exists() else []
    for s in snaps:
        if (s / "config.json").exists():
            return str(s)
    return repo  # fall back to repo id (online)


def main():
    name = sys.argv[1]
    roster = {m["name"]: m for m in json.load(open(DS / "model_roster.json"))}
    spec = roster[name]
    model_path = spec.get("local") or _resolve_local(spec["repo"])
    from vllm import LLM, SamplingParams
    llm = LLM(model=model_path, tensor_parallel_size=spec.get("tp", 1),
              gpu_memory_utilization=0.85, max_model_len=4096, enforce_eager=True,
              trust_remote_code=True)
    tok = llm.get_tokenizer()

    df = pd.read_parquet(DS / "ifeval.parquet")
    prompts = []
    for _, r in df.iterrows():
        msg = [{"role": "user", "content": str(r["prompt"])}]
        prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
    sp = SamplingParams(temperature=0.0, max_tokens=1536, seed=0)
    outs = llm.generate(prompts, sp)

    rows = []
    for (_, r), out in zip(df.iterrows(), outs):
        rows.append({"key": int(r["key"]), "prompt": str(r["prompt"]),
                     "instruction_id_list": list(r["instruction_id_list"]),
                     "kwargs": list(r["kwargs"]), "response": out.outputs[0].text})
    pd.DataFrame(rows).to_parquet(GEN / f"{name}.parquet")
    print(f"[ifeval/{name}] generated {len(rows)} responses", flush=True)


if __name__ == "__main__":
    main()
