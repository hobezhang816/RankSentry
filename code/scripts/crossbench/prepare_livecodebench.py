"""Prepare LiveCodeBench stdin-type problems (atcoder/codeforces) with decoded tests.

Stdin problems read all input from stdin and write to stdout, so execution is a clean
subprocess-with-timeout + output comparison (no functional-call harness). Cached per
problem: id, contest_date, platform, difficulty, statement, starter_code, and the decoded
public+private test cases. Private tests are stored zlib+base64+JSON in the HF dataset.

Writes ranksentry/data_store/lcb/problems_stdin.parquet.
"""
from __future__ import annotations

import base64
import json
import os
import pickle
import zlib

import pandas as pd
from huggingface_hub import hf_hub_download

from ranksentry.data.loaders import DATA_STORE

os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
DS = DATA_STORE / "lcb"
DS.mkdir(parents=True, exist_ok=True)
SHARDS = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]


def _decode_private(s):
    """LiveCodeBench private (hidden) tests are base64(zlib(pickle(json_string))).
    Recover them robustly; fall back to other encodings."""
    if not s:
        return []
    raw = base64.b64decode(s.encode() if isinstance(s, str) else s)
    obj = None
    for dec in (lambda r: pickle.loads(zlib.decompress(r)),
                lambda r: zlib.decompress(r).decode(),
                lambda r: r.decode()):
        try:
            obj = dec(raw); break
        except Exception:
            continue
    if obj is None:
        return []
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except Exception:
            return []
    return obj if isinstance(obj, list) else []


def main():
    seen = {}
    for fn in SHARDS:
        try:
            p = hf_hub_download("livecodebench/code_generation_lite", fn, repo_type="dataset",
                                endpoint=os.environ["HF_ENDPOINT"])
        except Exception as e:
            print("skip", fn, str(e)[:60]); continue
        for line in open(p):
            r = json.loads(line)
            if r["platform"] not in ("atcoder", "codeforces"):
                continue
            qid = r["question_id"]
            if qid in seen:
                continue
            pub = json.loads(r["public_test_cases"]) if isinstance(r["public_test_cases"], str) else r["public_test_cases"]
            priv = _decode_private(r.get("private_test_cases", ""))
            tests = [{"input": t["input"], "output": t["output"]}
                     for t in (pub + priv) if t.get("testtype", "stdin") == "stdin"]
            if not tests:
                continue
            seen[qid] = {
                "qid": qid, "contest_date": r["contest_date"], "platform": r["platform"],
                "difficulty": r["difficulty"], "title": r.get("question_title", ""),
                "statement": r["question_content"], "starter_code": r.get("starter_code", ""),
                "n_tests": len(tests), "tests_json": json.dumps(tests)}
    df = pd.DataFrame(list(seen.values()))
    df["contest_date"] = pd.to_datetime(df["contest_date"])
    df = df.sort_values("contest_date").reset_index(drop=True)
    df.to_parquet(DS / "problems_stdin.parquet")
    print(f"cached {len(df)} stdin problems "
          f"({df['contest_date'].min().date()}..{df['contest_date'].max().date()})")
    print("by year:", df["contest_date"].dt.year.value_counts().sort_index().to_dict())
    print("by difficulty:", df["difficulty"].value_counts().to_dict())
    print("median tests/problem:", int(df["n_tests"].median()))
    print(f"saved -> {DS/'problems_stdin.parquet'}")


if __name__ == "__main__":
    main()
