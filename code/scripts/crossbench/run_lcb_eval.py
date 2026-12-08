"""Execute all cached LiveCodeBench generations -> per-(model,problem) pass@1 matrix.

Reads ranksentry/data_store/lcb/gen/<model>.parquet for every roster model, runs each
solution against its decoded tests (parallel, subprocess+timeout), and writes the long
outcome table outputs/lcb_outcomes.parquet (model, qid, passed). Execution is cached so
the contamination analysis never re-runs code.
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, "scripts")
from _lcb_exec import extract_code, passes

from ranksentry.data.loaders import DATA_STORE

DS = DATA_STORE / "lcb"
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
N_JOBS = int(os.environ.get("RC_JOBS", "32"))
TIMEOUT = float(os.environ.get("RC_LCB_TIMEOUT", "8"))


def _eval_cell(code, tests):
    return passes(code, tests, timeout=TIMEOUT, max_tests=20)


def main():
    probs = pd.read_parquet(DS / "problems_stdin.parquet").set_index("qid")
    tests_by_q = {q: json.loads(probs.loc[q, "tests_json"]) for q in probs.index}
    roster = [m["name"] for m in json.load(open(DS / "model_roster.json"))]

    rows = []
    for name in roster:
        gp = DS / "gen" / f"{name}.parquet"
        if not gp.exists():
            print(f"  [skip] no generations for {name}"); continue
        g = pd.read_parquet(gp)
        codes = [extract_code(c) for c in g["completion"]]
        qids = list(g["qid"])
        res = Parallel(n_jobs=N_JOBS)(
            delayed(_eval_cell)(c, tests_by_q[q]) for c, q in zip(codes, qids))
        for q, p in zip(qids, res):
            rows.append({"model": name, "qid": q, "passed": int(p)})
        pr = sum(res) / len(res) if res else 0.0
        print(f"  {name:34s} pass@1 = {pr:.3f}  (n={len(res)})", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(f"{OUTDIR}/lcb_outcomes.parquet")
    print(f"\nsaved {len(df)} (model,problem) outcomes -> {OUTDIR}/lcb_outcomes.parquet")


if __name__ == "__main__":
    main()
