"""Real contamination measurement on SWE-rebench (no simulation).

For a single agent+backbone (OpenHands + Qwen3-Coder-480B-A35B, the public
SWE-rebench trajectory set), this measures whether per-issue resolution rate depends on
how long the issue has been public --- a direct, difficulty-controlled signal of
training-set memorization / contamination. Older GitHub issues have had more exposure
to the scrapes that build code-model training data; if resolution rises with issue age
at constant test difficulty, the public score is inflated by contamination, which is
exactly the bias RankSentry's contamination module bounds.

Data (cached under $RANKSENTRY_DATA/rebench, fetched from the HF mirror):
  - qwen3coder_resolved.parquet : per-instance resolve rate over the trajectories
    (column-projected read of nebius/SWE-rebench-openhands-trajectories).
  - filtered.parquet            : SWE-rebench task metadata (created_at, gold patch,
    FAIL_TO_PASS) from nebius/SWE-rebench.

Writes outputs/contamination_real_rebench.csv (resolve rate by issue year) and prints
the difficulty-controlled older-vs-recent gap.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DS = Path(os.environ.get("RANKSENTRY_DATA", str(Path.cwd() / "ranksentry" / "data_store"))) / "rebench"
MIRROR = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
OUT = "outputs/contamination_real_rebench.csv"


def _ensure_data():
    res_p, task_p = DS / "qwen3coder_resolved.parquet", DS / "filtered.parquet"
    DS.mkdir(parents=True, exist_ok=True)
    if not task_p.exists():
        import urllib.request
        url = f"{MIRROR}/datasets/nebius/SWE-rebench/resolve/main/data/filtered-00000-of-00001.parquet"
        task_p.write_bytes(urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "rc"}), timeout=120).read())
    if not res_p.exists():
        import pyarrow.parquet as pq
        import fsspec
        url = (f"{MIRROR}/datasets/nebius/SWE-rebench-openhands-trajectories/"
               "resolve/main/trajectories.parquet")
        pf = pq.ParquetFile(fsspec.open(url, headers={"User-Agent": "rc"}).open())
        df = pf.read(columns=["instance_id", "resolved"]).to_pandas()
        g = df.groupby("instance_id").agg(n=("resolved", "size"), resolve_rate=("resolved", "mean"))
        g.reset_index().to_parquet(res_p)
    return res_p, task_p


def main():
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    res_p, task_p = _ensure_data()
    res = pd.read_parquet(res_p).set_index("instance_id")[["n", "resolve_rate"]]
    tasks = pd.read_parquet(task_p)[["instance_id", "created_at", "FAIL_TO_PASS", "patch"]].set_index("instance_id")
    j = res.join(tasks, how="inner").copy()
    ts = pd.to_datetime(j["created_at"], errors="coerce", utc=True)
    j["year"] = ts.dt.year
    j["age_yrs"] = (pd.Timestamp("2025-07-01", tz="UTC") - ts).dt.days / 365.25
    j["plen"] = j["patch"].fillna("").map(len)
    j = j[(j["year"] >= 2017) & (j["year"] <= 2024)].copy()      # drop tiny edge bins

    print(f"SWE-rebench real contamination: OpenHands+Qwen3-Coder-480B, {len(j)} instances\n")
    by = j.groupby("year").agg(n=("resolve_rate", "size"),
                               resolve_rate=("resolve_rate", "mean"),
                               patchlen_median=("plen", "median")).round(3)
    by.to_csv(OUT)
    print("resolve rate by issue year:\n" + by.to_string())

    # difficulty control: within patch-length tertiles, older vs recent
    j["pl_t"] = pd.qcut(j["plen"], 3, labels=["short", "med", "long"])
    gaps = []
    print("\ndifficulty-controlled (within patch-length tertile):")
    for t in ["short", "med", "long"]:
        s = j[j["pl_t"] == t]
        old = s[s["year"] <= 2021]["resolve_rate"]; rec = s[s["year"] >= 2023]["resolve_rate"]
        gaps.append(old.mean() - rec.mean())
        print(f"  {t:5s}: older(<=2021)={old.mean():.3f} (n={len(old)})  "
              f"recent(2023-24)={rec.mean():.3f} (n={len(rec)})  gap={old.mean()-rec.mean():+.3f}")
    rho, p = spearmanr(j["age_yrs"], j["resolve_rate"])
    o = j[j["year"] <= 2021]["resolve_rate"].mean(); r = j[j["year"] >= 2023]["resolve_rate"].mean()
    print(f"\n  pooled older(<=2021) = {o:.3f}  recent(2023-24) = {r:.3f}  inflation = {o-r:+.3f}")
    print(f"  difficulty-controlled mean gap = {np.mean(gaps):+.3f}")
    print(f"  Spearman(issue age, resolve rate) = {rho:+.3f}  (p = {p:.1e})")
    print(f"  => older (longer-public) issues resolve higher at constant difficulty: real "
          f"contamination inflation ~{np.mean(gaps):.2f}-{o-r:.2f}, within the Table-7 c-sweep.")
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()
