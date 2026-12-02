"""Fetch + cache real SWE-bench-family data with no HuggingFace dependency.

Everything RankCert's real-data experiments need is public on GitHub:

* per-instance outcomes ``Y_{m,i}`` from ``swe-bench/experiments``
  (``evaluation/<split>/<sub>/results/results.json`` for verified/lite;
  ``per_instance_details.json`` for the bash-only mini-SWE-agent split);
* the SWE-ABS expert adversarial audit (``OpenAgentEval/SWE-ABS``).

This script downloads only those small JSON files (a few MB total) via raw
GitHub URLs (Python standard library only) and caches them under ``$RANKCERT_DATA``
(default: ``./rankcert/data_store`` relative to the working directory).

``swe-bench/experiments`` keeps changing (new submissions, new file layouts). To
reproduce the paper's boards exactly, pin the repository revision with
``RANKCERT_EXP_REV=<commit sha>``; the default is the moving ``main`` branch. HuggingFace is *not* contacted: the instance universe
is reconstructed from the experiments outcome files and the repo is parsed from
each instance id (see ``rankcert.data.offline``).

Usage::

    python scripts/fetch_data.py                    # run from code/ after `pip install -e .`
    RANKCERT_EXP_REV=<sha> python scripts/fetch_data.py
    python scripts/fetch_data.py verified lite      # build + summarize
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA_STORE = Path(os.environ.get("RANKCERT_DATA", str(Path.cwd() / "rankcert" / "data_store")))
EXP_STORE = DATA_STORE / "experiments_lite"
REV = os.environ.get("RANKCERT_EXP_REV", "main")   # pin a commit for exact reproduction
RAW = f"https://raw.githubusercontent.com/swe-bench/experiments/{REV}"
API = "https://api.github.com/repos/swe-bench/experiments/contents"
SPLITS = ("verified", "lite", "bash-only")


def _get(url: str, accept: str | None = None, timeout: int = 25) -> bytes:
    headers = {"User-Agent": "rankcert-fetch"}
    if accept:
        headers["Accept"] = accept
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout).read()


def list_submissions(split: str) -> list[str]:
    data = json.loads(_get(f"{API}/evaluation/{split}?ref={REV}", accept="application/vnd.github+json"))
    return [x["name"] for x in data if x["type"] == "dir"]


def _fetch_one(split: str, sub: str) -> str:
    # verified/lite -> results/results.json ; bash-only -> per_instance_details.json
    rel = "per_instance_details.json" if split == "bash-only" else "results/results.json"
    dest = EXP_STORE / "evaluation" / split / sub / rel
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    try:
        data = _get(f"{RAW}/evaluation/{split}/{sub}/{rel}")
        json.loads(data)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"FAIL:{type(e).__name__}"


def fetch_experiments() -> dict[str, list[str]]:
    """Download + cache outcome files for all splits; return the submission manifest."""
    manifest: dict[str, list[str]] = {}
    for split in SPLITS:
        try:
            subs = list_submissions(split)
        except Exception as e:  # noqa: BLE001
            print(f"[fetch] {split}: could not list submissions ({type(e).__name__})")
            subs = []
        manifest[split] = subs
        jobs = [(split, s) for s in subs]
        ok = fail = 0
        with ThreadPoolExecutor(max_workers=16) as ex:
            for st in ex.map(lambda a: _fetch_one(*a), jobs):
                ok += st in ("ok", "cached")
                fail += st.startswith("FAIL")
        print(f"[fetch] {split}: {ok}/{len(subs)} cached  ({fail} unavailable)")
    EXP_STORE.mkdir(parents=True, exist_ok=True)
    (EXP_STORE / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def fetch_swe_abs() -> Path:
    """Download + cache the SWE-ABS expert adversarial audit JSON."""
    dest = DATA_STORE / "audit" / "swe_abs_data.json"
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[fetch] SWE-ABS: cached -> {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for br in ("main", "master"):
        try:
            data = _get(f"https://raw.githubusercontent.com/OpenAgentEval/SWE-ABS/{br}/docs/swe_abs_data.json")
            json.loads(data)
            dest.write_bytes(data)
            print(f"[fetch] SWE-ABS: {len(data)} bytes -> {dest}")
            return dest
        except Exception:  # noqa: BLE001
            continue
    print("[fetch] SWE-ABS: unavailable")
    return dest


def main(benchmarks=("verified", "lite")) -> None:
    print(f"[fetch] data store: {DATA_STORE}")
    fetch_experiments()
    fetch_swe_abs()

    # Build + summarize the offline leaderboards (no HuggingFace).
    from rankcert.data.offline import build_leaderboard_offline

    import pandas as pd
    for bench in benchmarks:
        print(f"\n=== building offline leaderboard: {bench} ===")
        lb = build_leaderboard_offline(bench, min_resolved=5)
        print(f"  leaderboard: M={lb.M} agents x n={lb.n} instances")
        with pd.option_context("display.max_rows", 12, "display.width", 160,
                               "display.max_colwidth", 48):
            print(lb.summary().head(10).to_string())


if __name__ == "__main__":
    main(tuple(a for a in sys.argv[1:] if not a.startswith("-")) or ("verified", "lite"))
