"""Fetch + cache real SWE-bench-family data with no HuggingFace dependency.

Everything RankSentry's real-data experiments need is public on GitHub:

* per-instance outcomes ``Y_{m,i}`` from ``swe-bench/experiments``
  (``evaluation/<split>/<sub>/results/results.json`` for verified/lite;
  ``per_instance_details.json`` for the bash-only mini-SWE-agent split);
* the SWE-ABS expert adversarial audit (``OpenAgentEval/SWE-ABS``).

This script downloads only those small JSON files (a few MB total) via raw
GitHub URLs (Python standard library only) and caches them under ``$RANKSENTRY_DATA``
(default: ``./ranksentry/data_store`` relative to the working directory).

By default this fetches the snapshot matching the paper's Verified board and Lite
board dimensions. Set ``RANKSENTRY_EXP_REV`` to fetch a different revision and use a
separate ``RANKSENTRY_DATA`` cache. The instance universe is reconstructed from
the outcome files, with repository names parsed from the instance IDs.

Usage::

    python scripts/fetch_data.py                    # run from code/ after `pip install -e .`
    RANKSENTRY_EXP_REV=<sha> python scripts/fetch_data.py
    python scripts/fetch_data.py verified lite      # build + summarize
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import quote

DATA_STORE = Path(os.environ.get("RANKSENTRY_DATA", str(Path.cwd() / "ranksentry" / "data_store")))
EXP_STORE = DATA_STORE / "experiments_lite"
DEFAULT_REV = "7b0ed87e23b20f4250b17d4f69ef7fa008f1cca0"
SWE_ABS_REV = "d5336305efce0064854311cce86f71a46a1fc12b"
RAW = "https://raw.githubusercontent.com/swe-bench/experiments"
API = "https://api.github.com/repos/swe-bench/experiments"
SPLITS = ("verified", "lite", "bash-only")


def _get(url: str, accept: str | None = None, timeout: int = 25) -> bytes:
    headers = {"User-Agent": "ranksentry-fetch"}
    if accept:
        headers["Accept"] = accept
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as resp:
        return resp.read()


def _write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        stage.write_bytes(data)
        stage.replace(dest)
    finally:
        stage.unlink(missing_ok=True)


def _resolve_revision(ref: str) -> str:
    if re.fullmatch(r"[0-9a-f]{40}", ref):
        return ref
    return json.loads(_get(f"{API}/commits/{quote(ref, safe='')}"))["sha"]


def list_submissions(split: str, revision: str) -> list[str]:
    url = f"{API}/contents/evaluation/{split}?ref={revision}"
    try:
        data = json.loads(_get(url, accept="application/vnd.github+json"))
    except HTTPError as e:
        if split == "bash-only" and e.code == 404:
            return []  # merged into Verified in newer snapshots
        raise
    return [x["name"] for x in data if x["type"] == "dir"]


def _fetch_one(revision: str, split: str, sub: str) -> str:
    relative = f"evaluation/{split}/{sub}"
    choices = ("results/results.json", "per_instance_details.json")
    if split == "bash-only":
        choices = choices[::-1]
    for filename in choices:
        dest = EXP_STORE / relative / filename
        if dest.exists() and dest.stat().st_size > 0:
            return "cached"
        try:
            data = _get(f"{RAW}/{revision}/{quote(relative)}/{filename}")
        except HTTPError as e:
            if e.code == 404:
                continue
            raise
        json.loads(data)
        _write_bytes(dest, data)
        return "ok"
    return "missing"


def fetch_experiments(revision: str) -> dict[str, list[str]]:
    """Download + cache outcome files for all splits; return the submission manifest."""
    provenance = EXP_STORE / "source_revision.txt"
    EXP_STORE.mkdir(parents=True, exist_ok=True)
    if not provenance.exists() and (EXP_STORE / "evaluation").exists():
        raise RuntimeError(f"Existing outcomes under {EXP_STORE} have no revision record. "
                           "Set RANKSENTRY_DATA to a fresh directory for this fetch.")
    try:
        with provenance.open("x") as fh:
            fh.write(revision + "\n")
    except FileExistsError:
        if provenance.read_text().strip() != revision:
            raise RuntimeError(f"The outcomes under {EXP_STORE} belong to a different revision. "
                               "Set RANKSENTRY_DATA to a separate directory for this fetch.")

    print(f"[fetch] SWE-bench experiments revision: {revision}")
    manifest: dict[str, list[str]] = {}
    for split in SPLITS:
        subs = list_submissions(split, revision)
        manifest[split] = subs
        with ThreadPoolExecutor(max_workers=16) as ex:
            missing = sum(status == "missing"
                          for status in ex.map(lambda sub: _fetch_one(revision, split, sub), subs))
        print(f"[fetch] {split}: {len(subs) - missing}/{len(subs)} cached "
              f"({missing} without outcome files)")
    _write_bytes(EXP_STORE / "manifest.json", json.dumps(manifest, indent=2).encode())
    return manifest


def fetch_swe_abs() -> Path:
    """Download + cache the SWE-ABS expert adversarial audit JSON."""
    dest = DATA_STORE / "audit" / "swe_abs_data.json"
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[fetch] SWE-ABS: cached -> {dest}")
        return dest
    url = f"https://raw.githubusercontent.com/OpenAgentEval/SWE-ABS/{SWE_ABS_REV}/docs/swe_abs_data.json"
    data = _get(url)
    json.loads(data)
    _write_bytes(dest, data)
    print(f"[fetch] SWE-ABS: {len(data)} bytes -> {dest}")
    return dest


def main(benchmarks=("verified", "lite")) -> None:
    print(f"[fetch] data store: {DATA_STORE}")
    fetch_experiments(_resolve_revision(os.environ.get("RANKSENTRY_EXP_REV", DEFAULT_REV)))
    fetch_swe_abs()

    # Build + summarize the offline leaderboards (no HuggingFace).
    from ranksentry.data.offline import build_leaderboard_offline

    import pandas as pd
    for bench in benchmarks:
        print(f"\n=== building offline leaderboard: {bench} ===")
        lb = build_leaderboard_offline(bench, min_resolved=5)
        print(f"  leaderboard: M={lb.M} agents x n={lb.n} instances")
        with pd.option_context("display.max_rows", 12, "display.width", 160,
                               "display.max_colwidth", 48):
            print(lb.summary().head(10).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmarks", nargs="*", help="Boards to summarize: verified, lite.")
    args = parser.parse_args()
    if any(b not in ("verified", "lite") for b in args.benchmarks):
        parser.error("benchmarks must be verified or lite")
    main(tuple(args.benchmarks) or ("verified", "lite"))
