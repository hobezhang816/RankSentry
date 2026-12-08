"""Offline (HuggingFace-free) loader for the SWE-bench-family leaderboards.

The canonical instance metadata lives on HuggingFace, but in restricted /
air-gapped environments HF may be unreachable while the public
``swe-bench/experiments`` GitHub repo is not. This module reconstructs a
:class:`LeaderboardData` from the experiments outcome files alone:

* **Instance universe.** Each ``results/results.json`` enumerates every instance
  it evaluated across its category lists (``no_generation``, ``generated``,
  ``resolved``, ...). The union over all submissions recovers the full instance
  set (500 for Verified, 300 for Lite) with no HF call.
* **Per-instance outcomes** ``Y_{m,i}``: ``results/results.json`` ``resolved`` for
  the verified/lite splits; ``per_instance_details.json`` (``{iid: {resolved}}``)
  for the bash-only split (mini-SWE-agent submissions).
* **Repo** is parsed from the instance id itself (``owner__name-<pr>``); the
  issue ``created_at`` is left unknown (NaT) -- it is only needed for the temporal
  contamination split, which Verified does not use (all instances predate every
  cutoff, so contamination is handled by the fixed-``c`` sensitivity sweep).

Outcome files are fetched/cached by :func:`fetch_experiments` (see
``scripts/fetch_data.py``) under ``$RANKSENTRY_DATA/experiments_lite``.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ranksentry.data.loaders import MODEL_META, _infer_model_meta, _canonical_benchmark
from ranksentry.data.schema import LeaderboardData

__all__ = [
    "OFFLINE_STORE",
    "repo_from_instance_id",
    "load_split_outcomes",
    "build_leaderboard_offline",
    "available_offline",
    "load_instances_parquet",
    "HF_MIRROR",
]

# HuggingFace endpoint; set HF_ENDPOINT to use a mirror when the hub is unreachable.
HF_MIRROR = os.environ.get("HF_ENDPOINT", "https://huggingface.co")

# dataset parquet on the hub mirror (instance metadata: gold patch, problem text, ...)
_HF_PARQUET = {
    "verified": "datasets/SWE-bench/SWE-bench_Verified/resolve/main/data/test-00000-of-00001.parquet",
    "lite": "datasets/SWE-bench/SWE-bench_Lite/resolve/main/data/test-00000-of-00001.parquet",
}

OFFLINE_STORE = Path(
    os.environ.get("RANKSENTRY_DATA", str(Path.cwd() / "ranksentry" / "data_store"))
) / "experiments_lite"

# experiments-repo split directory for each benchmark name exposed.
_SPLIT_DIR = {"verified": "verified", "lite": "lite", "bash_only": "bash-only"}

# results.json category keys whose union is the evaluated instance universe.
_UNIVERSE_KEYS = (
    "no_generation", "generated", "with_logs", "applied", "no_apply",
    "resolved", "install_fail", "reset_failed", "test_errored", "test_timeout",
)


def repo_from_instance_id(iid: str) -> str:
    """Recover ``owner/name`` from a SWE-bench instance id ``owner__name-<pr>``."""
    head = iid.rsplit("-", 1)[0]          # strip the trailing PR number
    if "__" in head:
        owner, name = head.split("__", 1)
        return f"{owner}/{name}"
    return head or "unknown"


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _len_or_count(val) -> int:
    if val is None:
        return 0
    if isinstance(val, (list, tuple)):
        return len(val)
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("["):
            try:
                return len(json.loads(s))
            except Exception:
                return s.count(",") + 1 if s != "[]" else 0
    return 0


def load_instances_parquet(benchmark: str = "verified", store: Path | None = None) -> pd.DataFrame:
    """Load full instance metadata (gold patch, problem statement, dates, ...) from
    the HuggingFace dataset parquet via ``$HF_ENDPOINT`` (default huggingface.co), with
    no ``datasets`` library. Cached under ``$RANKSENTRY_DATA/instances``.

    Returns a DataFrame indexed by ``instance_id`` with the same columns the rest of
    the pipeline expects from :func:`ranksentry.data.loaders.load_instances`.
    """
    import urllib.request

    store = Path(store or OFFLINE_STORE).parent          # .../data_store
    cache = store / "instances" / f"{benchmark}_hf.parquet"
    if not cache.exists():
        if benchmark not in _HF_PARQUET:
            raise ValueError(f"no parquet mapping for benchmark {benchmark!r}")
        url = f"{HF_MIRROR}/{_HF_PARQUET[benchmark]}"
        cache.parent.mkdir(parents=True, exist_ok=True)
        last = None
        for _ in range(4):
            try:
                data = urllib.request.urlopen(
                    urllib.request.Request(url, headers={"User-Agent": "ranksentry"}),
                    timeout=120).read()
                cache.write_bytes(data)
                break
            except Exception as e:  # noqa: BLE001
                last = e
        if not cache.exists():
            raise RuntimeError(f"could not fetch {url}: {last!r}")

    df = pd.read_parquet(cache)
    out = pd.DataFrame({
        "instance_id": df["instance_id"],
        "repo": df.get("repo", "unknown"),
        "created_at": df.get("created_at"),
        "version": df.get("version", "").astype(str),
        "fail_to_pass": df.get("FAIL_TO_PASS").map(_len_or_count) if "FAIL_TO_PASS" in df else 0,
        "gold_patch_len": df["patch"].fillna("").map(len),
        "gold_files": df["patch"].fillna("").str.count("diff --git"),
        "gold_patch": df["patch"].fillna("").str.slice(0, 30000),
        "problem_statement": df["problem_statement"].fillna("").str.slice(0, 6000),
        "benchmark": _canonical_benchmark(benchmark),
    }).set_index("instance_id")
    return out


def load_split_outcomes(split: str, store: Path | None = None) -> dict[str, dict]:
    """Return ``{submission: {"resolved": set, "universe": set}}`` for a split.

    Handles both file layouts: ``results/results.json`` (verified/lite) and
    ``per_instance_details.json`` (bash-only).
    """
    store = Path(store or OFFLINE_STORE)
    split_dir = store / "evaluation" / _SPLIT_DIR.get(split, split)
    out: dict[str, dict] = {}
    if not split_dir.exists():
        return out
    for sub in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        rj = sub / "results" / "results.json"
        pid = sub / "per_instance_details.json"
        if rj.exists():
            d = _read_json(rj)
            if not isinstance(d, dict):
                continue
            resolved = d.get("resolved", [])
            if isinstance(resolved, dict):
                resolved = list(resolved.keys())
            universe: set[str] = set()
            for k in _UNIVERSE_KEYS:
                v = d.get(k, [])
                if isinstance(v, dict):
                    v = list(v.keys())
                universe.update(v)
            out[sub.name] = {"resolved": set(resolved), "universe": universe}
        elif pid.exists():
            d = _read_json(pid)
            if not isinstance(d, dict):
                continue
            resolved = {iid for iid, rec in d.items()
                        if isinstance(rec, dict) and rec.get("resolved")}
            out[sub.name] = {"resolved": resolved, "universe": set(d.keys())}
    return out


def available_offline(benchmark: str, store: Path | None = None) -> bool:
    store = Path(store or OFFLINE_STORE)
    if benchmark == "verified":
        return (store / "evaluation" / "verified").exists()
    return (store / "evaluation" / _SPLIT_DIR.get(benchmark, benchmark)).exists()


def build_leaderboard_offline(
    benchmark: str = "verified",
    *,
    submissions: list[str] | None = None,
    min_resolved: int = 1,
    include_bash_only: bool = True,
    store: Path | None = None,
) -> LeaderboardData:
    """Build a :class:`LeaderboardData` from cached experiments outcomes (no HF).

    ``benchmark`` is ``"verified"`` or ``"lite"``. For Verified the bash-only
    (mini-SWE-agent) submissions are merged in, matching the public leaderboard
    and the original :func:`ranksentry.data.loaders.build_leaderboard`.
    """
    store = Path(store or OFFLINE_STORE)
    split = "verified" if benchmark == "verified" else benchmark
    outcomes = load_split_outcomes(split, store)
    if benchmark == "verified" and include_bash_only:
        outcomes.update(load_split_outcomes("bash_only", store))
    if not outcomes:
        raise RuntimeError(
            f"no cached experiments outcomes for {benchmark!r} under {store}. "
            f"Run scripts/fetch_data.py first."
        )

    if submissions is not None:
        keep = {name: v for name, v in outcomes.items()
                if any(s.lower() in name.lower() for s in submissions)}
        outcomes = keep or outcomes

    # Instance universe = union of every evaluated instance across submissions.
    universe: set[str] = set()
    for v in outcomes.values():
        universe.update(v["universe"])
    instance_ids = sorted(universe)
    id_pos = {iid: j for j, iid in enumerate(instance_ids)}
    n = len(instance_ids)

    models, rows, metas = [], [], []
    for name, v in outcomes.items():
        resolved_here = v["resolved"] & universe
        if len(resolved_here) < min_resolved:
            continue
        y = np.zeros(n, dtype=int)
        for iid in resolved_here:
            y[id_pos[iid]] = 1
        models.append(name)
        rows.append(y)
        metas.append({"model": name, **_infer_model_meta(name)})

    if not models:
        raise RuntimeError("no submissions passed the min_resolved filter")

    Y = np.vstack(rows)
    inst = pd.DataFrame({
        "instance_id": instance_ids,
        "repo": [repo_from_instance_id(i) for i in instance_ids],
        "created_at": pd.NaT,
        "benchmark": _canonical_benchmark(benchmark),
    }).set_index("instance_id")
    model_meta = pd.DataFrame(metas).set_index("model")
    return LeaderboardData(models, instance_ids, Y, instance_meta=inst,
                           model_meta=model_meta, name=_canonical_benchmark(benchmark))
