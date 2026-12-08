"""Loaders for real SWE-bench-family data.

Two sources are combined into a :class:`LeaderboardData`:

* **Instance metadata** from the HuggingFace datasets (repo, created_at, version,
  FAIL_TO_PASS count, gold-patch length, problem statement).
* **Per-instance outcomes** Y_{m,i} from the ``swe-bench/experiments`` GitHub
  repo: ``evaluation/<split>/<submission>/results/results.json`` has the list of
  resolved instance ids, so Y_{m,i} = 1 iff i in that list.

Per-model metadata (scaffold, backend, release/training-cutoff dates) is curated
in :data:`MODEL_META` from public model cards / leaderboard provenance and used
for the contamination temporal split. Everything is cached under ``data_store``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ranksentry.data.schema import LeaderboardData

__all__ = [
    "HF_DATASETS",
    "MODEL_META",
    "load_instances",
    "clone_experiments",
    "load_experiment_outcomes",
    "build_leaderboard",
    "load_swe_abs_audit",
    "DATA_STORE",
]

def _default_data_store() -> Path:
    """Default cache location: ``$RANKSENTRY_DATA`` if set, else ``<root>/ranksentry/data_store``
    where <root> is the nearest ancestor holding a ``ranksentry/pyvenv.cfg``."""
    env = os.environ.get("RANKSENTRY_DATA")
    if env:
        return Path(env)
    # walk up from this file looking for a sibling ranksentry/pyvenv.cfg
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "ranksentry" / "pyvenv.cfg").exists():
            return parent / "ranksentry" / "data_store"
    return Path.cwd() / "ranksentry" / "data_store"


DATA_STORE = _default_data_store()

HF_DATASETS = {
    "verified": ("SWE-bench/SWE-bench_Verified", "test"),
    "lite": ("SWE-bench/SWE-bench_Lite", "test"),
    "live": ("SWE-bench-Live/SWE-bench-Live", "test"),
    "rebench": ("nebius/SWE-rebench", "test"),
}

# experiments-repo split directories (relative to repo root / evaluation/).
EXPERIMENTS_SPLIT = {"verified": "verified", "lite": "lite", "bash_only": "bash-only"}

# Curated backend release / training-cutoff dates (UTC) from public model cards.
# Used only for the temporal contamination split; unknown cutoff -> conservative.
MODEL_META = {
    # backend key (substring matched against submission name) : meta
    "claude-3-5-sonnet": dict(release="2024-10-22", cutoff="2024-04-30", open_weights=False),
    "claude-3-7-sonnet": dict(release="2025-02-24", cutoff="2024-11-30", open_weights=False),
    "claude-4-sonnet":   dict(release="2025-05-22", cutoff="2025-03-31", open_weights=False),
    "claude-sonnet-4":   dict(release="2025-05-22", cutoff="2025-03-31", open_weights=False),
    "claude-4-opus":     dict(release="2025-05-22", cutoff="2025-03-31", open_weights=False),
    "sonnet-4-5":        dict(release="2025-09-29", cutoff="2025-07-31", open_weights=False),
    "opus-4-5":          dict(release="2025-11-24", cutoff="2025-08-31", open_weights=False),
    "gpt-4o":            dict(release="2024-05-13", cutoff="2023-10-31", open_weights=False),
    "gpt-4.1":           dict(release="2025-04-14", cutoff="2024-06-30", open_weights=False),
    "gpt-5":             dict(release="2025-08-07", cutoff="2024-09-30", open_weights=False),
    "o3":                dict(release="2025-04-16", cutoff="2024-06-30", open_weights=False),
    "gemini-2.5-pro":    dict(release="2025-06-17", cutoff="2025-01-31", open_weights=False),
    "gemini-3":          dict(release="2025-11-18", cutoff="2025-01-31", open_weights=False),
    "deepseek":          dict(release="2025-01-10", cutoff="2024-07-31", open_weights=True),
    "qwen3-coder":       dict(release="2025-07-22", cutoff="2025-04-30", open_weights=True),
    "qwen":              dict(release="2025-07-22", cutoff="2025-04-30", open_weights=True),
    "devstral":          dict(release="2025-05-21", cutoff="2024-10-31", open_weights=True),
    "glm":               dict(release="2025-07-28", cutoff="2025-03-31", open_weights=True),
    "kimi":              dict(release="2025-07-11", cutoff="2025-03-31", open_weights=True),
    "llama":             dict(release="2024-12-06", cutoff="2023-12-31", open_weights=True),
}

_SCAFFOLDS = ["mini", "openhands", "agentless", "sweagent", "tools", "moatless",
              "autocoderover", "trae", "refact", "lingma", "marscode", "blackbox"]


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
        return len(s)
    return 0


def load_instances(benchmark: str, cache: bool = True) -> pd.DataFrame:
    """Load instance metadata for a benchmark from HuggingFace.

    Returns a DataFrame indexed by instance_id with columns: repo, created_at,
    version, fail_to_pass, gold_patch_len, gold_files, problem_statement.
    """
    cache_path = DATA_STORE / "instances" / f"{benchmark}_v2.parquet"
    if cache and cache_path.exists():
        return pd.read_parquet(cache_path).set_index("instance_id")

    try:
        from datasets import load_dataset
    except Exception:
        # no `datasets` lib -> read the dataset parquet from the HF mirror directly
        from ranksentry.data.offline import load_instances_parquet
        return load_instances_parquet(benchmark)

    hf_id, split = HF_DATASETS[benchmark]
    try:
        ds = load_dataset(hf_id, split=split)
    except Exception:
        from ranksentry.data.offline import load_instances_parquet
        return load_instances_parquet(benchmark)
    rows = []
    for ex in ds:
        patch = ex.get("patch", "") or ""
        rows.append({
            "instance_id": ex["instance_id"],
            "repo": ex.get("repo", "unknown"),
            "created_at": ex.get("created_at", None),
            "version": str(ex.get("version", "")),
            "fail_to_pass": _len_or_count(ex.get("FAIL_TO_PASS")),
            "gold_patch_len": len(patch),
            "gold_files": patch.count("diff --git"),
            "gold_patch": patch[:30000],
            "problem_statement": (ex.get("problem_statement", "") or "")[:6000],
            "benchmark": _canonical_benchmark(benchmark),
        })
    df = pd.DataFrame(rows)
    if cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path)
    return df.set_index("instance_id")


def _canonical_benchmark(benchmark: str) -> str:
    return {"verified": "swebench_verified", "lite": "swebench_lite",
            "live": "swebench_live", "rebench": "swerebench"}.get(benchmark, benchmark)


def clone_experiments(dest: Path | None = None) -> Path:
    """Shallow-clone swe-bench/experiments (json/yaml only after the repo slim)."""
    dest = Path(dest or (DATA_STORE / "experiments"))
    if (dest / "evaluation").exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/swe-bench/experiments",
         str(dest)],
        check=True, capture_output=True, text=True,
    )
    return dest


def load_experiment_outcomes(split: str, exp_path: Path | None = None) -> dict:
    """Return {submission_name: set(resolved_instance_ids)} for an experiments split."""
    exp_path = Path(exp_path or (DATA_STORE / "experiments"))
    split_dir = exp_path / "evaluation" / EXPERIMENTS_SPLIT.get(split, split)
    out = {}
    if not split_dir.exists():
        return out
    for sub in sorted(split_dir.iterdir()):
        rj = sub / "results" / "results.json"
        if not rj.exists():
            continue
        try:
            data = json.loads(rj.read_text())
        except Exception:
            continue
        resolved = data.get("resolved", [])
        if isinstance(resolved, dict):
            resolved = list(resolved.keys())
        out[sub.name] = set(resolved)
    return out


def load_swe_abs_audit(path: Path | None = None) -> pd.DataFrame:
    """Load the real SWE-ABS per-model adversarial audit (30 agents on Verified).

    Returns a DataFrame with columns including ``model`` (== experiments submission
    name / modelKey), ``orig``, ``sweAbs``, ``drop``, ``oldCount``, ``newCount``,
    ``oldRank``, ``newRank``, plus derived ``fp_count`` (resolved patches rejected
    by adversarial strengthening) and ``n_resolved``. The detected false-positive
    rate ``fp_count/n_resolved`` is a real, published lower bound on the
    weak-oracle FP rate among passing patches.
    """
    path = Path(path or (DATA_STORE / "audit" / "swe_abs_data.json"))
    d = json.loads(path.read_text())
    # the JSON has BOTH a human-readable "model" and the folder-name "modelKey";
    # keep the modelKey as the join key (matches experiments submission names).
    df = pd.DataFrame(d["data"]).rename(columns={"model": "model_name", "modelKey": "model"})
    df["fp_count"] = (df["oldCount"] - df["newCount"]).clip(lower=0)
    df["n_resolved"] = df["oldCount"]
    return df


def _infer_model_meta(submission: str) -> dict:
    """Infer scaffold / backend / dates from a submission folder name."""
    name = submission.lower()
    scaffold = next((s for s in _SCAFFOLDS if s in name), "other")
    meta = dict(scaffold=scaffold, backend="unknown",
                release_date=pd.NaT, cutoff_date=pd.NaT, open_weights=False)
    for key, m in MODEL_META.items():
        if key in name:
            meta["backend"] = key
            meta["release_date"] = pd.to_datetime(m["release"])
            meta["cutoff_date"] = pd.to_datetime(m["cutoff"])
            meta["open_weights"] = m["open_weights"]
            break
    return meta


def build_leaderboard(
    benchmark: str,
    submissions: list[str] | None = None,
    min_resolved: int = 1,
    exp_path: Path | None = None,
    allow_offline: bool = True,
) -> LeaderboardData:
    """Build a LeaderboardData for ``benchmark`` from real outcomes + metadata.

    ``submissions`` optionally restricts to a curated subset (substring match);
    otherwise all submissions in the split are used. ``min_resolved`` drops
    degenerate (near-zero) submissions.

    Uses a fetched SWE-bench snapshot when available. Pass ``exp_path`` or set
    ``allow_offline=False`` to use the experiments checkout and HuggingFace
    instance metadata. The snapshot loader reconstructs the instance universe
    and repo metadata from the cached outcome files.
    """
    from ranksentry.data.offline import available_offline, build_leaderboard_offline

    if allow_offline and exp_path is None and available_offline(benchmark):
        return build_leaderboard_offline(benchmark, submissions=submissions,
                                         min_resolved=min_resolved)

    try:
        return _build_leaderboard_hf(benchmark, submissions, min_resolved, exp_path)
    except Exception as e:  # noqa: BLE001  -- HF/network/datasets failure
        if not allow_offline:
            raise
        print(f"[loaders] HF path unavailable ({type(e).__name__}); using offline outcomes.")
        return build_leaderboard_offline(benchmark, submissions=submissions,
                                         min_resolved=min_resolved)


def _build_leaderboard_hf(
    benchmark: str,
    submissions: list[str] | None,
    min_resolved: int,
    exp_path: Path | None,
) -> LeaderboardData:
    split = "verified" if benchmark == "verified" else benchmark
    clone_experiments(exp_path)
    outcomes = load_experiment_outcomes(split, exp_path)
    # bash-only (mini-SWE-agent etc.) submissions are scored on Verified too
    if benchmark == "verified":
        outcomes.update(load_experiment_outcomes("bash_only", exp_path))
    if not outcomes:
        raise RuntimeError(f"no experiment outcomes found for split {split!r}")

    if submissions is not None:
        keep = {name: ids for name, ids in outcomes.items()
                if any(s.lower() in name.lower() for s in submissions)}
        outcomes = keep or outcomes

    inst = load_instances(benchmark)
    instance_ids = list(inst.index)
    id_pos = {iid: j for j, iid in enumerate(instance_ids)}
    n = len(instance_ids)

    models, rows, metas = [], [], []
    for name, resolved in outcomes.items():
        resolved_here = resolved & set(instance_ids)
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
    model_meta = pd.DataFrame(metas).set_index("model")
    return LeaderboardData(models, instance_ids, Y, instance_meta=inst,
                           model_meta=model_meta, name=_canonical_benchmark(benchmark))
