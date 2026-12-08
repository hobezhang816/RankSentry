"""Core data model for RankSentry.

The central object is :class:`LeaderboardData`, which holds the instance-level
benchmark-pass matrix ``Y[m, i] in {0, 1}`` together with per-instance metadata
(benchmark, repo, issue date, gold-patch features), per-model metadata (scaffold,
backend, release/cutoff dates) and, optionally, per-(model, instance) patch /
audit features used by the weak-oracle and contamination modules.

Notation (mirrors the RankSentry spec):
    Y_{m,i} in {0,1}   does model/agent m pass the official tests on instance i
    Z_{m,i} in {0,1}   latent semantic correctness (estimated only on audited i)
    theta_m^clean      uncontaminated semantic resolution rate (the estimand)
    r_hat_m            raw leaderboard score = n^{-1} sum_i Y_{m,i}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd

# Columns expected (but not strictly required) on instance_meta. Loaders fill
# what they can; downstream modules degrade gracefully when a column is absent.
INSTANCE_COLS = [
    "benchmark",        # e.g. "swebench_verified", "swerebench", "swebench_live"
    "repo",             # "django/django"
    "created_at",       # issue creation date (datetime64) -> contamination temporal split
    "language",         # "python"
    "fail_to_pass",     # int: number of FAIL_TO_PASS tests (difficulty proxy)
    "gold_patch_len",   # int: chars/lines of the gold patch
    "gold_files",       # int: files touched by gold patch
    "version",          # release tag of the repo at the instance
    "repo_stars",       # popularity proxy (optional)
    "is_public",        # bool: instance derived from a public corpus
]

MODEL_COLS = [
    "scaffold",         # "swe-agent", "openhands", "agentless", "mini-swe-agent", ...
    "backend",          # "claude-opus-4-5", "deepseek-v3.2", "qwen3-coder", ...
    "release_date",     # model release date (datetime64)
    "cutoff_date",      # training-data cutoff (datetime64)
    "open_weights",     # bool
]


@dataclass
class LeaderboardData:
    """Instance-level coding-agent leaderboard outcomes.

    Parameters
    ----------
    models:
        Length-``M`` list of unique model/agent identifiers (row order of ``Y``).
    instance_ids:
        Length-``n`` list of unique instance identifiers (column order of ``Y``).
    Y:
        ``(M, n)`` array of official pass/fail outcomes in ``{0, 1}``.
    instance_meta:
        Optional ``DataFrame`` indexed by ``instance_id`` (a subset of
        :data:`INSTANCE_COLS`). Reindexed to ``instance_ids`` on construction.
    model_meta:
        Optional ``DataFrame`` indexed by model (a subset of :data:`MODEL_COLS`).
    patch_meta:
        Optional long ``DataFrame`` with a ``MultiIndex(model, instance_id)`` of
        per-(m, i) patch/audit features (patch_len, files_touched, coverage_delta,
        mutation_survivors, patchdiff_score, utboost_failures, swe_abs_reject,
        judge_disagree, ...). Used as features ``X_i, P_{m,i}`` for ``q_phi``.
    name:
        Free-form tag (e.g. "swebench_verified" or "pooled").
    """

    models: list[str]
    instance_ids: list[str]
    Y: np.ndarray
    instance_meta: pd.DataFrame = field(default_factory=pd.DataFrame)
    model_meta: pd.DataFrame = field(default_factory=pd.DataFrame)
    patch_meta: Optional[pd.DataFrame] = None
    name: str = "leaderboard"

    def __post_init__(self) -> None:
        self.models = list(self.models)
        self.instance_ids = list(self.instance_ids)
        self.Y = np.ascontiguousarray(self.Y)
        validate_outcomes(self.models, self.instance_ids, self.Y)

        # Normalize metadata frames to canonical index/order.
        self.instance_meta = _reindex_meta(self.instance_meta, self.instance_ids, "instance_id")
        self.model_meta = _reindex_meta(self.model_meta, self.models, "model")
        for col in ("created_at",):
            if col in self.instance_meta.columns:
                self.instance_meta[col] = pd.to_datetime(self.instance_meta[col], errors="coerce")
        for col in ("release_date", "cutoff_date"):
            if col in self.model_meta.columns:
                self.model_meta[col] = pd.to_datetime(self.model_meta[col], errors="coerce")

    # ------------------------------------------------------------------ sizes
    @property
    def M(self) -> int:
        return len(self.models)

    @property
    def n(self) -> int:
        return len(self.instance_ids)

    # --------------------------------------------------------------- scores
    def raw_scores(self) -> pd.Series:
        """Raw leaderboard score r_hat_m = n^{-1} sum_i Y_{m,i}, indexed by model."""
        return pd.Series(self.Y.mean(axis=1), index=self.models, name="raw_score")

    def model_index(self, model: str) -> int:
        return self.models.index(model)

    # --------------------------------------------------------------- subsets
    def subset_instances(self, mask: Sequence[bool] | np.ndarray, name: str | None = None) -> "LeaderboardData":
        """Return a new LeaderboardData restricted to instances where ``mask`` is True."""
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.n,):
            raise ValueError(f"mask shape {mask.shape} != (n={self.n},)")
        keep_ids = [iid for iid, m in zip(self.instance_ids, mask) if m]
        pm = None
        if self.patch_meta is not None:
            keep_set = set(keep_ids)
            pm = self.patch_meta[
                self.patch_meta.index.get_level_values("instance_id").isin(keep_set)
            ].copy()
        return LeaderboardData(
            models=self.models,
            instance_ids=keep_ids,
            Y=self.Y[:, mask],
            instance_meta=self.instance_meta.loc[keep_ids].copy(),
            model_meta=self.model_meta.copy(),
            patch_meta=pm,
            name=name or f"{self.name}:subset",
        )

    def subset_models(self, models: Sequence[str], name: str | None = None) -> "LeaderboardData":
        """Return a new LeaderboardData restricted to (and ordered by) ``models``."""
        keep = [m for m in models if m in set(self.models)]
        idx = [self.models.index(m) for m in keep]
        pm = None
        if self.patch_meta is not None:
            keep_set = set(keep)
            pm = self.patch_meta[
                self.patch_meta.index.get_level_values("model").isin(keep_set)
            ].copy()
        return LeaderboardData(
            models=keep,
            instance_ids=self.instance_ids,
            Y=self.Y[idx],
            instance_meta=self.instance_meta.copy(),
            model_meta=self.model_meta.loc[keep].copy(),
            patch_meta=pm,
            name=name or f"{self.name}:models",
        )

    def subset_benchmark(self, benchmark: str) -> "LeaderboardData":
        if "benchmark" not in self.instance_meta.columns:
            raise KeyError("instance_meta has no 'benchmark' column")
        mask = (self.instance_meta["benchmark"] == benchmark).to_numpy()
        return self.subset_instances(mask, name=str(benchmark))

    def benchmarks(self) -> list[str]:
        if "benchmark" not in self.instance_meta.columns:
            return []
        return sorted(self.instance_meta["benchmark"].dropna().unique().tolist())

    # ----------------------------------------------------------------- misc
    def passing_mask(self) -> np.ndarray:
        """(M, n) boolean: where each model's patch passed (Y == 1)."""
        return self.Y == 1

    def summary(self) -> pd.DataFrame:
        out = pd.DataFrame({"raw_score": self.raw_scores()})
        out["n_pass"] = self.Y.sum(axis=1)
        out["n"] = self.n
        for col in ("scaffold", "backend"):
            if col in self.model_meta.columns:
                out[col] = self.model_meta[col]
        return out.sort_values("raw_score", ascending=False)


def validate_outcomes(models: list[str], instance_ids: list[str], Y: np.ndarray) -> None:
    """Validate the (models, instance_ids, Y) triple; raise on any inconsistency."""
    if len(set(models)) != len(models):
        dup = [m for m in set(models) if models.count(m) > 1]
        raise ValueError(f"duplicate model ids: {dup[:5]}")
    if len(set(instance_ids)) != len(instance_ids):
        raise ValueError("duplicate instance ids")
    if Y.ndim != 2:
        raise ValueError(f"Y must be 2-D (M, n); got shape {Y.shape}")
    if Y.shape != (len(models), len(instance_ids)):
        raise ValueError(
            f"Y shape {Y.shape} != (M={len(models)}, n={len(instance_ids)})"
        )
    uniq = np.unique(Y)
    if not np.isin(uniq, (0, 1)).all():
        raise ValueError(f"Y must be binary {{0,1}}; found values {uniq[:8]}")


def _reindex_meta(meta: pd.DataFrame, index: list[str], index_name: str) -> pd.DataFrame:
    """Reindex a metadata frame onto ``index`` (creating an empty frame if needed)."""
    if meta is None or len(meta) == 0:
        out = pd.DataFrame(index=pd.Index(index, name=index_name))
        return out
    meta = meta.copy()
    if meta.index.name != index_name and index_name in meta.columns:
        meta = meta.set_index(index_name)
    missing = [i for i in index if i not in meta.index]
    if missing:
        # Add empty rows for unknown ids so downstream .loc never KeyErrors.
        meta = meta.reindex(meta.index.union(missing))
    out = meta.loc[index].copy()
    out.index.name = index_name
    return out
