"""Generic stratification of the (model, instance) grid.

Both the audit module (weak-oracle FP bounds u_{m,s}) and the contamination
module (inflation bounds c_{m,s}) operate over strata. A stratum is the product
of one or more factors, each of which is either per-instance (benchmark, repo,
issue_date, patch_size from the gold patch), per-model (model, score_tier) or
per-(model, instance) (patch_size from the agent patch, when patch_meta exists).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["Strata", "assign_strata", "AUDIT_FACTORS", "CONTAM_FACTORS"]

AUDIT_FACTORS = ["benchmark", "repo", "model", "score_tier", "issue_date", "patch_size"]
CONTAM_FACTORS = ["benchmark", "temporal", "repo_popularity", "publicness"]


@dataclass
class Strata:
    codes: np.ndarray        # (M, n) int stratum id
    labels: list[str]        # human-readable label per stratum id
    by: list[str]

    @property
    def n_strata(self) -> int:
        return len(self.labels)

    def sizes(self) -> np.ndarray:
        return np.bincount(self.codes.ravel(), minlength=self.n_strata)


def _quantile_labels(values: np.ndarray, n_bins: int, prefix: str) -> np.ndarray:
    """Quantile-bin a numeric vector into string labels; NaN -> '{prefix}na'."""
    v = pd.Series(np.asarray(values, dtype="float64"))
    out = np.full(len(v), f"{prefix}na", dtype=object)
    mask = v.notna().to_numpy()
    if mask.sum() == 0:
        return out
    try:
        codes = pd.qcut(v[mask], q=min(n_bins, max(1, v[mask].nunique())), labels=False, duplicates="drop")
    except (ValueError, IndexError):
        codes = pd.Series(np.zeros(mask.sum(), dtype=int), index=v[mask].index)
    out[mask] = [f"{prefix}{int(cc)}" if pd.notna(cc) else f"{prefix}na" for cc in codes.to_numpy()]
    return out


def assign_strata(data, by: list[str], n_bins: int = 3) -> Strata:
    """Assign a stratum id to every (model, instance) cell.

    ``by`` is a list of factor names (see :data:`AUDIT_FACTORS`). Unknown
    metadata degrades to a single "all" level for that factor.
    """
    M, n = data.Y.shape
    im = data.instance_meta
    raw = data.raw_scores().to_numpy()

    factor: dict[str, np.ndarray] = {}  # name -> (M, n) string array
    for key in by:
        if key == "benchmark":
            v = im["benchmark"].astype(str).to_numpy() if "benchmark" in im.columns else np.array(["all"] * n)
            factor[key] = np.broadcast_to(v, (M, n))
        elif key == "repo":
            v = im["repo"].astype(str).to_numpy() if "repo" in im.columns else np.array(["all"] * n)
            factor[key] = np.broadcast_to(v, (M, n))
        elif key == "model":
            factor[key] = np.repeat(np.asarray(data.models, dtype=object)[:, None], n, axis=1)
        elif key == "score_tier":
            tiers = _quantile_labels(raw, n_bins, "tier")
            factor[key] = np.repeat(tiers[:, None], n, axis=1)
        elif key == "issue_date":
            if "created_at" in im.columns:
                ts = pd.to_datetime(im["created_at"], errors="coerce").astype("int64").to_numpy().astype("float64")
                ts[pd.to_datetime(im["created_at"], errors="coerce").isna().to_numpy()] = np.nan
                labels = _quantile_labels(ts, n_bins, "date")
            else:
                labels = np.array(["dateall"] * n, dtype=object)
            factor[key] = np.broadcast_to(labels, (M, n))
        elif key == "patch_size":
            if "gold_patch_len" in im.columns:
                labels = _quantile_labels(im["gold_patch_len"].to_numpy(), n_bins, "psz")
            else:
                labels = np.array(["pszall"] * n, dtype=object)
            factor[key] = np.broadcast_to(labels, (M, n))
        elif key == "temporal":
            # leakage flag relative to per-model cutoff; built by contamination module,
            # but supported here as a passthrough column on instance_meta if present.
            v = im["temporal"].astype(str).to_numpy() if "temporal" in im.columns else np.array(["tall"] * n)
            factor[key] = np.broadcast_to(v, (M, n))
        elif key in ("repo_popularity", "publicness"):
            col = {"repo_popularity": "repo_stars", "publicness": "is_public"}[key]
            if col in im.columns:
                if key == "repo_popularity":
                    labels = _quantile_labels(im[col].to_numpy(), n_bins, "pop")
                else:
                    labels = np.where(im[col].fillna(False).astype(bool).to_numpy(), "pub", "priv").astype(object)
            else:
                labels = np.array([f"{key}all"] * n, dtype=object)
            factor[key] = np.broadcast_to(labels, (M, n))
        else:
            raise ValueError(f"unknown stratum factor {key!r}")

    # Vectorized product of factors via np.char.add.
    sep = "|"
    combined = np.asarray(factor[by[0]], dtype=str).ravel().copy()
    for k in by[1:]:
        combined = np.char.add(np.char.add(combined, sep), np.asarray(factor[k], dtype=str).ravel())
    labels, codes_flat = np.unique(combined, return_inverse=True)
    return Strata(codes=codes_flat.reshape(M, n), labels=list(labels), by=list(by))
