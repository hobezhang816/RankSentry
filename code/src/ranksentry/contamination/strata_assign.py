"""Assign each (model, instance) cell to contamination strata.

The key split is *stale/leaked* vs *fresh*:

* An instance is **static-source** if it comes from a frozen benchmark
  (SWE-bench Verified/Lite); **live-source** if from a continuously-refreshed
  benchmark (SWE-bench-Live, SWE-rebench) whose tasks postdate model training.
* A cell (m, i) is **leaked/stale** if instance i is static-source and its issue
  ``created_at`` is on/before model m's training ``cutoff_date`` (so m could have
  seen it); otherwise **fresh**.

When a model's cutoff is unknown, all static-source cells are conservatively
treated as potentially leaked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["ContaminationStrata", "assign_contamination_strata", "STATIC_BENCHMARKS", "LIVE_BENCHMARKS"]

STATIC_BENCHMARKS = {"swebench_verified", "swebench_lite", "verified", "lite",
                     "swe-bench_verified", "swe-bench_lite"}
LIVE_BENCHMARKS = {"swebench_live", "swe-bench-live", "live", "swerebench",
                   "swe-rebench", "rebench", "swerebench_v2"}


@dataclass
class ContaminationStrata:
    leak_mask: np.ndarray     # (M, n) bool: cell is stale/leaked
    fresh_mask: np.ndarray    # (M, n) bool: cell is fresh
    source: np.ndarray        # (n,) 'static' | 'live'
    label: np.ndarray         # (M, n) 'leak' | 'fresh'


def _classify_source(benchmarks: np.ndarray) -> np.ndarray:
    out = np.empty(len(benchmarks), dtype=object)
    for i, b in enumerate(benchmarks):
        bl = str(b).lower()
        if bl in LIVE_BENCHMARKS:
            out[i] = "live"
        elif bl in STATIC_BENCHMARKS:
            out[i] = "static"
        else:
            out[i] = "static"  # unknown -> treat conservatively as static/frozen
    return out


def assign_contamination_strata(data) -> ContaminationStrata:
    M, n = data.Y.shape
    im = data.instance_meta
    mm = data.model_meta

    bench = im["benchmark"].astype(str).to_numpy() if "benchmark" in im.columns else np.array(["static"] * n)
    source = _classify_source(bench)
    is_static = source == "static"

    created = (
        pd.to_datetime(im["created_at"], errors="coerce").to_numpy()
        if "created_at" in im.columns else np.full(n, np.datetime64("NaT"))
    )
    cutoff = (
        pd.to_datetime(mm["cutoff_date"], errors="coerce").to_numpy()
        if "cutoff_date" in mm.columns else np.full(M, np.datetime64("NaT"))
    )

    leak = np.zeros((M, n), dtype=bool)
    for m in range(M):
        cm = cutoff[m]
        if np.isnat(cm):
            # cutoff unknown -> all static-source cells are potentially leaked
            leak[m] = is_static
        else:
            pre_cutoff = np.zeros(n, dtype=bool)
            valid = ~pd.isna(created)
            pre_cutoff[valid] = created[valid] <= cm
            # static-source instances with unknown date: treat as potentially leaked
            pre_cutoff[is_static & ~valid] = True
            leak[m] = is_static & pre_cutoff
    fresh = ~leak
    label = np.where(leak, "leak", "fresh").astype(object)
    return ContaminationStrata(leak_mask=leak, fresh_mask=fresh, source=source, label=label)
