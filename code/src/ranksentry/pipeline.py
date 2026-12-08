"""High-level RankSentry orchestration: from a LeaderboardData (+ optional audit /
contamination inputs) to certified intervals, partial order, and summary tables.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ranksentry.certify.intervals import CleanIntervals, compute_clean_intervals
from ranksentry.certify.partial_order import PartialOrderCert, certify_partial_order
from ranksentry.data.schema import LeaderboardData

__all__ = ["RankSentryResult", "run_ranksentry", "naive_bootstrap_rank_ci"]


@dataclass
class RankSentryResult:
    intervals: CleanIntervals
    cert: PartialOrderCert
    data_name: str

    def summary(self) -> dict:
        c = self.cert
        M = c.M
        n_pairs = M * (M - 1) / 2
        # adjacent (by point rank) pairs that are certified
        order = np.argsort(c.point_rank)
        adj_cert = 0
        for a, b in zip(order[:-1], order[1:]):
            if c.dominance[a, b] or c.dominance[b, a]:
                adj_cert += 1
        return {
            "data": self.data_name,
            "M": M,
            "n_certified_edges": int(c.dominance.sum()),
            "edge_density": c.edge_density(),
            "frac_adjacent_certified": adj_cert / max(M - 1, 1),
            "mean_rank_width": float(np.mean(c.rank_max - c.rank_min + 1)),
            "n_pinned_rank": int(np.sum(c.rank_min == c.rank_max)),
            "mean_interval_width": float(np.mean(self.intervals.U - self.intervals.L)),
        }


def run_ranksentry(
    data: LeaderboardData,
    u: np.ndarray | None = None,
    c: np.ndarray | None = None,
    *,
    u_lower: np.ndarray | None = None,
    contam_mode: str = "subtract",
    fresh_mask: np.ndarray | None = None,
    v: np.ndarray | None = None,
    alpha: float = 0.05,
    concentration: str = "eb",
    simultaneity: str = "bonferroni",
    reference: str = "raw",
) -> RankSentryResult:
    ci = compute_clean_intervals(
        data, u=u, c=c, u_lower=u_lower, v=v, alpha=alpha, concentration=concentration,
        simultaneity=simultaneity, contam_mode=contam_mode, fresh_mask=fresh_mask,
    )
    ref = data.raw_scores() if reference == "raw" else ci.table["a_minus"]
    cert = certify_partial_order(ci, reference=ref)
    return RankSentryResult(ci, cert, data.name)


def naive_bootstrap_rank_ci(data: LeaderboardData, n_boot: int = 2000, alpha: float = 0.05,
                            seed: int = 0) -> pd.DataFrame:
    """Baseline: percentile bootstrap CI on each model's *raw* rank (resampling
    instances). Ignores weak-oracle and contamination bias -- shown for contrast."""
    rng = np.random.default_rng(seed)
    M, n = data.Y.shape
    Y = data.Y
    ranks = np.empty((n_boot, M), dtype=int)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        sc = Y[:, idx].mean(axis=1)
        order = np.argsort(-sc, kind="stable")
        r = np.empty(M, dtype=int)
        r[order] = np.arange(1, M + 1)
        ranks[b] = r
    lo = np.percentile(ranks, 100 * alpha / 2, axis=0)
    hi = np.percentile(ranks, 100 * (1 - alpha / 2), axis=0)
    raw = data.raw_scores().to_numpy()
    point = np.empty(M, dtype=int)
    point[np.argsort(-raw, kind="stable")] = np.arange(1, M + 1)
    return pd.DataFrame({
        "model": data.models, "raw_score": raw, "point_rank": point,
        "boot_rank_lo": lo.astype(int), "boot_rank_hi": hi.astype(int),
        "boot_rank_width": (hi - lo + 1),
    }).set_index("model").sort_values("point_rank")
