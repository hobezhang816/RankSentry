"""Certified partial order, rank confidence sets, and top-k membership.

Given simultaneous clean intervals ``I_m = [L_m, U_m]`` (valid jointly at level
``1 - alpha``), the dominance edge ``m > j`` is certified iff ``L_m > U_j``. On
the ``1 - alpha`` event that every interval is correct, every certified edge is a true
ordering, so the following are all simultaneously valid at level ``1 - alpha``
(this is the content of the main theorem):

    dominance      m > j           iff  L_m > U_j
    rank LB        r_min(m) = 1 + #{ j != m : L_j > U_m }
    rank UB        r_max(m) = M - #{ j != m : U_j < L_m }
    top-k member   certified-in  if r_max(m) <= k ;  certified-out if r_min(m) > k

Convention: rank 1 is best; larger clean score theta^clean is better.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ranksentry.certify.intervals import CleanIntervals

__all__ = ["PartialOrderCert", "certify_partial_order"]


@dataclass
class PartialOrderCert:
    models: list[str]
    L: np.ndarray
    U: np.ndarray
    dominance: np.ndarray          # (M, M) bool: dominance[m, j] = m certified above j
    rank_min: np.ndarray           # (M,)
    rank_max: np.ndarray           # (M,)
    point_rank: np.ndarray         # (M,) dense rank by reference point score
    reference: pd.Series           # the reference point score used for point_rank
    table: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def M(self) -> int:
        return len(self.models)

    # ----------------------------------------------------------- summaries
    def certified_edges(self) -> list[tuple[str, str]]:
        idx = np.argwhere(self.dominance)
        return [(self.models[m], self.models[j]) for m, j in idx]

    def edge_density(self) -> float:
        """Fraction of unordered pairs in which *some* dominance is certified."""
        M = self.M
        if M < 2:
            return 0.0
        certified_pairs = 0
        for m in range(M):
            for j in range(m + 1, M):
                if self.dominance[m, j] or self.dominance[j, m]:
                    certified_pairs += 1
        return certified_pairs / (M * (M - 1) / 2)

    def rank_width(self) -> np.ndarray:
        """Per-model rank-interval width r_max - r_min + 1."""
        return self.rank_max - self.rank_min + 1

    def top_k_status(self, k: int) -> pd.Series:
        """Per model: 'in' (certified top-k), 'out' (certified not top-k), 'uncertain'."""
        status = []
        for m in range(self.M):
            if self.rank_max[m] <= k:
                status.append("in")
            elif self.rank_min[m] > k:
                status.append("out")
            else:
                status.append("uncertain")
        return pd.Series(status, index=self.models, name=f"top{k}")

    def hasse(self):
        """Transitive reduction (Hasse diagram) of the certified dominance DAG."""
        import networkx as nx

        g = nx.DiGraph()
        g.add_nodes_from(self.models)
        for m in range(self.M):
            for j in range(self.M):
                if self.dominance[m, j]:
                    g.add_edge(self.models[m], self.models[j])
        # transitive_reduction requires a DAG; certified dominance is a strict
        # partial order (L_m > U_j is antisymmetric + transitive), hence acyclic.
        try:
            return nx.transitive_reduction(g)
        except nx.NetworkXError:
            return g


def certify_partial_order(
    intervals: CleanIntervals,
    reference: pd.Series | np.ndarray | None = None,
) -> PartialOrderCert:
    """Build the certified partial order from simultaneous clean intervals.

    ``reference`` is an optional point score (defaults to the interval midpoint)
    used only for the *point* ranking shown alongside the certified bounds.
    """
    L = np.asarray(intervals.L, dtype=float)
    U = np.asarray(intervals.U, dtype=float)
    models = list(intervals.models)
    M = len(models)

    # dominance[m, j] = m certified strictly above j  <=>  L_m > U_j
    dominance = L[:, None] > U[None, :]
    np.fill_diagonal(dominance, False)

    # rank_min(m) = 1 + #{ j != m : L_j > U_m }   (competitors certified above m)
    above = (L[None, :] > U[:, None])              # above[m, j] = L_j > U_m
    np.fill_diagonal(above, False)
    rank_min = 1 + above.sum(axis=1)

    # rank_max(m) = M - #{ j != m : U_j < L_m }    (competitors certified below m)
    below = (U[None, :] < L[:, None])              # below[m, j] = U_j < L_m
    np.fill_diagonal(below, False)
    rank_max = M - below.sum(axis=1)

    if reference is None:
        ref = pd.Series((L + U) / 2.0, index=models, name="ref_midpoint")
    elif isinstance(reference, pd.Series):
        ref = reference.reindex(models)
    else:
        ref = pd.Series(np.asarray(reference, dtype=float), index=models, name="reference")

    # dense rank, 1 = best (largest score)
    point_rank = (-ref.to_numpy()).argsort().argsort()
    order = np.argsort(-ref.to_numpy(), kind="stable")
    pr = np.empty(M, dtype=int)
    pr[order] = np.arange(1, M + 1)
    point_rank = pr

    table = pd.DataFrame(
        {
            "model": models,
            "L": L,
            "U": U,
            "rank_min": rank_min,
            "rank_max": rank_max,
            "rank_width": rank_max - rank_min + 1,
            "point_rank": point_rank,
            "reference": ref.to_numpy(),
        }
    ).set_index("model").sort_values("point_rank")

    return PartialOrderCert(
        models=models,
        L=L,
        U=U,
        dominance=dominance,
        rank_min=rank_min,
        rank_max=rank_max,
        point_rank=point_rank,
        reference=ref,
        table=table,
    )
