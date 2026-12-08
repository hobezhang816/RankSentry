"""Validity / quality metrics for a single semi-simulation trial."""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import stats

from ranksentry.certify.partial_order import PartialOrderCert

__all__ = ["TrialMetrics", "evaluate_trial"]


@dataclass
class TrialMetrics:
    simultaneous_coverage: float     # 1 if all true theta in [L,U], else 0
    marginal_coverage: float         # fraction of models covered
    false_dominance: float           # fraction of certified edges that are wrong
    n_certified_edges: int
    edge_density: float
    mean_width: float
    power: float                     # fraction of true strict orderings certified
    kendall_tau: float               # point ranking vs true ranking
    rank_set_width: float            # mean (r_max - r_min + 1)
    topk_correct: float              # fraction of certified top-k decisions that are right

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate_trial(
    cert: PartialOrderCert,
    theta_true: np.ndarray,
    L: np.ndarray,
    U: np.ndarray,
    k: int = 3,
) -> TrialMetrics:
    """Compare a certified partial order against known true clean scores."""
    theta_true = np.asarray(theta_true, dtype=float)
    M = len(theta_true)

    covered = (L <= theta_true + 1e-12) & (theta_true <= U + 1e-12)
    simultaneous = float(covered.all())
    marginal = float(covered.mean())

    # false dominance: certified edge m>j but truly theta_m <= theta_j
    edges = np.argwhere(cert.dominance)
    n_edges = len(edges)
    wrong = sum(1 for m, j in edges if theta_true[m] <= theta_true[j])
    false_dom = wrong / n_edges if n_edges else 0.0

    # power: of all truly strict ordered pairs, fraction certified in correct dir
    true_sup = 0
    certified_true = 0
    for m in range(M):
        for j in range(M):
            if m == j:
                continue
            if theta_true[m] > theta_true[j]:
                true_sup += 1
                if cert.dominance[m, j]:
                    certified_true += 1
    power = certified_true / true_sup if true_sup else 0.0

    # kendall tau between point ranking and true ranking
    true_rank_order = (-theta_true).argsort().argsort()
    tau = stats.kendalltau(cert.point_rank, true_rank_order).statistic
    if np.isnan(tau):
        tau = 0.0

    # top-k correctness: among models with a *certified* (non-uncertain) top-k call
    status = cert.top_k_status(k)
    true_topk = set(np.argsort(-theta_true)[:k].tolist())
    correct = total = 0
    for idx, m in enumerate(cert.models):
        s = status.iloc[idx]
        if s == "in":
            total += 1
            correct += int(idx in true_topk)
        elif s == "out":
            total += 1
            correct += int(idx not in true_topk)
    topk_correct = correct / total if total else 1.0

    return TrialMetrics(
        simultaneous_coverage=simultaneous,
        marginal_coverage=marginal,
        false_dominance=false_dom,
        n_certified_edges=n_edges,
        edge_density=cert.edge_density(),
        mean_width=float(np.mean(U - L)),
        power=power,
        kendall_tau=float(tau),
        rank_set_width=float(np.mean(cert.rank_max - cert.rank_min + 1)),
        topk_correct=topk_correct,
    )
