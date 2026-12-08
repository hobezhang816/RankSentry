"""Tests for the bake-off baselines (Mogstad, Rank-Intervals, PPI-Ranking)."""
import numpy as np
import pandas as pd
import pytest

from ranksentry.baselines import (mogstad_partial_order, ppi_ranking_partial_order,
                                rank_intervals_partial_order)
from ranksentry.data.schema import LeaderboardData


def _toy_leaderboard(M=8, n=400, seed=0):
    rng = np.random.default_rng(seed)
    theta = np.linspace(0.3, 0.8, M)
    Y = rng.binomial(1, np.broadcast_to(theta[:, None], (M, n))).astype(int)
    models = [f"m{a}" for a in range(M)]
    ids = [f"i{j}" for j in range(n)]
    return LeaderboardData(models, ids, Y, name="toy"), theta


def _clean_ranks(theta):
    return 1 + (theta[None, :] > theta[:, None]).sum(axis=1)


@pytest.mark.parametrize("builder", [
    lambda d: mogstad_partial_order(d, 0.05, n_boot=300),
    lambda d: rank_intervals_partial_order(d, 0.05),
])
def test_baseline_shapes_and_validity(builder):
    data, theta = _toy_leaderboard()
    cert = builder(data)
    M = data.M
    assert cert.dominance.shape == (M, M)
    assert not cert.dominance.diagonal().any()       # no self-dominance
    assert (cert.rank_min <= cert.rank_max).all()
    # no bias here: every certified edge must respect the true order
    edges = np.argwhere(cert.dominance)
    for m, j in edges:
        assert theta[m] > theta[j], "false dominance under no bias"


def test_mogstad_dominance_is_antisymmetric():
    data, _ = _toy_leaderboard()
    cert = mogstad_partial_order(data, 0.05, n_boot=300)
    D = cert.dominance
    assert not (D & D.T).any()                       # m>j and j>m impossible


def test_ppi_debias_lowers_score_under_fp():
    # construct an audit where model 0 has many false positives among its passes
    data, theta = _toy_leaderboard(M=4, n=300, seed=1)
    rows = []
    for a, m in enumerate(data.models):
        passing = np.where(data.Y[a] == 1)[0][:30]
        fp_rate = 0.5 if a == 0 else 0.0             # model 0 is FP-heavy
        for k, i in enumerate(passing):
            z = 0 if (a == 0 and k < int(0.5 * len(passing))) else 1
            rows.append({"model": m, "instance_id": data.instance_ids[i], "z": z})
    audit = pd.DataFrame(rows)
    cert = ppi_ranking_partial_order(data, audit, 0.05)
    # model 0's debiased reference (raw*(1-fp)) should be pulled down vs its raw score
    raw0 = data.Y[0].mean()
    deb0 = cert.reference.iloc[list(cert.models).index("m0")]
    assert deb0 < raw0 - 0.05


def test_ppi_handles_empty_audit():
    data, _ = _toy_leaderboard(M=5, n=200)
    cert = ppi_ranking_partial_order(data, pd.DataFrame(columns=["model", "instance_id", "z"]), 0.05)
    assert cert.dominance.shape == (5, 5)
