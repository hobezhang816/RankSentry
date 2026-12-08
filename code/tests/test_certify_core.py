"""Unit + Monte-Carlo validity tests for the RankSentry certification core."""

from __future__ import annotations

import numpy as np
import pytest

from ranksentry.certify import concentration as conc
from ranksentry.certify import multiple_testing as mt
from ranksentry.certify.intervals import compute_clean_intervals
from ranksentry.certify.partial_order import certify_partial_order
from ranksentry.data.schema import LeaderboardData


# --------------------------------------------------------------------------- #
# concentration
# --------------------------------------------------------------------------- #
def test_hoeffding_radius_monotone():
    assert conc.hoeffding_radius(100, 0.05) < conc.hoeffding_radius(10, 0.05)
    assert conc.hoeffding_radius(100, 0.01) > conc.hoeffding_radius(100, 0.05)
    # two-sided is wider than one-sided
    assert conc.hoeffding_radius(50, 0.05, two_sided=True) > conc.hoeffding_radius(50, 0.05)


def test_empirical_bernstein_tighter_at_low_variance():
    # near-ceiling accuracy (low variance) -> EB beats Hoeffding
    n = 200
    eb = conc.empirical_bernstein_radius(var=0.01, n=n, delta=0.025)
    hoef = conc.hoeffding_radius(n, 0.025)
    assert eb < hoef
    # high variance -> EB radius grows
    assert conc.empirical_bernstein_radius(0.25, n, 0.025) > eb


def test_clopper_pearson_edges():
    lo0 = conc.clopper_pearson_interval(0, 20, 0.05, side="two")
    assert lo0.lo == 0.0 and 0.0 < lo0.hi < 1.0
    hin = conc.clopper_pearson_interval(20, 20, 0.05, side="two")
    assert hin.hi == 1.0 and 0.0 < hin.lo < 1.0
    mid = conc.clopper_pearson_interval(10, 20, 0.05, side="two")
    assert mid.lo < 0.5 < mid.hi


def test_wsr_interval_basic():
    rng = np.random.default_rng(0)
    # large n so the (valid) CI comfortably brackets the population mean
    x = rng.binomial(1, 0.3, size=4000).astype(float)
    iv = conc.wsr_interval(x, alpha=0.05, side="two")
    assert 0.0 <= iv.lo <= iv.point <= iv.hi <= 1.0
    assert iv.lo < 0.3 < iv.hi
    assert (iv.hi - iv.lo) < 0.12


def test_mean_bound_directions():
    x = np.r_[np.ones(30), np.zeros(70)]  # mean 0.3
    lower = conc.mean_bound(x, 0.05, method="eb", direction="lower")
    upper = conc.mean_bound(x, 0.05, method="eb", direction="upper")
    assert lower.lo < 0.3 and lower.hi == 1.0
    assert upper.hi > 0.3 and upper.lo == 0.0


@pytest.mark.parametrize("method", ["hoeffding", "eb", "clopper_pearson", "betting"])
def test_one_sided_lower_bound_covers(method):
    """Monte-Carlo: a one-sided lower bound at level delta should cover the true
    mean in at least (1 - delta) of trials (allowing modest MC slack)."""
    rng = np.random.default_rng(42)
    p, n, delta, trials = 0.4, 120, 0.1, 1500
    miss = 0
    for _ in range(trials):
        x = rng.binomial(1, p, size=n).astype(float)
        b = conc.mean_bound(x, delta, method=method, direction="lower")
        if b.lo > p:  # true mean below the certified lower bound -> miss
            miss += 1
    emp_cov = 1.0 - miss / trials
    # All four are valid (>= 1-delta); allow 2.5pp MC tolerance below nominal.
    assert emp_cov >= (1 - delta) - 0.025, f"{method}: coverage {emp_cov:.3f}"


# --------------------------------------------------------------------------- #
# multiple testing
# --------------------------------------------------------------------------- #
def test_per_event_delta():
    assert mt.per_event_delta(0.05, 10, "bonferroni") == pytest.approx(0.005)
    assert mt.per_event_delta(0.05, 10, "sidak") > 0.005
    assert mt.per_event_delta(0.05, 10, "sidak") < 0.0052


def test_holm_reject_known():
    p = np.array([0.001, 0.04, 0.03, 0.5])
    rej = mt.holm_reject(p, 0.05)
    # smallest 0.001 <= 0.05/4 reject; next sorted 0.03 <= 0.05/3=0.0167? no -> stop
    assert rej[0] and not rej[1] and not rej[2] and not rej[3]


def test_maxt_critical_value_shapes():
    rng = np.random.default_rng(1)
    contrib = rng.binomial(1, 0.5, size=(8, 100)).astype(float)
    c_alpha, se = mt.maxt_critical_value(contrib, 0.05, n_boot=500, seed=2)
    assert c_alpha > 0 and se.shape == (8,)
    # max-t critical value exceeds the single-test z (1.96) for M>1
    assert c_alpha > 1.96


# --------------------------------------------------------------------------- #
# intervals
# --------------------------------------------------------------------------- #
def _toy_data(M=5, n=200, seed=0):
    rng = np.random.default_rng(seed)
    ps = np.linspace(0.3, 0.7, M)
    Y = np.stack([rng.binomial(1, p, size=n) for p in ps]).astype(int)
    models = [f"m{i}" for i in range(M)]
    ids = [f"i{j}" for j in range(n)]
    return LeaderboardData(models, ids, Y, name="toy"), ps


@pytest.mark.parametrize("simul", ["bonferroni", "sidak", "maxt"])
def test_intervals_contain_raw_no_correction(simul):
    data, _ = _toy_data()
    ci = compute_clean_intervals(data, alpha=0.05, concentration="eb", simultaneity=simul)
    raw = data.raw_scores().to_numpy()
    assert np.all(ci.L <= raw + 1e-9)
    assert np.all(ci.U >= raw - 1e-9)
    assert np.all(ci.U - ci.L > 0)
    assert np.all((ci.L >= 0) & (ci.U <= 1))


def test_weak_oracle_lowers_L():
    data, _ = _toy_data()
    base = compute_clean_intervals(data, alpha=0.05)
    u = np.full(data.Y.shape, 0.3)  # 30% of passes are weak-oracle false positives
    audited = compute_clean_intervals(data, u=u, alpha=0.05)
    assert np.all(audited.table["a_minus"].to_numpy() <= base.table["a_minus"].to_numpy() + 1e-9)
    assert np.all(audited.L <= base.L + 1e-9)


def test_contamination_lowers_L():
    data, _ = _toy_data()
    base = compute_clean_intervals(data, alpha=0.05)
    c = np.full(data.Y.shape, 0.1)
    contam = compute_clean_intervals(data, c=c, alpha=0.05)
    assert np.all(contam.L <= base.L + 1e-9)


# --------------------------------------------------------------------------- #
# partial order
# --------------------------------------------------------------------------- #
def test_partial_order_separated_intervals():
    # three clearly separated models -> full chain certified
    from ranksentry.certify.intervals import CleanIntervals
    import pandas as pd

    models = ["a", "b", "c"]
    L = np.array([0.7, 0.4, 0.1])
    U = np.array([0.8, 0.5, 0.2])
    ci = CleanIntervals(models, L, U, 0.05, "eb", "bonferroni", pd.DataFrame())
    cert = certify_partial_order(ci)
    assert cert.dominance[0, 1] and cert.dominance[1, 2] and cert.dominance[0, 2]
    assert list(cert.rank_min) == [1, 2, 3]
    assert list(cert.rank_max) == [1, 2, 3]
    assert cert.edge_density() == 1.0
    assert cert.top_k_status(1)["a"] == "in"
    assert cert.top_k_status(1)["b"] == "out"


def test_partial_order_overlapping_intervals():
    from ranksentry.certify.intervals import CleanIntervals
    import pandas as pd

    models = ["a", "b", "c"]
    L = np.array([0.4, 0.35, 0.1])
    U = np.array([0.6, 0.55, 0.2])
    ci = CleanIntervals(models, L, U, 0.05, "eb", "bonferroni", pd.DataFrame())
    cert = certify_partial_order(ci)
    # a,b overlap -> not certified; both dominate c
    assert not cert.dominance[0, 1] and not cert.dominance[1, 0]
    assert cert.dominance[0, 2] and cert.dominance[1, 2]
    # a's rank set is {1,2}; c is certainly last
    assert cert.rank_min[0] == 1 and cert.rank_max[0] == 2
    assert cert.rank_min[2] == 3 and cert.rank_max[2] == 3
    h = cert.hasse()
    assert h.number_of_edges() == 2  # a->c, b->c (no a->b)
