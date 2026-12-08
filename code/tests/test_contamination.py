"""Tests for contamination strata and inflation bounds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ranksentry.contamination.bounds import compute_contamination_bounds, sensitivity_grid
from ranksentry.contamination.strata_assign import assign_contamination_strata
from ranksentry.data.schema import LeaderboardData


def _contam_data(seed=0):
    """2 models, n=200: half static-old (leakable), half live (fresh).
    Model 0 is heavily inflated on stale (resolves all stale, half fresh).
    Model 1 is uninflated (same rate stale vs fresh)."""
    rng = np.random.default_rng(seed)
    n = 200
    half = n // 2
    bench = np.array(["verified"] * half + ["live"] * half)
    created = np.array(["2020-01-01"] * half + ["2026-05-01"] * half)
    repos = np.array([("django/django" if j % 2 else "sympy/sympy") for j in range(n)])

    Y = np.zeros((2, n), dtype=int)
    # model 0: stale -> 0.95, fresh -> 0.45  (gap ~0.5 inflation)
    Y[0, :half] = rng.binomial(1, 0.95, half)
    Y[0, half:] = rng.binomial(1, 0.45, half)
    # model 1: stale -> 0.5, fresh -> 0.5 (no inflation)
    Y[1, :half] = rng.binomial(1, 0.5, half)
    Y[1, half:] = rng.binomial(1, 0.5, half)

    im = pd.DataFrame({"instance_id": [f"i{j}" for j in range(n)],
                       "benchmark": bench, "created_at": created, "repo": repos})
    mm = pd.DataFrame({"model": ["m0", "m1"],
                       "cutoff_date": ["2024-01-01", "2024-01-01"]})
    return LeaderboardData(["m0", "m1"], [f"i{j}" for j in range(n)], Y,
                           instance_meta=im, model_meta=mm, name="contam")


def test_contamination_strata_masks():
    d = _contam_data()
    st = assign_contamination_strata(d)
    # static + pre-cutoff (2020 <= 2024) => leaked; live => fresh
    assert st.leak_mask[:, :100].all()
    assert st.fresh_mask[:, 100:].all()


def test_fixed_contamination_applies_on_leak():
    d = _contam_data()
    cb = compute_contamination_bounds(d, method="fixed", fixed_c=0.1)
    st = assign_contamination_strata(d)
    assert np.allclose(cb.c[st.leak_mask], 0.1)
    assert np.allclose(cb.c[st.fresh_mask], 0.0)


def test_fresh_vs_stale_recovers_inflation():
    d = _contam_data()
    # default: plug-in point gap
    cb = compute_contamination_bounds(d, method="fresh_vs_stale", delta=0.1)
    pm = cb.per_model.set_index("model")
    # model 0 inflated ~0.5; recovered point gap should be substantial
    assert pm.loc["m0", "gap_point"] >= 0.35
    assert pm.loc["m0", "c_bound"] == pm.loc["m0", "gap_point"]  # point by default
    # model 1 not inflated; point gap near 0
    assert pm.loc["m1", "gap_point"] < 0.15
    # conservative upper bound is >= the point gap
    cb_cons = compute_contamination_bounds(d, method="fresh_vs_stale", delta=0.1,
                                           conservative=True)
    pmc = cb_cons.per_model.set_index("model")
    assert pmc.loc["m0", "c_bound"] >= pm.loc["m0", "gap_point"]
    # c applied only on leaked cells
    st = assign_contamination_strata(d)
    assert np.all(cb.c[st.fresh_mask] == 0.0)


def test_sensitivity_grid():
    g = sensitivity_grid()
    assert g[0] == 0.0 and g[-1] == 0.30 and 0.1 in g
