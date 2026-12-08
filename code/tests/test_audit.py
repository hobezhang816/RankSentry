"""Tests for stratification + weak-oracle FP bounds (incl. MC validity)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ranksentry.audit.bounds import LearnedRiskModel, _fp_upper, compute_weak_oracle_bounds
from ranksentry.data.schema import LeaderboardData
from ranksentry.data.strata import assign_strata


def _data(M=4, n=120, seed=0):
    rng = np.random.default_rng(seed)
    ps = np.linspace(0.4, 0.7, M)
    Y = np.stack([rng.binomial(1, p, n) for p in ps]).astype(int)
    models = [f"m{i}" for i in range(M)]
    ids = [f"i{j}" for j in range(n)]
    im = pd.DataFrame({
        "instance_id": ids,
        "benchmark": ["verified"] * n,
        "repo": ["django/django" if j % 2 else "sympy/sympy" for j in range(n)],
        "gold_patch_len": rng.integers(10, 500, n),
    })
    return LeaderboardData(models, ids, Y, instance_meta=im, name="toy")


def test_assign_strata_shapes():
    d = _data()
    st = assign_strata(d, by=["benchmark", "repo"])
    assert st.codes.shape == d.Y.shape
    assert st.n_strata == 2  # 1 benchmark x 2 repos
    assert int(st.sizes().sum()) == d.M * d.n


@pytest.mark.parametrize("bound", ["clopper_pearson", "eb", "hoeffding"])
def test_fp_upper_bound_covers(bound):
    """The FP upper bound must cover the true FP rate at >= 1 - delta."""
    rng = np.random.default_rng(7)
    p_fp, n_aud, delta, trials = 0.25, 90, 0.1, 1500
    miss = 0
    for _ in range(trials):
        fp = rng.binomial(1, p_fp, n_aud)
        u = _fp_upper(int(fp.sum()), n_aud, delta, bound, fp)
        if u < p_fp:
            miss += 1
    cov = 1 - miss / trials
    assert cov >= (1 - delta) - 0.03, f"{bound}: coverage {cov:.3f}"


def test_global_bound_assignment():
    d = _data()
    st = assign_strata(d, by=["benchmark"])
    # audit 30 passing patches of model m3, with 6 FPs
    rng = np.random.default_rng(1)
    passes = np.argwhere(d.Y == 1)
    sel = passes[rng.choice(len(passes), 30, replace=False)]
    z = np.ones(30, dtype=int)
    z[:6] = 0  # 6 false positives
    audit_df = pd.DataFrame({
        "model": [d.models[m] for m, _ in sel],
        "instance_id": [d.instance_ids[i] for _, i in sel],
        "z": z,
    })
    wb = compute_weak_oracle_bounds(d, audit_df, st, method="global", bound="clopper_pearson",
                                    delta=0.05, min_audit=1)
    # global bound is constant and >= observed FP rate 6/30 = 0.2
    assert np.allclose(wb.u, wb.u.flat[0])
    assert wb.u.flat[0] >= 0.2
    assert wb.global_u == pytest.approx(wb.u.flat[0])


def test_stratum_fallback_to_global():
    d = _data()
    st = assign_strata(d, by=["repo"])  # 2 strata
    rng = np.random.default_rng(2)
    passes = np.argwhere(d.Y == 1)
    # audit many in stratum of repo via even instances only -> other stratum under-audited
    sel = [(m, i) for m, i in passes if i % 2 == 0][:40]
    audit_df = pd.DataFrame({
        "model": [d.models[m] for m, i in sel],
        "instance_id": [d.instance_ids[i] for m, i in sel],
        "z": rng.binomial(1, 0.8, len(sel)),
    })
    wb = compute_weak_oracle_bounds(d, audit_df, st, method="stratum", delta=0.05, min_audit=5)
    assert wb.u.shape == d.Y.shape
    assert np.all((wb.u >= 0) & (wb.u <= 1))
    # the under-audited stratum cells should equal the global fallback
    assert "<global>" in set(wb.per_stratum["stratum"])


def test_learned_risk_model_validity_on_calib():
    rng = np.random.default_rng(3)
    n = 600
    x = rng.normal(size=(n, 2))
    # FP probability increases with x[:,0]
    p_fp = 1 / (1 + np.exp(-(0.5 * x[:, 0])))
    fp = rng.binomial(1, p_fp)
    df = pd.DataFrame({"f0": x[:, 0], "f1": x[:, 1], "z": 1 - fp})
    q = LearnedRiskModel(["f0", "f1"], delta=0.1, seed=0).fit(df)
    u = q.predict_u(df)
    assert np.all((u >= 0) & (u <= 1))
    # calibrated so average predicted u upper-bounds the realized FP rate
    assert u.mean() >= fp.mean() - 0.02
