"""Tests for FDR-controlled certified selection (e-values + e-BH)."""

from __future__ import annotations

import numpy as np

from ranksentry.certify.selection import certified_gate, e_bh, ev_mean_exceeds
from ranksentry.data.schema import LeaderboardData


def test_evalue_is_valid_under_null():
    """Under H0 (E[x] <= tau), P(e-value >= 1/alpha) <= alpha (Ville/Markov)."""
    rng = np.random.default_rng(0)
    tau, alpha, n, trials = 0.4, 0.05, 200, 2000
    exceed = 0
    for _ in range(trials):
        x = rng.binomial(1, tau, n).astype(float)   # boundary null E[x]=tau
        if ev_mean_exceeds(x, tau) >= 1 / alpha:
            exceed += 1
    assert exceed / trials <= alpha + 0.02, exceed / trials


def test_evalue_grows_under_alternative():
    rng = np.random.default_rng(1)
    x = rng.binomial(1, 0.7, 300).astype(float)
    assert ev_mean_exceeds(x, 0.4) > 100  # clearly exceeds the bar


def test_e_bh_basic_and_fdr():
    # mix of null (small) and non-null (huge) e-values
    e = np.array([1e6, 1e5, 1e4, 1.0, 0.5, 0.2, 1.0, 0.8, 1e3, 1.0])
    rej = e_bh(e, 0.1)
    assert rej[:3].all() and not rej[3:8].any()

    # Monte-Carlo FDR control
    rng = np.random.default_rng(2)
    M, n, alpha, trials = 40, 200, 0.1, 300
    n_nonnull = 8
    fdrs = []
    for _ in range(trials):
        ev = np.empty(M)
        for m in range(M):
            p = 0.6 if m < n_nonnull else 0.3
            x = rng.binomial(1, p, n).astype(float)
            ev[m] = ev_mean_exceeds(x, 0.3)   # tau=0.3: nulls at boundary
        rej = e_bh(ev, alpha)
        fdrs.append(rej[n_nonnull:].sum() / rej.sum() if rej.any() else 0.0)
    assert np.mean(fdrs) <= alpha + 0.03, np.mean(fdrs)


def test_certified_gate_selects_above_bar():
    rng = np.random.default_rng(3)
    M, n = 8, 400
    ps = np.linspace(0.2, 0.9, M)
    Y = np.stack([rng.binomial(1, p, n) for p in ps]).astype(int)
    data = LeaderboardData([f"m{i}" for i in range(M)], [f"i{j}" for j in range(n)], Y)
    res = certified_gate(data, tau=0.5, alpha=0.1, contam_mode="none")
    assert res.selected[-1] and res.selected[-2] and not res.selected[0]
