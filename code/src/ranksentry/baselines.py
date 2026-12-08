"""Reference baselines for the leaderboard-certification bake-off.

These are the prior-work comparators. Each one returns a
:class:`~ranksentry.certify.partial_order.PartialOrderCert` (dominance matrix + rank
confidence sets) so it can be scored by the same trial metrics as RankSentry.

* :func:`mogstad_partial_order` -- Mogstad--Romano--Shaikh--Wilhelm (ReStud 2024)
  simultaneous confidence sets for ranks: studentized pairwise score differences
  with a multiplier-bootstrap (maxT) simultaneous critical value. Targets the
  **raw / public** score; no bias model.
* :func:`rank_intervals_partial_order` -- Neuhof--Benjamini (2026) FWER rank
  intervals: studentized pairwise dominance certified by a Holm step-down over the
  M(M-1) directed pairs (family-wise-error-controlling). Targets the **raw** score.
* :func:`ppi_ranking_partial_order` -- prediction-powered ranking (Chatzi et al.
  2024 / Angelopoulos et al. 2023): per-model PPI point estimate that rectifies the
  cheap pass label against the audited gold label, with the PPI sandwich variance,
  made simultaneous by a Bonferroni-normal band. Targets the **judge-debiased**
  score (weak-oracle only -- no contamination channel), so it under-covers the
  *clean* estimand when contamination is present.

The naive percentile-bootstrap rank CI baseline lives in
:func:`ranksentry.pipeline.naive_bootstrap_rank_ci`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ranksentry.certify.partial_order import PartialOrderCert

__all__ = [
    "mogstad_partial_order",
    "rank_intervals_partial_order",
    "ppi_ranking_partial_order",
]


# --------------------------------------------------------------------------- utils
def _cert_from_dominance(models, dominance, L, U, reference) -> PartialOrderCert:
    """Assemble a PartialOrderCert from an explicit dominance matrix + endpoints."""
    M = len(models)
    dominance = np.asarray(dominance, dtype=bool).copy()
    np.fill_diagonal(dominance, False)
    # rank_min(m) = 1 + #{ j : j certified above m } ; rank_max(m) = M - #{ j : j below m }
    above = dominance.T            # above[m, j] = dominance[j, m] = j above m
    rank_min = 1 + above.sum(axis=1)
    below = dominance              # below[m, j] = dominance[m, j] = j below m
    rank_max = M - below.sum(axis=1)

    ref = pd.Series(np.asarray(reference, dtype=float), index=models, name="reference")
    order = np.argsort(-ref.to_numpy(), kind="stable")
    pr = np.empty(M, dtype=int)
    pr[order] = np.arange(1, M + 1)

    table = pd.DataFrame({
        "model": models, "L": L, "U": U,
        "rank_min": rank_min, "rank_max": rank_max,
        "rank_width": rank_max - rank_min + 1, "point_rank": pr,
        "reference": ref.to_numpy(),
    }).set_index("model").sort_values("point_rank")
    return PartialOrderCert(models=list(models), L=np.asarray(L, float),
                            U=np.asarray(U, float), dominance=dominance,
                            rank_min=rank_min, rank_max=rank_max, point_rank=pr,
                            reference=ref, table=table)


def _pairwise_diff_stats(Y: np.ndarray):
    """Return (theta, D) where theta_m = mean_i Y_{m,i} and D[m,j,i] need not be
    materialized; instead per-instance centered contributions are returned for the
    multiplier bootstrap. Returns theta and the (M, n) centered matrix."""
    theta = Y.mean(axis=1)
    Yc = Y - theta[:, None]                 # centered per model
    return theta, Yc


# ------------------------------------------------------------------- Mogstad maxT
def mogstad_partial_order(data, alpha: float = 0.05, n_boot: int = 1000,
                          seed: int = 0) -> PartialOrderCert:
    """Simultaneous rank confidence sets via a multiplier-bootstrap maxT band.

    For every ordered pair (m, j) the studentized difference
    ``t_{mj} = sqrt(n)(theta_m - theta_j) / s_{mj}`` (with ``s_{mj}`` the s.d. of the
    per-instance difference ``Y_{m,i}-Y_{j,i}``) is compared to a single critical
    value ``c_alpha`` = the ``1-alpha`` quantile of ``max_{m!=j} |t*_{mj}|`` under a
    Gaussian multiplier bootstrap that shares one weight per instance across all
    pairs (so the shared-instance dependence is respected). Dominance ``m > j`` is
    certified iff ``t_{mj} > c_alpha``. Targets the raw/public score.
    """
    rng = np.random.default_rng(seed)
    Y = data.Y.astype(float)
    M, n = Y.shape
    theta = Y.mean(axis=1)

    # per-instance pair differences are d^{mj}_i = Y_{m,i} - Y_{j,i}; centered.
    # s_{mj}^2 = var_i(d^{mj}); skip degenerate (s=0) pairs (handled as no-cert).
    idx = np.array([(m, j) for m in range(M) for j in range(M) if m != j])
    mm, jj = idx[:, 0], idx[:, 1]
    Dc = (Y[mm] - Y[jj])                       # (P, n)
    dbar = Dc.mean(axis=1)                      # (P,) = theta_m - theta_j
    Dcc = Dc - dbar[:, None]                    # centered
    s = np.sqrt((Dcc ** 2).mean(axis=1))        # (P,)
    s_safe = np.where(s > 1e-12, s, np.inf)
    t = np.sqrt(n) * dbar / s_safe              # studentized (P,)

    # multiplier bootstrap: one xi_i ~ N(0,1) per instance, shared across pairs
    XI = rng.standard_normal((n_boot, n))       # (B, n)
    # t*_{p} = (1/sqrt(n)) sum_i xi_i * Dcc[p,i] / s_p
    boot = (XI @ Dcc.T) / (np.sqrt(n) * s_safe[None, :])   # (B, P)
    maxabs = np.nanmax(np.abs(boot), axis=1)               # (B,)
    c_alpha = float(np.quantile(maxabs, 1 - alpha))

    dom_flat = t > c_alpha
    dominance = np.zeros((M, M), dtype=bool)
    dominance[mm, jj] = dom_flat

    # report endpoints as the simultaneous per-model score band (for display)
    se = np.sqrt(theta * (1 - theta) / n)
    L = np.clip(theta - c_alpha * se, 0, 1)
    U = np.clip(theta + c_alpha * se, 0, 1)
    return _cert_from_dominance(data.models, dominance, L, U, theta)


# ------------------------------------------------------- Rank-Intervals (Holm FWER)
def rank_intervals_partial_order(data, alpha: float = 0.05) -> PartialOrderCert:
    """FWER rank intervals via a Holm step-down over studentized pairwise tests.

    Each directed pair (m, j) gets a one-sided studentized statistic
    ``t_{mj} = sqrt(n)(theta_m-theta_j)/s_{mj}`` with normal p-value
    ``p_{mj}=1-Phi(t_{mj})``; Holm's step-down on the ``M(M-1)`` p-values controls
    the family-wise error of the certified dominance set at ``alpha`` (so the
    induced rank intervals are FWER-valid). Targets the raw score; finite-sample
    behaviour matches the conformal Rank-Intervals construction in the regimes the
    bake-off probes (binary outcomes, moderate n).
    """
    from scipy.stats import norm

    Y = data.Y.astype(float)
    M, n = Y.shape
    theta = Y.mean(axis=1)

    idx = np.array([(m, j) for m in range(M) for j in range(M) if m != j])
    mm, jj = idx[:, 0], idx[:, 1]
    Dc = Y[mm] - Y[jj]
    dbar = Dc.mean(axis=1)
    s = np.sqrt(((Dc - dbar[:, None]) ** 2).mean(axis=1))
    s_safe = np.where(s > 1e-12, s, np.inf)
    t = np.sqrt(n) * dbar / s_safe
    p = norm.sf(t)                              # one-sided p-value for m > j

    # Holm step-down: sort p ascending; reject p_(k) while p_(k) <= alpha/(P-k)
    P = len(p)
    order = np.argsort(p)
    thresh = alpha / (P - np.arange(P))
    passed = p[order] <= thresh
    # Holm: stop at first failure
    if not passed.all():
        stop = np.argmin(passed)               # first False
        passed[stop:] = False
    reject = np.zeros(P, dtype=bool)
    reject[order] = passed

    dominance = np.zeros((M, M), dtype=bool)
    dominance[mm, jj] = reject

    z = norm.ppf(1 - alpha / (2 * M))           # Bonferroni band for display
    se = np.sqrt(theta * (1 - theta) / n)
    L = np.clip(theta - z * se, 0, 1)
    U = np.clip(theta + z * se, 0, 1)
    return _cert_from_dominance(data.models, dominance, L, U, theta)


# ------------------------------------------------------------------ PPI-Ranking
def ppi_ranking_partial_order(data, audit_df: pd.DataFrame, alpha: float = 0.05,
                              fp_fallback: float = 0.0) -> PartialOrderCert:
    """Prediction-powered ranking with a simultaneous Bonferroni-normal band.

    Per model, the PPI estimate rectifies the cheap pass label ``Y`` against the
    audited gold correctness ``Z``: with ``fp_m`` the audited false-positive rate
    among passes, the debiased score is ``theta_ppi_m = raw_m (1 - fp_m)`` and the
    PPI sandwich variance is
    ``raw_m(1-raw_m)/n + raw_m^2 fp_m(1-fp_m)/N_audit_m``. A Bonferroni-normal band
    over the ``2M`` endpoints gives simultaneous intervals; dominance ``m > j`` is
    certified iff ``L_ppi_m > U_ppi_j``. PPI debiases the weak oracle but not
    contamination, so it under-covers the clean estimand under contamination.

    ``audit_df`` columns: ``model``, ``instance_id``, ``z`` (1=correct) for audited
    passing patches.
    """
    from scipy.stats import norm

    Y = data.Y.astype(float)
    M, n = Y.shape
    raw = Y.mean(axis=1)
    by_model = {m: g for m, g in audit_df.groupby("model")} if len(audit_df) else {}

    fp = np.full(M, fp_fallback, dtype=float)
    Naud = np.zeros(M, dtype=float)
    for a, name in enumerate(data.models):
        g = by_model.get(name)
        if g is not None and len(g):
            z = g["z"].to_numpy().astype(float)
            fp[a] = float(np.mean(1.0 - z))     # FP rate among audited passes
            Naud[a] = len(z)

    theta_ppi = raw * (1.0 - fp)
    var = raw * (1 - raw) / n + (raw ** 2) * fp * (1 - fp) / np.where(Naud > 0, Naud, np.inf)
    se = np.sqrt(np.clip(var, 0, None))
    z_b = norm.ppf(1 - alpha / (2 * M))
    L = np.clip(theta_ppi - z_b * se, 0, 1)
    U = np.clip(theta_ppi + z_b * se, 0, 1)

    dominance = L[:, None] > U[None, :]
    np.fill_diagonal(dominance, False)
    return _cert_from_dominance(data.models, dominance, L, U, theta_ppi)
