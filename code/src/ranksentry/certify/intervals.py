"""Assemble per-model clean-performance intervals I_m = [L_m, U_m].

For each model m, with Y_{m,i} the official pass indicator and the per-instance
upper bounds u_{m,i} (weak-oracle false-positive rate) and c_{m,i} (contamination
inflation), define

    r_hat_m   = n^{-1} sum_i Y_{m,i}                                  (raw score)
    a_minus_m = n^{-1} sum_i Y_{m,i} (1 - u_{m,i})                    (weak-oracle LB)
    a_plus_m  = n^{-1} sum_i [Y_{m,i}(1 - u^-_{m,i}) + v_{m,i}(1 - Y_{m,i})]  (ceiling UB)
                # u^- (u_lower) deflates the ceiling for FP-heavy agents; v_{m,i} bounds
                # Pr(Z=1|Y=0) (failure-is-correct), both default to 0.

    L_m = max(0, lcb_delta( Y_{m,i}(1-u_{m,i}) - c_{m,i} ))
    U_m = min(1, ucb_delta( Y_{m,i}+v_{m,i}(1-Y_{m,i}) ) - mean_i c^-_{m,i})

The confidence radii are obtained from the concentration module at a per-event
level ``delta`` chosen by the multiple-testing module so that all ``2M`` one-sided
endpoints hold simultaneously at level ``1 - alpha``:

    Pr( forall m :  theta_m^clean in [L_m, U_m] ) >= 1 - alpha.

This is the object the certified partial order / rank confidence sets are built on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ranksentry.certify import concentration as conc
from ranksentry.certify import multiple_testing as mt
from ranksentry.data.schema import LeaderboardData

__all__ = ["CleanIntervals", "compute_clean_intervals"]


@dataclass
class CleanIntervals:
    """Simultaneous clean-performance intervals for all models."""

    models: list[str]
    L: np.ndarray            # lower endpoints, shape (M,)
    U: np.ndarray            # upper endpoints, shape (M,)
    alpha: float
    concentration: str
    simultaneity: str
    table: pd.DataFrame      # per-model breakdown (raw, a_minus, a_plus, L, U, eps_*)

    @property
    def M(self) -> int:
        return len(self.models)


def _as_matrix(arr, M: int, n: int, name: str) -> np.ndarray:
    if arr is None:
        return np.zeros((M, n), dtype=float)
    a = np.asarray(arr, dtype=float)
    if a.shape == (M, n):
        return np.clip(a, 0.0, 1.0)
    if a.shape == (n,):  # broadcast a per-instance vector across models
        return np.clip(np.broadcast_to(a, (M, n)).copy(), 0.0, 1.0)
    raise ValueError(f"{name} must have shape (M={M}, n={n}) or (n,); got {a.shape}")


def compute_clean_intervals(
    data: LeaderboardData,
    u: np.ndarray | None = None,
    c: np.ndarray | None = None,
    *,
    u_lower: np.ndarray | None = None,
    v: np.ndarray | None = None,
    c_minus: np.ndarray | None = None,
    alpha: float = 0.05,
    concentration: str = "eb",
    simultaneity: str = "bonferroni",
    contam_mode: str = "subtract",
    fresh_mask: np.ndarray | None = None,
    maxt_boot: int = 2000,
    maxt_seed: int = 0,
) -> CleanIntervals:
    """Build simultaneous clean intervals.

    Parameters
    ----------
    data:
        LeaderboardData with the (M, n) outcome matrix.
    u, c, v, c_minus:
        (M, n) (or (n,)) arrays of weak-oracle FP upper bound, contamination
        inflation upper bound, false-negative rate, and contamination lower
        bound. Each defaults to zeros (i.e. that correction is disabled).
    alpha:
        Target simultaneous miscoverage.
    concentration:
        "eb" | "hoeffding" | "betting" | "clopper_pearson". Clopper-Pearson is
        only exact for the uncorrected (binary) case; if u/c/v make the
        per-instance values non-binary it falls back to empirical Bernstein.
    simultaneity:
        "bonferroni" | "sidak" | "maxt" | "none".
    contam_mode:
        How contamination enters the lower bound.
        "subtract"   -- spec formula: f = Y(1-u) - c over all instances (use the
                        conservative one-sided ``c`` for a guaranteed bound, or a
                        fixed grid value for sensitivity curves).
        "fresh_only" -- estimate the lower bound on fresh (uncontaminated) cells
                        only: E[Y(1-u)|fresh] <= theta_clean with no contamination
                        bias and a clean [0,1] range. Requires ``fresh_mask``.
                        This is the finite-sample-valid default for real runs.
        "none"       -- no contamination handling (f = Y(1-u) over all cells).
    fresh_mask:
        (M, n) bool mask of fresh cells, required for contam_mode="fresh_only".
    """
    Y = data.Y.astype(float)
    M, n = Y.shape
    U_ = _as_matrix(u, M, n, "u")
    UL = _as_matrix(u_lower, M, n, "u_lower")
    C = _as_matrix(c, M, n, "c")
    V = _as_matrix(v, M, n, "v")
    Cm = _as_matrix(c_minus, M, n, "c_minus")

    if contam_mode == "fresh_only" and fresh_mask is None:
        raise ValueError("contam_mode='fresh_only' requires fresh_mask")
    if contam_mode in ("fresh_only", "none"):
        C = np.zeros((M, n), dtype=float)

    raw = Y.mean(axis=1)
    cbar = C.mean(axis=1)
    cmbar = Cm.mean(axis=1)

    # Per-instance composite contributions.
    f = Y * (1.0 - U_) - C            # lower contribution; mean = a_minus - cbar
    # upper: theta_clean <= theta_public ~= E[Y](1 - FP); a LOWER FP bound (u_lower)
    # deflates the upper bound for FP-heavy agents.
    g = Y * (1.0 - UL) + V * (1.0 - Y)   # in [0, 1]

    a_minus = np.empty(M)
    a_plus = np.empty(M)
    L = np.empty(M)
    Uu = np.empty(M)
    eps_lo = np.empty(M)
    eps_hi = np.empty(M)

    if simultaneity == "maxt":
        # Joint critical value over all 2M one-sided endpoints (lower: f, upper: g).
        if contam_mode == "fresh_only":
            # restrict the lower contribution to fresh cells per model (zero-fill
            # contaminated cells does not affect the bootstrap on fresh entries)
            f = np.where(fresh_mask, f, np.nan)
        stacked = np.vstack([np.nan_to_num(f, nan=0.0), g])
        c_alpha, se = mt.maxt_critical_value(
            stacked, alpha, n_boot=maxt_boot, seed=maxt_seed, two_sided=True
        )
        se_f, se_g = se[:M], se[M:]
        eps_lo = c_alpha * se_f
        eps_hi = c_alpha * se_g
        a_minus = np.nanmean(np.where(fresh_mask, f, np.nan), axis=1) if contam_mode == "fresh_only" else f.mean(axis=1)
        a_plus = g.mean(axis=1)
        L = np.clip(a_minus - eps_lo, 0.0, 1.0)
        Uu = np.clip(a_plus - cmbar + eps_hi, 0.0, 1.0)
    else:
        delta = mt.per_event_delta(alpha, 2 * M, method=simultaneity)

        def _safe_method(vals: np.ndarray) -> str:
            # Clopper-Pearson is only valid for a binary {0,1} sample.
            if concentration == "clopper_pearson" and not set(np.unique(vals)).issubset({0.0, 1.0}):
                return "eb"
            return concentration

        for m in range(M):
            if contam_mode == "fresh_only":
                sel = fresh_mask[m]
                fm = f[m][sel] if sel.any() else f[m]
                gm = g[m][sel] if sel.any() else g[m]
            else:
                fm = f[m]
                gm = g[m]
            a_minus[m] = fm.mean()
            a_plus[m] = gm.mean()
            if fm.min() >= 0.0:
                # f in [0, 1]: bound the mean directly (preserves binary CP path).
                f_lo = conc.mean_bound(fm, delta, method=_safe_method(fm), direction="lower")
                lcb_f = f_lo.lo
            else:
                # f in [-1, 1] (contamination subtracted): map to [0,1], bound, unmap.
                mapped = (fm + 1.0) / 2.0
                f_lo = conc.mean_bound(mapped, delta, method=_safe_method(mapped), direction="lower")
                lcb_f = 2.0 * f_lo.lo - 1.0
            g_hi = conc.mean_bound(gm, delta, method=_safe_method(gm), direction="upper")
            eps_lo[m] = fm.mean() - lcb_f
            eps_hi[m] = g_hi.hi - gm.mean()
            L[m] = max(0.0, lcb_f)
            Uu[m] = min(1.0, g_hi.hi - cmbar[m])

    table = pd.DataFrame(
        {
            "model": data.models,
            "raw_score": raw,
            "a_minus": a_minus,
            "a_plus": a_plus,
            "cbar": cbar,
            "L": L,
            "U": Uu,
            "eps_lo": eps_lo,
            "eps_hi": eps_hi,
            "width": Uu - L,
        }
    ).set_index("model")

    return CleanIntervals(
        models=list(data.models),
        L=L,
        U=Uu,
        alpha=alpha,
        concentration=concentration,
        simultaneity=simultaneity,
        table=table,
    )
