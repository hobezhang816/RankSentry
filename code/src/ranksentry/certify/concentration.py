"""Finite-sample concentration bounds for means of bounded random variables.

All estimands in RankSentry are means of per-instance quantities living in [0, 1]
(e.g. Y_{m,i}, Y_{m,i}(1 - u_{m,i})), so one-sided confidence bounds on
such means are needed. Four families are provided, in increasing tightness /
decreasing generality:

* Hoeffding              -- distribution-free, ignores variance (loosest).
* Empirical Bernstein    -- Maurer & Pontil (2009); variance-adaptive, the
                            finite-sample workhorse used by default.
* Clopper-Pearson        -- exact for a *binomial* count (audited FP counts).
* Betting / WSR          -- Waudby-Smith & Ramdas (2023); tightest in practice
                            for bounded means, via a hedged capital process.

Convention: a function returning a *radius* gives a one-sided half-width ``r``
such that, with probability >= 1 - delta, the true mean satisfies
``mean - r <= E[X]`` (lower) or ``E[X] <= mean + r`` (upper). For a two-sided
1 - alpha interval, call with ``delta = alpha / 2`` on each side.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

__all__ = [
    "hoeffding_radius",
    "empirical_bernstein_radius",
    "clopper_pearson_interval",
    "wsr_interval",
    "mean_bound",
    "MeanInterval",
]


@dataclass(frozen=True)
class MeanInterval:
    """A confidence interval/bound on a [0,1]-valued mean."""

    lo: float
    hi: float
    point: float
    method: str

    def clip(self) -> "MeanInterval":
        return MeanInterval(
            lo=float(np.clip(self.lo, 0.0, 1.0)),
            hi=float(np.clip(self.hi, 0.0, 1.0)),
            point=float(np.clip(self.point, 0.0, 1.0)),
            method=self.method,
        )


# --------------------------------------------------------------------------- #
# Hoeffding
# --------------------------------------------------------------------------- #
def hoeffding_radius(n: int, delta: float, two_sided: bool = False) -> float:
    """One- or two-sided Hoeffding radius for the mean of n iid [0,1] variables.

    One-sided: P(mean - E[X] >= r) <= delta  with  r = sqrt(ln(1/delta) / (2n)).
    Two-sided uses ln(2/delta).
    """
    if n <= 0:
        return 1.0
    num = np.log((2.0 if two_sided else 1.0) / delta)
    return float(np.sqrt(num / (2.0 * n)))


# --------------------------------------------------------------------------- #
# Empirical Bernstein (Maurer & Pontil 2009, Thm 4/11)
# --------------------------------------------------------------------------- #
def empirical_bernstein_radius(var: float, n: int, delta: float) -> float:
    """One-sided empirical-Bernstein radius (Maurer & Pontil, 2009).

    With probability >= 1 - delta,
        E[X] <= mean + sqrt(2 * V_n * ln(2/delta) / n) + 7 ln(2/delta) / (3(n-1)),
    where ``V_n`` is the (unbiased, ddof=1) sample variance. The ``ln(2/delta)``
    already accounts for the internal union of the mean- and variance-deviation
    events, so this is a genuine one-sided bound at level ``delta``. By symmetry
    the same radius gives the lower bound ``E[X] >= mean - r``.
    """
    if n <= 1:
        # Fall back to Hoeffding (variance undefined for n=1).
        return hoeffding_radius(max(n, 1), delta, two_sided=False)
    var = max(float(var), 0.0)
    ln = np.log(2.0 / delta)
    return float(np.sqrt(2.0 * var * ln / n) + 7.0 * ln / (3.0 * (n - 1)))


# --------------------------------------------------------------------------- #
# Clopper-Pearson exact binomial interval
# --------------------------------------------------------------------------- #
def clopper_pearson_interval(k: int, n: int, alpha: float, side: str = "two") -> MeanInterval:
    """Exact Clopper-Pearson interval for a Binomial(n, p) success count ``k``.

    side="two"  -> [Beta^{-1}(a/2; k, n-k+1), Beta^{-1}(1-a/2; k+1, n-k)]
    side="lower"-> lower confidence bound at level alpha, hi=1
    side="upper"-> upper confidence bound at level alpha, lo=0
    """
    if n <= 0:
        return MeanInterval(0.0, 1.0, 0.0, "clopper_pearson")
    k = int(k)
    point = k / n
    if side == "two":
        a_lo = a_hi = alpha / 2.0
    elif side == "lower":
        a_lo, a_hi = alpha, None
    elif side == "upper":
        a_lo, a_hi = None, alpha
    else:
        raise ValueError(f"unknown side {side!r}")

    lo = 0.0
    hi = 1.0
    if a_lo is not None and k > 0:
        lo = float(stats.beta.ppf(a_lo, k, n - k + 1))
    if a_hi is not None and k < n:
        hi = float(stats.beta.ppf(1.0 - a_hi, k + 1, n - k))
    return MeanInterval(lo, hi, point, "clopper_pearson")


# --------------------------------------------------------------------------- #
# Betting / Waudby-Smith & Ramdas (2023) hedged-capital interval (fixed n)
# --------------------------------------------------------------------------- #
def _wsr_log_capitals(x: np.ndarray, alpha: float, grid: np.ndarray, c: float):
    """Return (logK_plus, logK_minus) over the grid for the WSR capital process.

    K_plus tests against means below m (evidence that E[X] > m); K_minus tests
    against means above m. Predictable plug-in mean/variance with a (1/2, 1/4)
    prior; betting fractions truncated to ``c`` for numerical safety.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    t = np.arange(1, n + 1)
    csum = np.cumsum(x)
    mu_hat = (0.5 + csum) / (t + 1.0)               # mu_hat[t], t=1..n
    mu_prev = np.concatenate([[0.5], mu_hat[:-1]])   # predictable mean
    resid2 = (x - mu_prev) ** 2
    s2 = (0.25 + np.cumsum(resid2)) / (t + 1.0)
    s2_prev = np.concatenate([[0.25], s2[:-1]])      # predictable variance
    lam = np.sqrt(2.0 * np.log(2.0 / alpha) / np.maximum(s2_prev, 1e-12) / n)

    logKp = np.empty(grid.size)
    logKm = np.empty(grid.size)
    for gi, m in enumerate(grid):
        lam_p = np.minimum(lam, c / max(m, 1e-12))
        lam_m = np.minimum(lam, c / max(1.0 - m, 1e-12))
        logKp[gi] = np.sum(np.log1p(lam_p * (x - m)))
        logKm[gi] = np.sum(np.log1p(-lam_m * (x - m)))
    return logKp, logKm


def wsr_interval(
    x: np.ndarray,
    alpha: float,
    side: str = "two",
    grid_size: int = 1000,
    c: float = 0.5,
) -> MeanInterval:
    """Waudby-Smith & Ramdas betting confidence interval for a [0,1] mean.

    Constructs the set of means ``m`` not rejected by the hedged capital process
    at level alpha and returns its extent. ``side`` selects two-sided (hedged),
    "lower" (K_plus only) or "upper" (K_minus only).
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return MeanInterval(0.0, 1.0, 0.0, "betting")
    point = float(x.mean())
    grid = np.linspace(1e-4, 1 - 1e-4, grid_size)
    logKp, logKm = _wsr_log_capitals(x, alpha, grid, c)
    thresh = np.log(1.0 / alpha)
    if side == "two":
        # hedged capital: 0.5 K+ + 0.5 K- < 1/alpha
        logKh = np.logaddexp(logKp, logKm) - np.log(2.0)
        keep = logKh < thresh
    elif side == "lower":
        keep = logKp < thresh
    elif side == "upper":
        keep = logKm < thresh
    else:
        raise ValueError(f"unknown side {side!r}")
    if not keep.any():
        return MeanInterval(point, point, point, "betting")
    lo = float(grid[keep][0])
    hi = float(grid[keep][-1])
    if side == "lower":
        hi = 1.0
    elif side == "upper":
        lo = 0.0
    return MeanInterval(lo, hi, point, "betting")


# --------------------------------------------------------------------------- #
# Unified dispatcher
# --------------------------------------------------------------------------- #
def mean_bound(
    values: np.ndarray,
    delta: float,
    method: str = "eb",
    direction: str = "two",
) -> MeanInterval:
    """Confidence bound on the mean of ``values`` (each in [0,1]).

    Parameters
    ----------
    values:
        1-D array of per-instance values in [0, 1].
    delta:
        Miscoverage. For ``direction='two'`` this is the *total* two-sided
        miscoverage (split delta/2 per side). For one-sided it is the
        one-sided miscoverage.
    method:
        "hoeffding" | "eb" | "clopper_pearson" | "betting".
        ``clopper_pearson`` requires binary {0,1} ``values``.
    direction:
        "two" | "lower" | "upper".
    """
    x = np.asarray(values, dtype=float)
    n = x.size
    if n == 0:
        return MeanInterval(0.0, 1.0, 0.0, method)
    point = float(x.mean())

    if method == "clopper_pearson":
        if not np.isin(np.unique(x), (0.0, 1.0)).all():
            raise ValueError("clopper_pearson requires binary values")
        return clopper_pearson_interval(int(x.sum()), n, delta, side=direction).clip()

    if method == "betting":
        return wsr_interval(x, delta if direction != "two" else delta, side=direction).clip()

    # Hoeffding / empirical-Bernstein operate via a symmetric radius.
    side_delta = delta if direction != "two" else delta / 2.0
    if method == "hoeffding":
        r = hoeffding_radius(n, side_delta, two_sided=False)
    elif method == "eb":
        var = float(np.var(x, ddof=1)) if n > 1 else 0.0
        r = empirical_bernstein_radius(var, n, side_delta)
    else:
        raise ValueError(f"unknown method {method!r}")

    lo = point - r if direction in ("two", "lower") else 0.0
    hi = point + r if direction in ("two", "upper") else 1.0
    return MeanInterval(lo, hi, point, method).clip()
