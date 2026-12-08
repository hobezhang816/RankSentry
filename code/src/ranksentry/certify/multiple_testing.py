"""Simultaneous-coverage / multiple-testing machinery.

RankSentry's main theorem requires that the per-model clean intervals ``I_m`` hold
*simultaneously*: Pr(forall m: theta_m^clean in I_m) >= 1 - alpha. Each model
contributes two one-sided events (lower endpoint L_m, upper endpoint U_m), so a
family of ``2M`` one-sided events must be controlled.

Two routes are provided:

* **Union-bound (Bonferroni / Sidak)** -- distribution-free and finite-sample
  valid when paired with empirical-Bernstein/Hoeffding/Clopper-Pearson radii.
  This is the default that the theorem is proved against.
* **maxT multiplier bootstrap** (Chernozhukov-Chetverikov-Kato 2013) -- exploits
  the joint dependence of the per-model statistics for a much tighter (but
  asymptotic) simultaneous critical value.

Holm / Bonferroni p-value adjustment is also exposed for the *test-based*
dominance ablation.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "per_event_delta",
    "bonferroni_adjust",
    "holm_reject",
    "maxt_critical_value",
]


def per_event_delta(alpha: float, n_events: int, method: str = "bonferroni") -> float:
    """Per-event miscoverage so the family of ``n_events`` holds at level ``alpha``.

    bonferroni: alpha / n_events     (union bound, any dependence)
    sidak:      1 - (1-alpha)^(1/n_events)   (slightly tighter, independence)
    none:       alpha                (single event / already simultaneous)
    """
    if n_events <= 0:
        return alpha
    if method == "bonferroni":
        return alpha / n_events
    if method == "sidak":
        return 1.0 - (1.0 - alpha) ** (1.0 / n_events)
    if method == "none":
        return alpha
    raise ValueError(f"unknown method {method!r}")


def bonferroni_adjust(pvals: np.ndarray) -> np.ndarray:
    """Bonferroni-adjusted p-values = min(1, m * p)."""
    p = np.asarray(pvals, dtype=float)
    return np.minimum(1.0, p * p.size)


def holm_reject(pvals: np.ndarray, alpha: float) -> np.ndarray:
    """Holm (1979) step-down. Return a boolean array of rejections at FWER alpha."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    reject = np.zeros(m, dtype=bool)
    for rank, idx in enumerate(order):
        thresh = alpha / (m - rank)
        if p[idx] <= thresh:
            reject[idx] = True
        else:
            break  # step-down: stop at first non-rejection
    return reject


def maxt_critical_value(
    contrib: np.ndarray,
    alpha: float,
    n_boot: int = 2000,
    seed: int = 0,
    two_sided: bool = True,
) -> tuple[float, np.ndarray]:
    """maxT multiplier-bootstrap simultaneous critical value.

    Given per-model, per-instance contributions ``contrib`` of shape ``(M, n)``
    (e.g. the per-instance values whose mean is the estimand for each model),
    bootstrap the distribution of the max studentized deviation
    ``T = max_m |sqrt(n) (mean_m^boot - mean_m) / sd_m|`` using iid N(0,1)
    multipliers shared across models (Chernozhukov-Chetverikov-Kato). Returns
    ``(c_alpha, se)`` where ``se`` is the per-model standard error
    ``sd_m / sqrt(n)`` and ``c_alpha`` is such that bands ``mean_m +/- c_alpha*se_m``
    cover simultaneously at level ``1 - alpha``.
    """
    V = np.asarray(contrib, dtype=float)
    if V.ndim != 2:
        raise ValueError("contrib must be (M, n)")
    M, n = V.shape
    mean = V.mean(axis=1, keepdims=True)
    centered = V - mean
    sd = centered.std(axis=1, ddof=1)
    sd = np.where(sd < 1e-12, 1e-12, sd)
    se = sd / np.sqrt(n)

    rng = np.random.default_rng(seed)
    maxima = np.empty(n_boot)
    # T_m^b = (1/sqrt(n)) sum_i xi_i centered_{m,i} / sd_m
    for b in range(n_boot):
        xi = rng.standard_normal(n)
        boot = (centered @ xi) / (np.sqrt(n) * sd)  # shape (M,)
        maxima[b] = np.max(np.abs(boot)) if two_sided else np.max(boot)
    c_alpha = float(np.quantile(maxima, 1.0 - alpha))
    return c_alpha, se
