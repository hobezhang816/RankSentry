"""FDR-controlled certified selection: which agents provably clear a quality bar
tau (or sit in the true top-k) after debiasing weak-oracle + contamination bias.

Per agent m, H_m^0: theta_clean_m <= tau is tested with a betting e-value built on
the *debiased* per-instance contributions (so the test targets the CLEAN score,
not the inflated public score), then e-BH (Wang & Ramdas 2022) is applied, which controls
FDR under ARBITRARY dependence -- essential here, since all agents share the same
instances. The same procedure on RAW contributions is the naive baseline: it
controls FDR for the public score but over-selects under bias (the false selections
being the contaminated / weak-test-gaming agents).

Two complements:

* ``certified_reject_gate`` is the *dual* gate: it FDR-certifies which agents are
  provably BELOW the bar (a deployment no-go). It bets on the per-instance *ceiling*
  contributions g = Y(1-u^-), which need only the audit's FP LOWER bound u^-. An
  adversarial audit (e.g. SWE-ABS) that merely *detects* errors supplies a valid u^-
  for free (true FP >= detected FP), so the reject set is valid *without* Assumption
  A1 -- the assumption the admit set needs. (Raw Y is itself a valid, loose ceiling,
  so even u^-=0 controls the false-rejection FDR; the audit only adds power.)
* a ``clusters`` argument makes the betting e-value bet on per-CLUSTER block means
  (e.g. one SWE-bench repository = one block) instead of per-instance, so each e-value
  is a supermartingale over the *cluster* filtration and stays valid under arbitrary
  within-cluster dependence (the instances are not assumed independent inside a repo).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ranksentry.certify.concentration import mean_bound

__all__ = ["ev_mean_exceeds", "ev_mean_below", "e_bh", "certified_gate",
           "certified_reject_gate", "paired_dominance_certificate",
           "PairedContrast", "GateResult"]


def ev_mean_exceeds(x: np.ndarray, tau: float, lo: float = 0.0, hi: float = 1.0,
                    c_trunc: float = 0.9) -> float:
    """Betting e-value for H0: E[x] <= tau, with x in [lo, hi].

    Capital K_n = prod_i (1 + lambda_i (x_i - tau)), lambda_i >= 0 predictable and
    truncated so the capital stays positive. Under H0, E[K_n] <= 1 (an e-value);
    large K_n is evidence that E[x] > tau (the agent clears the bar).
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n == 0 or tau <= lo:
        return 1.0
    cap = c_trunc / max(tau - lo, 1e-9)            # keep 1 + lambda*(x-tau) > 0
    t = np.arange(1, n + 1)
    mid = 0.5 * (lo + hi)
    mu = (mid + np.cumsum(x)) / (t + 1.0)
    mu_prev = np.concatenate([[mid], mu[:-1]])      # predictable mean
    resid2 = (x - mu_prev) ** 2
    var = (((hi - lo) * 0.5) ** 2 + np.cumsum(resid2)) / (t + 1.0)
    var_prev = np.concatenate([[((hi - lo) * 0.5) ** 2], var[:-1]])
    lam = np.clip((mu_prev - tau) / (var_prev + 1e-9), 0.0, cap)   # Kelly-ish, one-sided
    return float(np.exp(np.sum(np.log1p(lam * (x - tau)))))


def ev_mean_below(x: np.ndarray, tau: float, lo: float = 0.0, hi: float = 1.0,
                  c_trunc: float = 0.9) -> float:
    """Betting e-value for H0: E[x] >= tau, with x in [lo, hi].

    The reflection of :func:`ev_mean_exceeds`: testing E[x] >= tau is testing
    E[-x] <= -tau on the reflected support [-hi, -lo]. Large output is evidence that
    E[x] < tau (the agent is provably below the bar). Used by the no-go reject gate
    on the ceiling contributions g = Y(1-u^-).
    """
    x = np.asarray(x, dtype=float)
    return ev_mean_exceeds(-x, -tau, -hi, -lo, c_trunc)


def _cluster_means(x: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Aggregate per-instance contributions x into per-cluster block means, in a fixed
    (sorted-cluster-id) order. Treating a cluster (e.g. a repo) as the unit makes the
    betting capital a supermartingale over the cluster filtration, valid under
    arbitrary within-cluster dependence."""
    cl = np.asarray(clusters)
    uniq = np.unique(cl)
    return np.array([x[cl == c].mean() for c in uniq], dtype=float)


def e_bh(evalues: np.ndarray, alpha: float) -> np.ndarray:
    """e-BH (Wang & Ramdas 2022): reject the k* largest e-values where
    k* = max{k : e_(k) >= M / (alpha * k)}. FDR <= alpha under arbitrary dependence."""
    e = np.asarray(evalues, dtype=float)
    M = e.size
    rej = np.zeros(M, dtype=bool)
    if M == 0:
        return rej
    order = np.argsort(-e)
    se = e[order]
    thr = M / (alpha * np.arange(1, M + 1))
    ok = np.where(se >= thr)[0]
    if ok.size:
        rej[order[: ok.max() + 1]] = True
    return rej


@dataclass
class GateResult:
    selected: np.ndarray      # boolean mask over models
    evalues: np.ndarray
    models: list
    tau: float
    alpha: float

    def selected_models(self) -> list:
        return [m for m, s in zip(self.models, self.selected) if s]


def _lower_contrib(data, u, c, contam_mode):
    M, n = data.Y.shape
    Y = data.Y.astype(float)
    U_ = np.zeros((M, n)) if u is None else np.clip(np.broadcast_to(u, (M, n)), 0, 1)
    if contam_mode == "subtract" and c is not None:
        C = np.clip(np.broadcast_to(c, (M, n)), 0, 1)
    else:
        C = np.zeros((M, n))
    return Y * (1.0 - U_) - C


def _upper_contrib(data, u_lower):
    """Per-instance ceiling contribution g = Y(1-u^-) (pass-necessary, v=0), an
    OVER-estimate of theta_clean when u^- <= true FP. Larger valid u^- => tighter
    ceiling => more no-go power, with no extra assumption."""
    M, n = data.Y.shape
    Y = data.Y.astype(float)
    UL = np.zeros((M, n)) if u_lower is None else np.clip(np.broadcast_to(u_lower, (M, n)), 0, 1)
    return Y * (1.0 - UL)


def certified_gate(data, tau: float, *, alpha: float = 0.05, u=None, c=None,
                   fresh_mask=None, contam_mode: str = "fresh_only",
                   clusters=None) -> GateResult:
    """FDR-controlled set of agents certified to have theta_clean > tau (admit).

    contam_mode "none" (raw, the naive baseline), "fresh_only" (debias on fresh
    cells), or "subtract" (debias via contamination subtraction). If ``clusters`` (an
    instance-length array of cluster ids, e.g. repo) is given, the e-value bets on
    per-cluster block means -- valid under arbitrary within-cluster dependence.
    """
    f = _lower_contrib(data, u, c, contam_mode)
    M, n = data.Y.shape
    ev = np.empty(M)
    for m in range(M):
        cl = None if clusters is None else np.asarray(clusters)
        if contam_mode == "fresh_only" and fresh_mask is not None and fresh_mask[m].any():
            mask = fresh_mask[m]
            xm, lo, hi = f[m][mask], 0.0, 1.0
            if cl is not None:
                cl = cl[mask]
        elif contam_mode == "subtract":
            xm, lo, hi = f[m], -1.0, 1.0
        else:
            xm, lo, hi = f[m], 0.0, 1.0
        if cl is not None:
            xm = _cluster_means(xm, cl)
        ev[m] = ev_mean_exceeds(xm, tau, lo, hi)
    return GateResult(e_bh(ev, alpha), ev, list(data.models), tau, alpha)


@dataclass
class PairedContrast:
    better: str               # candidate cleaner agent (lower raw score)
    worse: str                # candidate dirtier agent (higher raw score)
    point: float              # mean_i d_i  (debiased paired gap, B floor - A ceiling)
    lcb: float                # one-sided lower confidence bound on E[d]
    certified: bool           # lcb > 0  =>  better clean-dominates worse
    marginal_gap: float       # L_better - U_worse (the marginal L>U comparison)
    marginal_certified: bool  # marginal_gap > 0


def paired_dominance_certificate(
    y_better: np.ndarray,
    y_worse: np.ndarray,
    u_plus_better: float,
    u_minus_worse: float,
    *,
    alpha: float = 0.05,
    n_pairs: int = 1,
    method: str = "eb",
    c_better: float = 0.0,
    v_worse: float = 0.0,
    name_better: str = "B",
    name_worse: str = "A",
    L_better: float | None = None,
    U_worse: float | None = None,
) -> PairedContrast:
    """Paired ceiling-deflated *challenge* certificate that ``better`` clean-dominates
    ``worse`` on a shared instance set.

    Both agents are scored on the *same* instances ``i``; the per-instance
    contrast

        d_i = f_better,i  -  g_worse,i
            = [ Y_better,i (1 - u_plus_better) - c_better ]
              - [ Y_worse,i (1 - u_minus_worse) + v_worse (1 - Y_worse,i) ],

    so ``f`` is ``better``'s conservative clean *floor* contribution (uses the audit's
    FP *upper* bound ``u_plus`` -- Assumption A1) and ``g`` is ``worse``'s deflated
    clean *ceiling* contribution (uses only the FP *lower* bound ``u_minus``, which an
    adversarial audit supplies for free -- ceiling deflation). Because
    ``E[f_better] <= theta_better`` and ``E[g_worse] >= theta_worse``, ``E[d] > 0``
    implies ``theta_better > theta_worse``; it is certified iff a one-sided lower
    confidence bound ``LCB(mean d) > 0``.

    This is strictly tighter than comparing the marginal endpoints ``L_better > U_worse``:
    it spends a *single* confidence radius on the contrast (not the sum of two
    independent endpoint radii) and exploits the positive cross-agent correlation on
    shared instances (``Var(d) = Var(f)+Var(g)-2Cov < Var(f)+Var(g)``). The Bonferroni
    factor ``n_pairs`` is the number of *pre-registered* candidate pairs tested -- far
    smaller than the ``O(M^2)`` budget the global partial order pays.

    Validity is jointly conditional on the supplied audit bounds (caller is responsible
    for the audit-side level); the contrast LCB is taken at one-sided level
    ``(alpha/2)/n_pairs`` so that, with the audit event at the remaining ``alpha/2``,
    the pair certificate holds at level ``1 - alpha``.
    """
    yb = np.asarray(y_better, dtype=float)
    ya = np.asarray(y_worse, dtype=float)
    f = yb * (1.0 - float(u_plus_better)) - float(c_better)
    g = ya * (1.0 - float(u_minus_worse)) + float(v_worse) * (1.0 - ya)
    d = f - g                                   # each in [-1 - c, 1]
    # map d in [-1, 1] -> [0, 1] for the [0,1] mean_bound, then unmap the LCB
    lo, hi = -1.0, 1.0
    d01 = np.clip((d - lo) / (hi - lo), 0.0, 1.0)
    delta_c = (alpha / 2.0) / max(int(n_pairs), 1)
    iv = mean_bound(d01, delta_c, method=method, direction="lower")
    lcb = lo + (hi - lo) * iv.lo
    marg_gap = (float(L_better) - float(U_worse)
                if (L_better is not None and U_worse is not None) else float("nan"))
    return PairedContrast(
        better=name_better, worse=name_worse,
        point=float(d.mean()), lcb=float(lcb), certified=bool(lcb > 0.0),
        marginal_gap=marg_gap,
        marginal_certified=bool(marg_gap > 0.0) if marg_gap == marg_gap else False,
    )


def certified_reject_gate(data, tau: float, *, alpha: float = 0.05, u_lower=None,
                          clusters=None) -> GateResult:
    """FDR-controlled set of agents certified to have theta_clean < tau (a deployment
    NO-GO), controlling the false-rejection FDR.

    Bets on the ceiling contributions g = Y(1-u^-) via :func:`ev_mean_below`. Because
    g over-estimates theta_clean whenever u^- is a valid FP *lower* bound -- which an
    adversarial detect-only audit supplies for free -- this set is valid WITHOUT
    Assumption A1 (the assumption the admit gate needs). ``u_lower=None`` uses the raw
    ceiling g=Y (still valid, lower power); a positive valid u^- only adds power.
    ``clusters`` makes it cluster-robust, as in :func:`certified_gate`.
    """
    g = _upper_contrib(data, u_lower)
    M, n = data.Y.shape
    ev = np.empty(M)
    for m in range(M):
        xm = g[m]
        if clusters is not None:
            xm = _cluster_means(xm, np.asarray(clusters))
        ev[m] = ev_mean_below(xm, tau, 0.0, 1.0)
    return GateResult(e_bh(ev, alpha), ev, list(data.models), tau, alpha)
