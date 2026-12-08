"""Contamination inflation bounds c_{m,s} >= theta^public_{m,s} - theta^clean_{m,s}.

Identification strategy (matched fresh-vs-stale): for each model m, compare its
resolve rate on stale/leaked instances against matched fresh instances (matched
within repo to control composition), per the LiveCodeBench / SWE-bench-Live /
SWE-rebench decontamination idea. The inflation estimate

    c_m = max(0, theta^stale_m - theta^fresh_m)

is turned into a one-sided upper bound by adding finite-sample slack (empirical
Bernstein on each mean), so c_m upper-bounds the true contamination gap with
prob >= 1 - delta. When fresh references are unavailable (no identification),
:func:`sensitivity_grid` sweeps a fixed inflation c in {0, 0.02, ..., 0.30}.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ranksentry.certify import concentration as conc
from ranksentry.contamination.strata_assign import assign_contamination_strata

__all__ = ["ContaminationBounds", "compute_contamination_bounds", "sensitivity_grid"]


@dataclass
class ContaminationBounds:
    c: np.ndarray             # (M, n) per-cell inflation upper bound (>=0)
    per_model: pd.DataFrame
    method: str
    delta: float


def _matched_gap(Y_m, leak_m, fresh_m, repo, delta):
    """Repo-matched (stale - fresh) gap for one model, with EB upper slack."""
    repos = np.asarray(repo)
    stale_idx = np.where(leak_m)[0]
    if stale_idx.size == 0:
        return 0.0, 0.0
    gaps, weights = [], []
    for r in np.unique(repos[stale_idx]):
        s_sel = leak_m & (repos == r)
        f_sel = fresh_m & (repos == r)
        ns, nf = s_sel.sum(), f_sel.sum()
        if ns == 0:
            continue
        th_s = Y_m[s_sel].mean()
        if nf > 0:
            th_f = Y_m[f_sel].mean()
        else:
            # no fresh match in this repo: fall back to overall fresh rate
            if fresh_m.sum() > 0:
                th_f = Y_m[fresh_m].mean()
            else:
                th_f = th_s  # no identification -> zero gap contribution
        gaps.append(th_s - th_f)
        weights.append(ns)
    if not gaps:
        return 0.0, 0.0
    weights = np.asarray(weights, dtype=float)
    point = float(np.average(gaps, weights=weights))
    # finite-sample slack: EB upper on the stale mean + EB upper on the fresh mean
    ns_tot = int(leak_m.sum())
    nf_tot = int(fresh_m.sum())
    var_s = float(np.var(Y_m[leak_m], ddof=1)) if ns_tot > 1 else 0.25
    rad_s = conc.empirical_bernstein_radius(var_s, ns_tot, delta / 2)
    rad_f = 0.0
    if nf_tot > 1:
        var_f = float(np.var(Y_m[fresh_m], ddof=1))
        rad_f = conc.empirical_bernstein_radius(var_f, nf_tot, delta / 2)
    upper = max(0.0, point) + rad_s + rad_f
    return max(0.0, point), float(min(1.0, upper))


def compute_contamination_bounds(
    data,
    *,
    method: str = "fresh_vs_stale",
    delta: float = 0.05 / 3,
    fixed_c: float | None = None,
    conservative: bool = False,
    strata=None,
) -> ContaminationBounds:
    """Estimate the (M, n) contamination inflation matrix ``c``.

    method:
        "none"          -> c = 0 everywhere.
        "fixed"         -> c = fixed_c on leaked cells, 0 on fresh cells.
        "fresh_vs_stale"-> matched stale-minus-fresh gap per model on leaked
                           cells, 0 on fresh cells.

    conservative:
        If True, ``c`` is a one-sided upper bound on the inflation (gap +
        finite-sample empirical-Bernstein slack), giving a guaranteed
        contamination over-correction. If False (default), ``c`` is the plug-in
        point gap (clipped >= 0) and the single simultaneous radius ``eps_m`` in
        the interval module absorbs the sampling noise -- much tighter, at the
        cost of contamination-estimation noise being only second-order.
    """
    M, n = data.Y.shape
    Y = data.Y.astype(float)
    if strata is None:
        strata = assign_contamination_strata(data)
    leak, fresh = strata.leak_mask, strata.fresh_mask
    c = np.zeros((M, n), dtype=float)

    if method == "none":
        return ContaminationBounds(c, pd.DataFrame(), method, delta)

    if method == "fixed":
        if fixed_c is None:
            raise ValueError("method='fixed' requires fixed_c")
        c[leak] = float(fixed_c)
        rows = [{"model": data.models[m], "c_bound": float(fixed_c),
                 "n_leak": int(leak[m].sum())} for m in range(M)]
        return ContaminationBounds(c, pd.DataFrame(rows), method, delta)

    if method == "fresh_vs_stale":
        repo = (data.instance_meta["repo"].astype(str).to_numpy()
                if "repo" in data.instance_meta.columns else np.array(["all"] * n))
        delta_each = delta / max(M, 1)  # Bonferroni across models
        rows = []
        for m in range(M):
            point, upper = _matched_gap(Y[m], leak[m], fresh[m], repo, delta_each)
            applied = upper if conservative else max(0.0, point)
            c[m, leak[m]] = applied
            rows.append({"model": data.models[m], "gap_point": point, "c_upper": upper,
                         "c_bound": applied, "n_leak": int(leak[m].sum()),
                         "n_fresh": int(fresh[m].sum())})
        return ContaminationBounds(c, pd.DataFrame(rows), method, delta)

    raise ValueError(f"unknown method {method!r}")


def sensitivity_grid(grid=None) -> list[float]:
    """Default contamination sensitivity grid c in {0, 0.02, ..., 0.30}."""
    if grid is not None:
        return list(grid)
    return [round(x, 2) for x in np.arange(0.0, 0.301, 0.02)]
