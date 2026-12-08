"""Distribution-free upper bounds on the weak-oracle false-positive rate.

A stratified sample of *passing* patches (Y_{m,i}=1) is audited, observing
semantic-correctness labels Z. The target is a valid upper bound

    u_{m,s} >= Pr(Z_{m,i} = 0 | Y_{m,i} = 1, s(i) = s).

Three estimators:

* ``global``   -- one pooled bound for all cells.
* ``stratum``  -- a per-stratum bound (Clopper-Pearson upper or empirical
                  Bernstein), with the delta budget split Bonferroni-style across
                  strata so all bounds hold simultaneously; under-audited strata
                  fall back to the (also-valid) global bound.
* ``learned``  -- a calibrated risk model q_phi(features); the predicted
                  per-instance u is inflated by a scalar chosen on a held-out
                  calibration fold so that, with prob >= 1 - delta, the average
                  predicted u upper-bounds the realized FP rate (RCPS-style),
                  i.e. the bound stays *valid after calibration*.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ranksentry.certify import concentration as conc

__all__ = ["WeakOracleBounds", "compute_weak_oracle_bounds", "LearnedRiskModel"]


@dataclass
class WeakOracleBounds:
    u: np.ndarray            # (M, n) UPPER bound on Pr(Z=0|Y=1) per cell (deflates L)
    per_stratum: pd.DataFrame
    method: str
    bound: str
    delta: float
    global_u: float
    u_lower: np.ndarray = None  # (M, n) LOWER bound on Pr(Z=0|Y=1) (deflates U)


def _fp_upper(k: int, n: int, delta: float, bound: str, fp: np.ndarray | None = None) -> float:
    """Upper confidence bound on a false-positive rate from k FPs in n audits."""
    if n <= 0:
        return 1.0
    if bound == "clopper_pearson":
        return float(conc.clopper_pearson_interval(k, n, delta, side="upper").hi)
    mean = k / n
    if bound == "hoeffding":
        return float(min(1.0, mean + conc.hoeffding_radius(n, delta)))
    if bound == "eb":
        var = float(np.var(fp, ddof=1)) if (fp is not None and n > 1) else mean * (1 - mean)
        return float(min(1.0, mean + conc.empirical_bernstein_radius(var, n, delta)))
    raise ValueError(f"unknown bound {bound!r}")


def _fp_interval(k: int, n: int, delta: float, bound: str, fp: np.ndarray | None = None):
    """Two-sided (lo, hi) confidence interval on the FP rate from k FPs in n audits.
    The lower bound deflates the per-model UPPER score bound; the upper bound
    deflates the LOWER score bound."""
    if n <= 0:
        return 0.0, 1.0
    if bound == "clopper_pearson":
        iv = conc.clopper_pearson_interval(k, n, delta, side="two")
        return float(iv.lo), float(iv.hi)
    mean = k / n
    if bound == "hoeffding":
        r = conc.hoeffding_radius(n, delta / 2)
    elif bound == "eb":
        var = float(np.var(fp, ddof=1)) if (fp is not None and n > 1) else mean * (1 - mean)
        r = conc.empirical_bernstein_radius(var, n, delta / 2)
    else:
        raise ValueError(f"unknown bound {bound!r}")
    return float(max(0.0, mean - r)), float(min(1.0, mean + r))


def compute_weak_oracle_bounds(
    data,
    audit_df: pd.DataFrame,
    strata,
    *,
    method: str = "stratum",
    bound: str = "clopper_pearson",
    delta: float = 0.05 / 3,
    min_audit: int = 5,
    q_phi: "LearnedRiskModel | None" = None,
) -> WeakOracleBounds:
    """Estimate the (M, n) weak-oracle FP upper-bound matrix ``u``.

    ``audit_df`` must have columns ``model``, ``instance_id``, ``z`` (1=correct,
    0=false positive) for audited *passing* patches; extra columns are treated as
    features for the learned method.
    """
    M, n = data.Y.shape
    mi = {m: a for a, m in enumerate(data.models)}
    ii = {iid: b for b, iid in enumerate(data.instance_ids)}

    rows = []
    for _, r in audit_df.iterrows():
        m, iid = r["model"], r["instance_id"]
        if m not in mi or iid not in ii:
            continue
        a, b = mi[m], ii[iid]
        if data.Y[a, b] != 1:   # only passing patches define the FP rate
            continue
        rows.append((a, b, int(strata.codes[a, b]), 1 - int(r["z"])))
    aud = pd.DataFrame(rows, columns=["m", "i", "s", "fp"])

    u = np.zeros((M, n), dtype=float)
    if len(aud) == 0:
        return WeakOracleBounds(u, pd.DataFrame(), method, bound, delta, 0.0, np.zeros((M, n)))

    # Pooled global bound (always available as a fallback).
    k_g, n_g = int(aud["fp"].sum()), len(aud)

    if method == "learned":
        if q_phi is None:
            raise ValueError("method='learned' requires a fitted LearnedRiskModel q_phi")
        u = np.clip(q_phi.predict_u_matrix(data), 0.0, 1.0)
        global_u = _fp_upper(k_g, n_g, delta, bound, aud["fp"].to_numpy())
        return WeakOracleBounds(u, q_phi.report(), method, "learned", delta, global_u,
                                np.zeros((M, n)))

    grp = aud.groupby("s")["fp"].agg(["sum", "count"])
    bounded = grp[grp["count"] >= min_audit]
    n_entities = len(bounded) + 1  # +1 for the global fallback bound
    delta_each = delta / n_entities
    g_lo, g_hi = _fp_interval(k_g, n_g, delta_each, bound, aud["fp"].to_numpy())
    global_u = g_hi

    per_stratum = []
    hi_by_s, lo_by_s = {}, {}
    for s, row in bounded.iterrows():
        fp_s = aud.loc[aud["s"] == s, "fp"].to_numpy()
        lo_s, hi_s = _fp_interval(int(row["sum"]), int(row["count"]), delta_each, bound, fp_s)
        hi_by_s[s] = hi_s
        lo_by_s[s] = lo_s
        per_stratum.append({"stratum": strata.labels[s], "n_audit": int(row["count"]),
                            "k_fp": int(row["sum"]), "u_upper": hi_s, "u_lower": lo_s})

    u_lower = np.zeros((M, n), dtype=float)
    if method == "global":
        # pooled-across-everything bound (documented ablation; not a valid
        # per-model bound when the FP rate varies by model)
        u[:] = g_hi
        u_lower[:] = g_lo
    elif method == "stratum":
        # assign per-cell by its stratum; under-audited strata get conservative
        # fallbacks (upper u=1, lower u=0) so the bound stays valid.
        codes = strata.codes
        u = np.ones((M, n), dtype=float)
        for s in hi_by_s:
            u[codes == s] = hi_by_s[s]
            u_lower[codes == s] = lo_by_s[s]
    else:
        raise ValueError(f"unknown method {method!r}")

    per_stratum.append({"stratum": "<global>", "n_audit": n_g, "k_fp": k_g,
                        "u_upper": g_hi, "u_lower": g_lo})
    return WeakOracleBounds(u, pd.DataFrame(per_stratum), method, bound, delta, global_u, u_lower)


def weak_oracle_u_from_audit_counts(
    data,
    audit_counts: pd.DataFrame,
    *,
    delta: float = 0.05 / 3,
    bound: str = "clopper_pearson",
    scale: float = 1.0,
    fallback: float = 1.0,
) -> np.ndarray:
    """Build a per-model (M, n) weak-oracle FP bound u from aggregate audit counts.

    ``audit_counts`` must have columns ``model``, ``fp_count`` (passing patches the
    audit flagged as false positives) and ``n_resolved`` (number of passing
    patches audited, i.e. the model's resolved count). For each model with audit
    data, u_m is a one-sided upper confidence bound (Clopper-Pearson by default) on
    ``scale * fp_count / n_resolved``; ``scale`` > 1 sweeps the partial-identification
    ambiguity (the audit detects a lower bound on the true FP rate). Models without
    audit data get the conservative ``fallback`` (default 1.0 = no credit).
    """
    M, n = data.Y.shape
    u = np.full((M, n), fallback, dtype=float)
    cmap = {}
    for r in audit_counts.itertuples():
        cmap[r.model] = (int(getattr(r, "fp_count")), int(getattr(r, "n_resolved")))
    for a, mname in enumerate(data.models):
        if mname in cmap:
            fp, nr = cmap[mname]
            fp_scaled = min(nr, int(round(scale * fp)))
            u[a, :] = _fp_upper(fp_scaled, nr, delta, bound)
    return u


class LearnedRiskModel:
    """Calibrated learned risk model q_phi for instance-level FP bounds.

    Fits a gradient-boosted classifier on audited (features -> FP) data, then on
    a held-out calibration fold inflates the predicted probabilities by the
    smallest scalar ``c`` for which the empirical-Bernstein upper bound on the
    mean of ``(fp - clip(c * p_hat))`` is <= 0. This guarantees, with prob
    >= 1 - delta, that the average predicted u upper-bounds the realized FP rate
    (RCPS-style) -- so the bound remains valid after calibration.
    """

    def __init__(self, feature_cols: list[str], delta: float = 0.05 / 3,
                 calib_frac: float = 0.5, seed: int = 0):
        self.feature_cols = list(feature_cols)
        self.delta = delta
        self.calib_frac = calib_frac
        self.seed = seed
        self.clf = None
        self.scale = 1.0
        self._report = {}

    def fit(self, audit_df: pd.DataFrame) -> "LearnedRiskModel":
        from sklearn.ensemble import HistGradientBoostingClassifier

        rng = np.random.default_rng(self.seed)
        df = audit_df.reset_index(drop=True)
        fp = (1 - df["z"].to_numpy()).astype(int)
        X = df[self.feature_cols].to_numpy(dtype=float)
        idx = rng.permutation(len(df))
        n_cal = max(1, int(self.calib_frac * len(df)))
        cal_idx, tr_idx = idx[:n_cal], idx[n_cal:]
        if len(tr_idx) < 2 or fp[tr_idx].sum() in (0, len(tr_idx)):
            # not enough signal to learn; degenerate to constant predictor
            self.clf = None
            base = fp.mean()
            self.scale = 1.0
            self._const = base
        else:
            self.clf = HistGradientBoostingClassifier(max_depth=3, max_iter=200,
                                                       random_state=self.seed)
            self.clf.fit(X[tr_idx], fp[tr_idx])
            self._const = None
        # calibrate scale on calib fold
        p_cal = self._raw_p(X[cal_idx])
        fp_cal = fp[cal_idx]
        self.scale = self._calibrate_scale(p_cal, fp_cal)
        self._report = {"n_train": int(len(tr_idx)), "n_calib": int(len(cal_idx)),
                        "scale": float(self.scale), "fp_rate_calib": float(fp_cal.mean())}
        return self

    def _raw_p(self, X: np.ndarray) -> np.ndarray:
        if self.clf is None:
            return np.full(len(X), getattr(self, "_const", 0.5), dtype=float)
        return self.clf.predict_proba(X)[:, 1]

    def _calibrate_scale(self, p: np.ndarray, fp: np.ndarray) -> float:
        for c in np.concatenate([np.linspace(1.0, 5.0, 41), [1e6]]):
            u = np.clip(c * p, 0.0, 1.0)
            resid = fp - u                      # want E[resid] <= 0
            mapped = (resid + 1.0) / 2.0        # to [0,1]
            ucb = 2.0 * conc.mean_bound(mapped, self.delta, method="eb", direction="upper").hi - 1.0
            if ucb <= 0.0:
                return float(c)
        return 1e6

    def predict_u(self, feature_df: pd.DataFrame) -> np.ndarray:
        X = feature_df[self.feature_cols].to_numpy(dtype=float)
        return np.clip(self.scale * self._raw_p(X), 0.0, 1.0)

    def predict_u_matrix(self, data) -> np.ndarray:
        """Predict u for every (m, i) using per-cell features from data.patch_meta."""
        M, n = data.Y.shape
        if data.patch_meta is None:
            raise ValueError("learned risk model needs data.patch_meta features")
        pm = data.patch_meta
        u = np.zeros((M, n))
        feat = pm.reset_index()
        mi = {m: a for a, m in enumerate(data.models)}
        ii = {iid: b for b, iid in enumerate(data.instance_ids)}
        preds = self.predict_u(feat)
        for (mname, iid), p in zip(zip(feat["model"], feat["instance_id"]), preds):
            if mname in mi and iid in ii:
                u[mi[mname], ii[iid]] = p
        return u

    def report(self) -> pd.DataFrame:
        return pd.DataFrame([self._report])
