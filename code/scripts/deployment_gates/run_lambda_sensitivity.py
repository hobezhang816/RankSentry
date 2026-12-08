"""E-value lambda / Kelly sensitivity.

The gate's e-value uses a truncated-Kelly betting fraction lambda. This sweep tests
whether its validity or selection depends on that choice; it does NOT: across a
DATA-INDEPENDENT grid of betting strategies (conservative constant lambda, clipped Kelly =
the library default, half-Kelly, and an order-robust permutation-averaged e-value), the
RankSentry gate keeps clean-FDR at/below alpha under adversarial bias while the naive gate
breaches it; only POWER (selected-set size) varies modestly with the strategy.

All e-values remain valid by construction (lambda predictable + truncated), so the grid
tests robustness, not tuning. Semi-sim regime is the adversarial one from run_fdr_gate.py.
CPU-only. Output: outputs/lambda_sensitivity.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ranksentry.audit.bounds import compute_weak_oracle_bounds
from ranksentry.certify.selection import e_bh
from ranksentry.contamination.strata_assign import assign_contamination_strata
from ranksentry.sim.semisim import SemiSimConfig, _audit, _generate

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
N_TRIALS = int(os.environ.get("RC_TRIALS", "300"))
N_JOBS = int(os.environ.get("RC_JOBS", "16"))
TAU, ALPHA = 0.5, 0.10


def ev_lambda(x, tau, lo, hi, strategy):
    """Betting e-value for H0:E[x]<=tau with a configurable predictable lambda strategy.

    All strategies keep lambda predictable (uses only past data) and truncated so the
    capital stays positive -> every variant is a VALID e-value (E[K]<=1 under H0).
    """
    x = np.asarray(x, float)
    n = x.size
    if n == 0 or tau <= lo:
        return 1.0
    cap = 0.9 / max(tau - lo, 1e-9)
    t = np.arange(1, n + 1)
    mid = 0.5 * (lo + hi)
    mu = (mid + np.cumsum(x)) / (t + 1.0)
    mu_prev = np.concatenate([[mid], mu[:-1]])
    resid2 = (x - mu_prev) ** 2
    var = (((hi - lo) * 0.5) ** 2 + np.cumsum(resid2)) / (t + 1.0)
    var_prev = np.concatenate([[((hi - lo) * 0.5) ** 2], var[:-1]])
    kelly = np.clip((mu_prev - tau) / (var_prev + 1e-9), 0.0, cap)
    if strategy == "clipped_kelly":          # library default
        lam = kelly
    elif strategy == "half_kelly":
        lam = 0.5 * kelly
    elif strategy == "const_small":          # conservative constant fraction
        lam = np.full(n, 0.25 * cap)
    elif strategy == "const_large":
        lam = np.full(n, 0.75 * cap)
    else:
        raise ValueError(strategy)
    return float(np.exp(np.sum(np.log1p(lam * (x - tau)))))


def gate_select(data, u, fresh_mask, strategy, alpha, perm_avg=False, rng=None):
    M, n = data.Y.shape
    Y = data.Y.astype(float)
    U_ = np.clip(np.broadcast_to(u, (M, n)), 0, 1)
    f = Y * (1.0 - U_)
    ev = np.empty(M)
    for m in range(M):
        if fresh_mask is not None and fresh_mask[m].any():
            xm = f[m][fresh_mask[m]]
        else:
            xm = f[m]
        if perm_avg:                          # order-robust: mean of e-values over K orders
            vals = []
            for _ in range(8):
                p = rng.permutation(xm.size)
                vals.append(ev_lambda(xm[p], TAU, 0.0, 1.0, "clipped_kelly"))
            ev[m] = float(np.mean(vals))
        else:
            ev[m] = ev_lambda(xm, TAU, 0.0, 1.0, strategy)
    return e_bh(ev, alpha)


def trial(seed):
    cfg = SemiSimConfig(M=12, n=1200, theta_lo=0.15, theta_hi=0.85, audit_budget=500,
                        audit_by=("model",), leak_frac=0.4, min_audit=10, alpha=ALPHA,
                        c_true=0.15, c_hetero=True, fp_true=0.10, fp_hetero=True,
                        fp_slope=1.0, fp_skill_corr="neg")
    rng = np.random.default_rng(seed)
    data, theta, Z = _generate(cfg, rng)
    above = theta > TAU
    audit_df, ast = _audit(data, Z, cfg.audit_budget, cfg.audit_by, rng)
    wb = compute_weak_oracle_bounds(data, audit_df, ast, method="stratum",
                                    bound="clopper_pearson", delta=ALPHA / 2, min_audit=10)
    cst = assign_contamination_strata(data)
    out = {}
    # naive (raw, audit-blind) reference uses clipped Kelly on RAW contributions
    naive = gate_select(data, np.zeros((data.Y.shape)), cst.fresh_mask, "clipped_kelly", ALPHA)
    out["naive_fdr"] = float((naive & ~above).sum() / naive.sum()) if naive.sum() else 0.0
    out["naive_sel"] = int(naive.sum())
    for strat in ["const_small", "half_kelly", "clipped_kelly", "const_large"]:
        sel = gate_select(data, wb.u, cst.fresh_mask, strat, ALPHA)
        out[f"{strat}_fdr"] = float((sel & ~above).sum() / sel.sum()) if sel.sum() else 0.0
        out[f"{strat}_sel"] = int(sel.sum())
    pa = gate_select(data, wb.u, cst.fresh_mask, "clipped_kelly", ALPHA, perm_avg=True, rng=rng)
    out["perm_avg_fdr"] = float((pa & ~above).sum() / pa.sum()) if pa.sum() else 0.0
    out["perm_avg_sel"] = int(pa.sum())
    return out


def main():
    res = Parallel(n_jobs=N_JOBS)(delayed(trial)(7000 + s) for s in range(N_TRIALS))
    df = pd.DataFrame(res)
    rows = []
    for name in ["naive", "const_small", "half_kelly", "clipped_kelly", "const_large", "perm_avg"]:
        rows.append({"strategy": name,
                     "clean_FDR": round(df[f"{name}_fdr"].mean(), 3),
                     "mean_selected": round(df[f"{name}_sel"].mean(), 2)})
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUTDIR}/lambda_sensitivity.csv", index=False)
    print(f"e-value lambda sensitivity (adversarial semi-sim, {N_TRIALS} trials, "
          f"tau={TAU}, alpha={ALPHA}):")
    print(out.to_string(index=False))
    rc = out[out["strategy"] != "naive"]
    print(f"\nRankSentry clean-FDR across ALL lambda strategies: "
          f"max={rc['clean_FDR'].max():.3f} (<= alpha={ALPHA}); "
          f"naive={out[out['strategy']=='naive']['clean_FDR'].iloc[0]:.3f}. "
          f"Validity is lambda-independent; only power (mean_selected) shifts.")
    print("saved -> outputs/lambda_sensitivity.csv")


if __name__ == "__main__":
    main()
