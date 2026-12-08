"""Component ablation of the deployment gate.

Decomposes the RankSentry gate into its components on the same real-structured population
(run_real_structured_semisim.build_population):

  (1) raw score        + e-BH         -- the naive gate (no debiasing at all)
  (2) weak-oracle debias + ordinary BH -- debias, but FDR via BH on per-model p-values
                                          (isolates the e-value channel)
  (3) weak-oracle debias + e-BH        -- debias + e-BH, NO contamination debit
                                          (= PPI-style: models the judge, not leakage)
  (4) weak-oracle debias + contam debit + e-BH  -- the full RankSentry gate

The contrasts (2) vs (3) isolates the e-value construction under arbitrary cross-agent
dependence from shared instances; (3) vs (4) isolates the contamination debit.

Metric: clean-FDR (admitted models whose KNOWN clean score <= tau) and mean admitted,
over a tau grid, on the contamination regime. CPU-only.
Output: outputs/gate_ablation.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import norm

from ranksentry.audit.bounds import compute_weak_oracle_bounds
from ranksentry.certify.selection import certified_gate, e_bh, ev_mean_exceeds
from ranksentry.data.strata import assign_strata

from run_real_structured_semisim import (GATE_ALPHA, build_population,
                                          _audit_real, _mk_data)

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
N_TRIALS = int(os.environ.get("RC_TRIALS", "300"))
N_JOBS = int(os.environ.get("RC_JOBS", "16"))
AUDIT_BUDGET = int(os.environ.get("RC_AUDIT", "2300"))
# bars chosen near the clean-score floor so the contamination inflation can push the
# weakest (most-contaminated) agents truly below the bar -- where the contam debit bites.
GATE_TAUS = (0.50, 0.55, 0.58, 0.60)
C_SCALE = 0.25                       # contamination-dominant regime for the ablation


def _bh_reject(pvals, alpha):
    """Benjamini-Hochberg step-up at level alpha (valid under independence/PRDS only)."""
    p = np.asarray(pvals, float)
    m = p.size
    order = np.argsort(p)
    thr = alpha * np.arange(1, m + 1) / m
    ok = np.where(p[order] <= thr)[0]
    rej = np.zeros(m, bool)
    if ok.size:
        rej[order[: ok.max() + 1]] = True
    return rej


def _debiased_gate_bh(data, u, fresh_mask, tau, alpha, contam):
    """Debiased per-model lower-contribution gate, FDR via ORDINARY BH on normal p-values."""
    Y = data.Y.astype(float)
    M, n = Y.shape
    U_ = np.clip(np.broadcast_to(u, (M, n)), 0, 1)
    f = Y * (1.0 - U_)                                  # weak-oracle debiased contribution
    pvals = np.empty(M)
    for m in range(M):
        xm = f[m][fresh_mask[m]] if (contam and fresh_mask[m].any()) else f[m]
        mu, sd = xm.mean(), xm.std(ddof=1)
        se = sd / np.sqrt(len(xm)) if sd > 0 else 1e-9
        # H0: theta_clean <= tau ; reject when mean >> tau
        pvals[m] = float(norm.sf((mu - tau) / se))
    return _bh_reject(pvals, alpha)


def trial(pop, seed):
    models, Ypop, Zpop, leak_cols, theta_clean, _, _ = pop
    rng = np.random.default_rng(seed)
    N = Ypop.shape[1]
    cols = rng.integers(0, N, N)
    Yt, Zt, leak_t = Ypop[:, cols], Zpop[:, cols], leak_cols[cols]
    fresh_mask = np.broadcast_to(~leak_t, Yt.shape).copy()
    data = _mk_data(models, Yt, leak_t)
    audit_df = _audit_real(data, Zt, AUDIT_BUDGET, rng)
    wb = compute_weak_oracle_bounds(data, audit_df, assign_strata(data, by=["model"]),
                                    method="stratum", bound="clopper_pearson",
                                    delta=GATE_ALPHA, min_audit=3)

    out = {}
    for tau in GATE_TAUS:
        truly_above = theta_clean > tau

        sel1 = certified_gate(data, tau, alpha=GATE_ALPHA, contam_mode="none").selected
        sel2 = _debiased_gate_bh(data, wb.u, fresh_mask, tau, GATE_ALPHA, contam=True)
        sel3 = certified_gate(data, tau, alpha=GATE_ALPHA, u=wb.u, contam_mode="none").selected
        sel4 = certified_gate(data, tau, alpha=GATE_ALPHA, u=wb.u, fresh_mask=fresh_mask,
                              contam_mode="fresh_only").selected
        for name, sel in [("raw+eBH", sel1), ("debias+BH", sel2),
                          ("debias+eBH", sel3), ("debias+contam+eBH", sel4)]:
            ns = int(sel.sum())
            fdp = int((sel & ~truly_above).sum()) / ns if ns else 0.0
            out[(name, tau)] = (fdp, float(ns), float(truly_above.sum()))
    return out


def main():
    pop = build_population(contam=True, c_scale=C_SCALE)
    models, _, _, _, theta_clean, r, c_m = pop
    print(f"real-structured population: M={len(models)}, mean FP={r.mean():.3f}, "
          f"mean contam c_m={c_m.mean():.3f}, clean range=[{theta_clean.min():.3f},"
          f"{theta_clean.max():.3f}]  (gate FDR target alpha={GATE_ALPHA})")
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=N_JOBS)(delayed(trial)(pop, 9000 + t) for t in range(N_TRIALS))
    keys = sorted(res[0].keys(), key=lambda k: (k[1], k[0]))
    rows = []
    for (name, tau) in keys:
        fdp = np.mean([rr[(name, tau)][0] for rr in res])
        adm = np.mean([rr[(name, tau)][1] for rr in res])
        nab = np.mean([rr[(name, tau)][2] for rr in res])
        rows.append({"method": name, "tau": tau, "clean_FDR": round(float(fdp), 3),
                     "mean_admitted": round(float(adm), 2),
                     "n_truly_above": round(float(nab), 1),
                     "fdr_target": GATE_ALPHA})
        print(f"  tau={tau:.2f}  {name:20s} clean_FDR={fdp:.3f} admitted={adm:.2f}/{nab:.0f}")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/gate_ablation.csv", index=False)
    print(f"\nsaved -> {OUTDIR}/gate_ablation.csv")


if __name__ == "__main__":
    main()
