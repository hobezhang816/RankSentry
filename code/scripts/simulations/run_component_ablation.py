"""Component ablation of the deployment gate over the two bias channels.

Sweeps the gate's components in two regimes, each chosen so a DIFFERENT bias channel
dominates:

  weak-oracle-dominant   -- the REAL 29-agent SWE-ABS population (build_population:
                            real per-model FP rates ~0.18, real outcome correlation, a
                            known clean target; NO contamination). The WEAK-ORACLE debit
                            should matter here; a contamination-only debit should not.
  contamination-dominant -- a controlled low-FP/high-leakage semi-sim (FP phi=0.02, strong
                            audit-undetectable contamination on low-skill models). The
                            CONTAMINATION debit should matter here; a weak-oracle-only
                            debit should not.

The two regimes use different populations because the real SWE board is FP-dominated
(FP ~0.18 masks any leakage), so the contamination channel is only identifiable where it
dominates. Together they give the symmetric 2x2: each single debit BREACHES exactly when
the OTHER channel dominates; only the full gate controls in both.

Gate components (each is the deployment gate with a subset of the corrections):
  raw (point)            -- select if raw score > tau (no CI, no debit).
  finite-sample only     -- certified gate, CI but NO audit debit.
  + weak-oracle debit    -- finite-sample + u^+ (models the judge, not leakage).
  + contamination debit  -- finite-sample + fresh-only contamination debit (no u^+).
  full RankSentry          -- u^+ AND contamination debit.

Metric per (regime, variant): worst-case clean-FDR over a tau grid (admitted models whose
KNOWN clean score <= tau are false admissions) and mean admitted. CPU-only.
Output: outputs/component_ablation.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.audit.bounds import compute_weak_oracle_bounds
from ranksentry.certify.selection import certified_gate
from ranksentry.data.strata import assign_strata

from run_real_structured_semisim import (GATE_ALPHA, GATE_TAUS, build_population,
                                         _audit_real, _mk_data)

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
N_TRIALS = int(os.environ.get("RC_TRIALS", "300"))
N_JOBS = int(os.environ.get("RC_JOBS", "16"))
AUDIT_BUDGET = int(os.environ.get("RC_AUDIT", "2300"))

VARIANTS = ("raw (point)", "finite-sample", "+ weak-oracle", "+ contamination", "full RankSentry")
CONTAM_TAUS = (0.45, 0.50, 0.55)        # bars spanning the planted clean ladder


def build_contam_dominant(phi_val=0.02, c_scale=0.45, n=2500, seed=20260625):
    """Controlled LOW-FP / HIGH-leakage population: contamination is the dominant bias, so
    the contamination debit (not u^+) is the one that restores FDR control. Same 7-tuple shape
    as build_population. Clean ladder + shared difficulty (correlation); contamination is an
    audit-undetectable channel concentrated on low-skill models (pushes them above the bar)."""
    rng = np.random.default_rng(seed)
    theta = np.array([0.72, 0.66, 0.60, 0.56, 0.50, 0.46, 0.42, 0.38, 0.34, 0.30])
    M = len(theta)
    phi = np.full(M, phi_val)
    q = np.clip(rng.normal(1.0, 0.20, n), 0.5, 1.6); q /= q.mean()
    Z = (rng.random((M, n)) < np.clip(theta[:, None] * q[None, :], 0, 1)).astype(int)
    Y = Z.copy()
    a = phi * theta / np.clip((1 - theta) * (1 - phi), 1e-9, None)
    for m in range(M):
        w = np.where(Z[m] == 0)[0]
        if w.size:
            Y[m, w[rng.random(w.size) < np.clip(a[m], 0, 1)]] = 1
    leak = np.zeros(n, bool); leak[rng.permutation(n)[: n // 2]] = True
    c_m = np.clip(c_scale * (1.0 + (theta.max() - theta) / max(np.ptp(theta), 1e-9)), 0, 1)
    for m in range(M):
        cand = np.where((Y[m] == 0) & leak)[0]
        if cand.size:
            add = cand[rng.random(cand.size) < c_m[m]]
            Y[m, add] = 1; Z[m, add] = 1
    return [f"a{m:02d}" for m in range(M)], Y, Z, leak, Z[:, ~leak].mean(1), phi, c_m


def _select(name, data, tau, wb, fresh_mask, contam_on):
    if name == "raw (point)":
        return data.raw_scores().to_numpy() > tau
    if name == "finite-sample":
        return certified_gate(data, tau, alpha=GATE_ALPHA, contam_mode="none").selected
    if name == "+ weak-oracle":
        return certified_gate(data, tau, alpha=GATE_ALPHA, u=wb.u, contam_mode="none").selected
    if name == "+ contamination":
        return certified_gate(data, tau, alpha=GATE_ALPHA,
                              fresh_mask=fresh_mask if contam_on else None,
                              contam_mode="fresh_only" if contam_on else "none").selected
    if name == "full RankSentry":
        return certified_gate(data, tau, alpha=GATE_ALPHA, u=wb.u,
                              fresh_mask=fresh_mask if contam_on else None,
                              contam_mode="fresh_only" if contam_on else "none").selected
    raise ValueError(name)


def trial(pop, contam_on, taus, seed):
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
    for tau in taus:
        truly_above = theta_clean > tau
        for name in VARIANTS:
            sel = _select(name, data, tau, wb, fresh_mask, contam_on)
            ns = int(sel.sum())
            fdp = int((sel & ~truly_above).sum()) / ns if ns else 0.0
            out[(name, tau)] = (fdp, float(ns), float(truly_above.sum()))
    return out


def main():
    from joblib import Parallel, delayed
    rows = []
    # each regime: (label, population builder, contamination on, tau grid, seed0)
    regimes = [
        ("weak-oracle-dominant", build_population(contam=False, c_scale=0.0), False,
         GATE_TAUS, 11000),
        ("contamination-dominant", build_contam_dominant(), True, CONTAM_TAUS, 13000),
    ]
    for rname, pop, contam_on, taus, seed0 in regimes:
        models, _, _, _, theta_clean, r, c_m = pop
        print(f"\n[{rname}] M={len(models)} mean FP={r.mean():.3f} mean c_m={c_m.mean():.3f} "
              f"(gate FDR target alpha={GATE_ALPHA})")
        res = Parallel(n_jobs=N_JOBS)(delayed(trial)(pop, contam_on, taus, seed0 + t)
                                      for t in range(N_TRIALS))
        for name in VARIANTS:
            wfdr = max(np.mean([rr[(name, tau)][0] for rr in res]) for tau in taus)
            madm = np.mean([np.mean([rr[(name, tau)][1] for rr in res]) for tau in taus])
            controls = wfdr <= GATE_ALPHA + 1e-9
            rows.append({"regime": rname, "variant": name,
                         "worst_clean_FDR": round(float(wfdr), 3),
                         "mean_admitted": round(float(madm), 2),
                         "fdr_target": GATE_ALPHA, "controls_fdr": bool(controls)})
            flag = "OK " if controls else "BREACH"
            print(f"  {name:18s} worst clean-FDR={wfdr:.3f}  mean_admitted={madm:.2f}  [{flag}]")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/component_ablation.csv", index=False)
    print(f"\nsaved -> {OUTDIR}/component_ablation.csv")


if __name__ == "__main__":
    main()
