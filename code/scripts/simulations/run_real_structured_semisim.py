"""Real-structured semi-simulation.

The stylized bake-off (run_bakeoff.py) draws its outcome matrix from a parametric
generator. Here the cross-agent correlation
and per-instance difficulty come from the REAL SWE-bench Verified outcome matrix,
and the injected weak-oracle false-positive RATES are the REAL, published SWE-ABS
per-model detected rates. Only a known clean ground truth is injected on top of the
real structure, which makes the following measurable against a KNOWN clean ranking:

  * clean_rank_cov  -- simultaneous coverage of the known clean ranks,
  * false_dom_rate  -- fraction of trials with >=1 wrong certified dominance edge,
  * mean_cert_edges -- average certified edges (power proxy),
  * gate_clean_FDR  -- FDR of the deployment gate vs the known clean bar.

Construction (population = the 29 SWE-ABS-audited Verified agents):
  1. Y_real (29 x 500) is the REAL resolved/not matrix (real agent x instance
     dependence + difficulty preserved exactly), taken as the fresh-cell skill.
  2. Weak-oracle channel (AUDIT-DETECTABLE): per model m, the REAL SWE-ABS detected-FP
     rate r_m = fp_count/n_resolved sets how many of m's passing cells are latent false
     positives (Z=0). FPs are concentrated on the EASIEST instances (high column mean) --
     instance-clustered, matching "weak tests are shared across agents."
  3. Contamination channel (AUDIT-UNDETECTABLE): a fixed leak split (leak_frac of
     instances marked stale) carries injected, heterogeneous memorized solves -- on
     leaked cells that the model did NOT solve, it now passes with prob c_m and that pass
     is SEMANTICALLY CORRECT (Z=1), so the correctness audit does not flag it. These
     inflate the public score above clean skill but are invisible to u. (Real Verified
     has no fresh cells, so the leak split is injected; this is the LiveCodeBench-style
     identification the method assumes, made explicit.)
  4. The clean target is FRESH-cell semantic skill: theta_clean_m = mean_{i fresh} Z[m,i],
     known EXACTLY. The audit reveals Z (correctness); only the fresh-only debit removes
     the contamination inflation, so a method that debits only the audit (PPI / RankSentry
     without the fresh split) must over-credit under contamination.

Each trial column-bootstraps the 500 instances (preserving the real joint structure),
audits a stratified sample of passing cells (revealing Z), and every method is scored
against theta_clean. Two regimes separate the two channels:
  * "weak-oracle"          -- FP channel only (PPI-Ranking should be competitive).
  * "weak-oracle+contam"   -- FP + contamination (PPI, which models only the judge,
                              must under-cover; RankSentry's fresh-only debit holds).

CPU-only. Output: outputs/real_structured_semisim.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.audit.bounds import compute_weak_oracle_bounds
from ranksentry.baselines import (mogstad_partial_order, ppi_ranking_partial_order,
                                rank_intervals_partial_order)
from ranksentry.certify.intervals import compute_clean_intervals
from ranksentry.certify.partial_order import PartialOrderCert, certify_partial_order
from ranksentry.certify.selection import certified_gate
from ranksentry.data import loaders
from ranksentry.data.schema import LeaderboardData
from ranksentry.data.strata import assign_strata
from ranksentry.pipeline import naive_bootstrap_rank_ci

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
N_TRIALS = int(os.environ.get("RC_TRIALS", "300"))
N_JOBS = int(os.environ.get("RC_JOBS", "16"))
ALPHA = 0.05                     # simultaneous level for the rank certificate
GATE_ALPHA = 0.10                # deployment-gate FDR target (matches the real-data gate)
AUDIT_BUDGET = int(os.environ.get("RC_AUDIT", "2300"))   # ~80/model; SWE-ABS audited all
                                 # resolved patches, so a large audit is realistic
LEAK_FRAC = 0.5
GATE_TAUS = (0.45, 0.50, 0.55, 0.60)   # bars spanning the clean-score range, so naive
                                 # admits truly-below-bar agents (false confidence)
SEED_POP = 20260624


# --------------------------------------------------------------------------- population
def build_population(leak_frac=LEAK_FRAC, contam=True, c_scale=0.10, seed=SEED_POP):
    """Real Y for the 29 SWE-ABS-audited Verified agents + an injected known clean truth.

    Returns (models, Y_obs, Z, leak_cols, theta_clean, fp_rate, c_m), where Y_obs is the
    OBSERVED board (real outcomes + contamination-added passes), Z is the audit-detectable
    semantic-correctness matrix, and theta_clean is the FRESH-cell skill (the estimand).
    """
    lb = loaders.build_leaderboard("verified", min_resolved=5)
    abs_df = loaders.load_swe_abs_audit()
    abs_rate = {r["model"]: (r["fp_count"] / r["n_resolved"] if r["n_resolved"] else 0.0)
                for _, r in abs_df.iterrows()}
    keep = [i for i, m in enumerate(lb.models) if m in abs_rate]
    models = [lb.models[i] for i in keep]
    Yr = lb.Y[keep].astype(int)                      # (M, N) real outcomes = fresh skill
    M, N = Yr.shape
    r = np.array([abs_rate[m] for m in models])      # real per-model detected-FP rate

    rng = np.random.default_rng(seed)
    col_mean = Yr.mean(axis=0)                        # difficulty proxy
    expl = 0.25 + col_mean                            # weak-test exploitability (easy=more)

    # fixed leak split (stale vs fresh)
    leak_cols = np.zeros(N, dtype=bool)
    leak_cols[rng.permutation(N)[: int(round(leak_frac * N))]] = True

    # (2) weak-oracle channel: among real passes, mark r_m fraction as semantically wrong
    # (Z=0). Audit-detectable. Z starts as the real correctness; FP flips set Z=0.
    Z = Yr.copy()
    for m in range(M):
        passes = np.where(Yr[m] == 1)[0]
        if passes.size:
            w = expl[passes]
            p = r[m] * w / w.mean()
            Z[m, passes[rng.random(passes.size) < np.clip(p, 0, 1)]] = 0

    # (3) contamination channel: memorized CORRECT solves on leaked cells the model missed.
    # These set Y_obs=1 AND Z=1 (audit cannot flag them); they inflate the public score.
    Y_obs = Yr.copy()
    c_m = np.zeros(M)
    if contam:
        skill = Yr.mean(axis=1)
        c_m = np.clip(c_scale * (1.0 + (skill.max() - skill) / max(np.ptp(skill), 1e-9)), 0, 1)
        for m in range(M):
            cand = np.where((Yr[m] == 0) & leak_cols)[0]   # leaked cells the model missed
            if cand.size:
                add = cand[rng.random(cand.size) < c_m[m]]
                Y_obs[m, add] = 1
                Z[m, add] = 1                              # correct, but memorized (not clean)

    # clean estimand = fresh-cell semantic skill (uncontaminated)
    fresh = ~leak_cols
    theta_clean = Z[:, fresh].mean(axis=1)
    return models, Y_obs, Z, leak_cols, theta_clean, r, c_m


# --------------------------------------------------------------------------- trial pieces
def _clean_ranks(theta):
    return 1 + (theta[None, :] > theta[:, None]).sum(axis=1)


def _mk_data(models, Yt, leak_t):
    n = Yt.shape[1]
    im = pd.DataFrame({"instance_id": [f"i{j}" for j in range(n)],
                       "benchmark": "swebench_verified",
                       "created_at": np.where(leak_t, "2020-01-01", "2030-01-01")})
    mm = pd.DataFrame({"model": models}).set_index("model")
    return LeaderboardData(models, [f"i{j}" for j in range(n)], Yt,
                           instance_meta=im, model_meta=mm, name="real_struct")


def _audit_real(data, Z, budget, rng):
    """Stratified-by-model audit of passing cells, revealing latent Z."""
    st = assign_strata(data, by=["model"])
    passing = np.argwhere(data.Y == 1)
    if len(passing) == 0:
        return pd.DataFrame(columns=["model", "instance_id", "z"])
    M = data.Y.shape[0]
    per = max(1, budget // M)
    rows = []
    for m in range(M):
        idx = passing[passing[:, 0] == m]
        if len(idx) == 0:
            continue
        take = min(per, len(idx))
        sub = idx[rng.choice(len(idx), take, replace=False)]
        for mm_, ii in sub:
            rows.append((data.models[mm_], data.instance_ids[ii], int(Z[mm_, ii])))
    return pd.DataFrame(rows, columns=["model", "instance_id", "z"])


def _naive_cert(data):
    boot = naive_bootstrap_rank_ci(data, n_boot=800, alpha=ALPHA).reindex(data.models)
    lo = boot["boot_rank_lo"].to_numpy(); hi = boot["boot_rank_hi"].to_numpy()
    M = len(data.models)
    dom = hi[:, None] < lo[None, :]; np.fill_diagonal(dom, False)
    raw = data.raw_scores().to_numpy()
    pr = np.empty(M, int); pr[np.argsort(-raw, kind="stable")] = np.arange(1, M + 1)
    return PartialOrderCert(list(data.models), raw, raw, dom, lo.astype(int),
                            hi.astype(int), pr, pd.Series(raw, index=data.models),
                            pd.DataFrame())


def _ranksentry_cert(data, audit_df, fresh_mask, contam_on):
    wb = compute_weak_oracle_bounds(data, audit_df, assign_strata(data, by=["model"]),
                                    method="stratum", bound="clopper_pearson",
                                    delta=ALPHA / 2, min_audit=3)
    if contam_on:
        ci = compute_clean_intervals(data, u=wb.u, u_lower=wb.u_lower, alpha=ALPHA / 2,
                                     concentration="eb", simultaneity="bonferroni",
                                     contam_mode="fresh_only", fresh_mask=fresh_mask)
    else:
        ci = compute_clean_intervals(data, u=wb.u, u_lower=wb.u_lower, alpha=ALPHA / 2,
                                     concentration="eb", simultaneity="bonferroni",
                                     contam_mode="none")
    return certify_partial_order(ci, reference=ci.table["a_minus"])


def _metrics(cert, theta, rc):
    cov = float(((cert.rank_min <= rc) & (rc <= cert.rank_max)).all())
    edges = np.argwhere(cert.dominance)
    wrong = sum(1 for m, j in edges if theta[m] <= theta[j])
    return cov, float(wrong > 0), len(edges)


def trial(pop, contam_on, seed):
    models, Ypop, Zpop, leak_cols, theta_clean, _, _ = pop
    rng = np.random.default_rng(seed)
    N = Ypop.shape[1]
    cols = rng.integers(0, N, N)                      # column bootstrap: real structure
    Yt, Zt, leak_t = Ypop[:, cols], Zpop[:, cols], leak_cols[cols]
    fresh_mask = np.broadcast_to(~leak_t, Yt.shape).copy()
    rc = _clean_ranks(theta_clean)
    data = _mk_data(models, Yt, leak_t)
    audit_df = _audit_real(data, Zt, AUDIT_BUDGET, rng)

    certs = {
        "naive_bootstrap": _naive_cert(data),
        "mogstad":         mogstad_partial_order(data, ALPHA, n_boot=400, seed=seed),
        "rank_intervals":  rank_intervals_partial_order(data, ALPHA),
        "ppi_ranking":     ppi_ranking_partial_order(data, audit_df, ALPHA),
        "ranksentry":        _ranksentry_cert(data, audit_df, fresh_mask, contam_on),
    }
    out = {name: _metrics(cert, theta_clean, rc) for name, cert in certs.items()}

    # gate-FDR over a tau grid: admitted models whose KNOWN clean score <= tau are
    # false admissions. (fdp, n_admitted, n_truly_above) per (method, tau).
    wb = compute_weak_oracle_bounds(data, audit_df, assign_strata(data, by=["model"]),
                                    method="stratum", bound="clopper_pearson",
                                    delta=ALPHA, min_audit=3)
    gate = {}
    for tau in GATE_TAUS:
        truly_above = theta_clean > tau
        sels = {
            "naive_gate":  certified_gate(data, tau, alpha=GATE_ALPHA, contam_mode="none").selected,
            "ranksentry_gate": certified_gate(
                data, tau, alpha=GATE_ALPHA, u=wb.u,
                fresh_mask=fresh_mask if contam_on else None,
                contam_mode="fresh_only" if contam_on else "none").selected,
        }
        for name, sel in sels.items():
            ns = int(sel.sum())
            fdp = int((sel & ~truly_above).sum()) / ns if ns else 0.0
            gate[(name, tau)] = (fdp, float(ns), float(truly_above.sum()))
    out["_gate"] = gate
    return out


def run_regime(pop, contam_on, n_trials, n_jobs, seed0):
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(trial)(pop, contam_on, seed0 + t)
                                  for t in range(n_trials))
    agg = {}                                   # rank-method metrics
    for name in res[0]:
        if name == "_gate":
            continue
        agg[name] = tuple(np.mean([r[name][k] for r in res]) for k in range(3))
    gate = {}                                  # gate metrics per (method, tau)
    for key in res[0]["_gate"]:
        gate[key] = tuple(np.mean([r["_gate"][key][k] for r in res]) for k in range(3))
    return agg, gate


TARGETS = {"naive_bootstrap": "raw", "mogstad": "raw", "rank_intervals": "raw",
           "ppi_ranking": "judge-debiased", "ranksentry": "clean",
           "naive_gate": "raw-gate", "ranksentry_gate": "clean-gate"}


def main():
    rows = []
    for rname, contam_on, c_scale in [("weak-oracle", False, 0.0),
                                      ("weak-oracle+contam", True, 0.10)]:
        pop = build_population(contam=contam_on, c_scale=c_scale)
        models, _, _, _, theta_clean, r, c_m = pop
        print(f"\n[{rname}] M={len(models)} agents, mean real FP rate={r.mean():.3f}, "
              f"mean injected contam c_m={c_m.mean():.3f}, "
              f"clean-theta range=[{theta_clean.min():.3f},{theta_clean.max():.3f}]")
        agg, gate = run_regime(pop, contam_on, N_TRIALS, N_JOBS, seed0=7000)
        for name, (cov, fd, ne) in agg.items():
            rows.append({"regime": rname, "kind": "rank", "method": name, "tau": np.nan,
                         "targets": TARGETS[name], "clean_rank_cov": round(float(cov), 3),
                         "false_dom_rate": round(float(fd), 3),
                         "mean_cert_edges": round(float(ne), 1),
                         "gate_clean_FDR": np.nan, "gate_mean_admitted": np.nan,
                         "gate_n_truly_above": np.nan})
            print(f"  {name:16s} clean_cov={cov:.3f} false_dom={fd:.3f} edges={ne:.1f}")
        for (name, tau), (fdp, adm, nabove) in sorted(gate.items()):
            rows.append({"regime": rname, "kind": "gate", "method": name, "tau": tau,
                         "targets": TARGETS[name], "clean_rank_cov": np.nan,
                         "false_dom_rate": np.nan, "mean_cert_edges": np.nan,
                         "gate_clean_FDR": round(float(fdp), 3),
                         "gate_mean_admitted": round(float(adm), 2),
                         "gate_n_truly_above": round(float(nabove), 1)})
            print(f"  {name:16s} tau={tau:.2f} gate_clean_FDR={fdp:.3f} "
                  f"admitted={adm:.2f}/{nabove:.0f}-good")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/real_structured_semisim.csv", index=False)
    print(f"\nsaved -> {OUTDIR}/real_structured_semisim.csv")


if __name__ == "__main__":
    main()
