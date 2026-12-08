"""Ceiling-deflation ablation.

Toggles ONLY the ceiling channel (u^-) on the same real-structured population
(run_real_structured_semisim.build_population):

  raw (no audit)            -- floor = raw LB, ceiling = raw UB         (u=0,   u^-=0)
  floor-only (no ceiling)   -- floor = Y(1-u^+), ceiling = raw UB       (u=u^+, u^-=0)
  full RankSentry             -- floor = Y(1-u^+), ceiling = Y(1-u^-)     (u=u^+, u^-=u^-)

floor-only and full differ in exactly one term (u_lower), so any gap is attributable
to ceiling deflation alone. Metrics (vs the KNOWN injected clean ranking):
  cert_edges     -- certified dominance edges (partial-order power),
  reversals      -- certified edges that REVERSE the raw order (L_m>U_j with raw_m<raw_j),
  rev_correct    -- of those, how many agree with the known clean order,
  false_dom      -- fraction of trials with >=1 wrong certified edge (validity),
  rank_width     -- mean rank-set width (U-L proxy at the rank level),
  clean_cov      -- simultaneous coverage of the known clean ranks.

POPULATION. The real 29-agent SWE-bench tie certifies nothing (raw scores live in a
7-point band at n=500), so the mechanism is not identifiable there. This runs a
controlled semi-simulation in the identifiable regime: real SWE-ABS false-positive-rate
magnitudes (0.05-0.30) are assigned to a planted clean-skill ladder that contains dirty
high-scorers (low clean skill, high FP, hence inflated public score), with a shared
per-instance difficulty factor preserving cross-agent correlation, and n large enough
that the partial order is not power-limited. CPU-only.
Output: outputs/ceiling_ablation.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.data.loaders import DATA_STORE
from ranksentry.audit.bounds import compute_weak_oracle_bounds
from ranksentry.certify.intervals import compute_clean_intervals
from ranksentry.certify.partial_order import certify_partial_order
from ranksentry.data.strata import assign_strata

from run_real_structured_semisim import ALPHA, _audit_real, _clean_ranks, _mk_data

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
N_TRIALS = int(os.environ.get("RC_TRIALS", "300"))
N_JOBS = int(os.environ.get("RC_JOBS", "16"))
N_INST = int(os.environ.get("RC_N", "3000"))       # identifiable regime (real tie is power-starved)
AUDIT_BUDGET = int(os.environ.get("RC_AUDIT", "5000"))
SEED_POP = 20260625
VARIANTS = ("raw", "floor-only", "full")     # toggles the ceiling channel only

# Planted (clean skill theta, weak-oracle FP rate phi) ladder. FP magnitudes are in the
# real SWE-ABS range (~0.05-0.30). The ladder mixes CLEAN agents (low phi) with DIRTY
# high-scorers (high phi): a dirty agent's public pass rate p = theta + phi-inflation can
# exceed a cleaner agent's p while its CLEAN skill theta is lower -> a real reversal that
# only a deflated ceiling can certify. (12 agents.)
LADDER = [
    (0.72, 0.05), (0.66, 0.05), (0.60, 0.06), (0.56, 0.07),   # CLEAN, high skill, low FP
    (0.55, 0.30), (0.50, 0.30), (0.45, 0.28), (0.42, 0.26),   # DIRTY: low skill, high FP,
                                                              #   public p LEAPFROGS the clean
                                                              #   agents above (-> reversals)
    (0.38, 0.10), (0.34, 0.08), (0.30, 0.06), (0.26, 0.05),   # clean tail
]


def _public_pass_rate(theta, phi):
    """Public pass rate p with FP fraction phi among passes: p = theta/(1-phi)."""
    return np.clip(theta / (1.0 - phi), 0.0, 0.98)


def build_population(contam=False, c_scale=0.10, n=N_INST, seed=SEED_POP):
    """Controlled semi-sim: planted clean ladder + real-magnitude FP, correlated via a
    shared per-instance difficulty. Returns the same 7-tuple as the real-structured one."""
    rng = np.random.default_rng(seed)
    theta = np.array([t for t, _ in LADDER])
    phi = np.array([p for _, p in LADDER])
    M = len(theta)
    # shared per-instance difficulty multiplier (mean 1) -> cross-agent correlation
    q = np.clip(rng.normal(1.0, 0.22, n), 0.45, 1.6)
    q /= q.mean()
    easiness = q / q.max()                          # weak tests fire on easy instances
    # clean correctness Z ~ Bernoulli(theta_m * q_i); column-shared q couples agents
    Z = (rng.random((M, n)) < np.clip(theta[:, None] * q[None, :], 0, 1)).astype(int)
    # weak-oracle FP: on clean-WRONG cells, credit a pass to hit FP fraction phi_m,
    # clustered on easy instances. a_m solves phi = a*(1-theta)/(theta + a*(1-theta)).
    Y = Z.copy()
    a = phi * theta / np.clip((1 - theta) * (1 - phi), 1e-9, None)
    for m in range(M):
        wrong = np.where(Z[m] == 0)[0]
        if wrong.size:
            w = easiness[wrong]
            pr = np.clip(a[m] * w / w.mean(), 0, 1)
            Y[m, wrong[rng.random(wrong.size) < pr]] = 1     # FP pass: Y=1, Z=0

    # contamination channel (audit-undetectable): memorized-correct solves on a leaked
    # split inflate the public score but stay Z=1; clean target = fresh-cell skill.
    leak_cols = np.zeros(n, dtype=bool)
    leak_cols[rng.permutation(n)[: n // 2]] = True
    c_m = np.zeros(M)
    if contam:
        c_m = np.clip(c_scale * (1.0 + (theta.max() - theta) / max(np.ptp(theta), 1e-9)), 0, 1)
        for m in range(M):
            cand = np.where((Y[m] == 0) & leak_cols)[0]
            if cand.size:
                add = cand[rng.random(cand.size) < c_m[m]]
                Y[m, add] = 1
                Z[m, add] = 1
    fresh = ~leak_cols
    theta_clean = Z[:, fresh].mean(axis=1)
    return [f"agent{m:02d}" for m in range(M)], Y, Z, leak_cols, theta_clean, phi, c_m


def _cert(data, audit_df, fresh_mask, contam_on, variant):
    """Build a certified partial order; `variant` toggles floor/ceiling audit use."""
    cm = "fresh_only" if contam_on else "none"
    fm = fresh_mask if contam_on else None
    if variant == "raw":
        ci = compute_clean_intervals(data, u=None, u_lower=None, alpha=ALPHA / 2,
                                     concentration="eb", simultaneity="bonferroni",
                                     contam_mode=cm, fresh_mask=fm)
    else:
        wb = compute_weak_oracle_bounds(data, audit_df, assign_strata(data, by=["model"]),
                                        method="stratum", bound="clopper_pearson",
                                        delta=ALPHA / 2, min_audit=3)
        u_lower = wb.u_lower if variant == "full" else None   # <-- the ablated term
        ci = compute_clean_intervals(data, u=wb.u, u_lower=u_lower, alpha=ALPHA / 2,
                                     concentration="eb", simultaneity="bonferroni",
                                     contam_mode=cm, fresh_mask=fm)
    return certify_partial_order(ci, reference=ci.table["a_minus"])


def _metrics(cert, theta, rc, raw):
    edges = np.argwhere(cert.dominance)             # dominance[m,j]: m certified above j
    n_edges = len(edges)
    n_false = sum(1 for m, j in edges if theta[m] <= theta[j])
    rev = [(m, j) for m, j in edges if raw[m] < raw[j]]     # certified reversal of raw order
    n_rev = len(rev)
    n_rev_ok = sum(1 for m, j in rev if theta[m] > theta[j])
    width = float(np.mean(cert.rank_max - cert.rank_min))
    cov = float(((cert.rank_min <= rc) & (rc <= cert.rank_max)).all())
    return n_edges, float(n_false > 0), n_rev, n_rev_ok, width, cov


def trial(pop, contam_on, seed):
    models, Ypop, Zpop, leak_cols, theta_clean, _, _ = pop
    rng = np.random.default_rng(seed)
    N = Ypop.shape[1]
    cols = rng.integers(0, N, N)
    Yt, Zt, leak_t = Ypop[:, cols], Zpop[:, cols], leak_cols[cols]
    fresh_mask = np.broadcast_to(~leak_t, Yt.shape).copy()
    rc = _clean_ranks(theta_clean)
    data = _mk_data(models, Yt, leak_t)
    raw = data.raw_scores().to_numpy()
    audit_df = _audit_real(data, Zt, AUDIT_BUDGET, rng)
    return {v: _metrics(_cert(data, audit_df, fresh_mask, contam_on, v),
                        theta_clean, rc, raw) for v in VARIANTS}


def real_ifeval_panel():
    """Show the mechanism on a REAL board (IFEval, 8 models, real per-model audit). There is
    no known clean truth here, so false-dom/coverage are N/A; the reported quantity is what
    ceiling deflation does to the certified structure: edges, reversals, rank-set width. u^+
    and u^- are the Clopper-Pearson upper/lower bounds of the real detected substance-FP."""
    from pathlib import Path
    from scipy.stats import beta
    from ranksentry.data.schema import LeaderboardData
    ds = DATA_STORE / "ifeval" / "scored"
    models = sorted(p.stem for p in ds.glob("*.parquet"))
    ap = Path("outputs/ifeval_audit.csv")
    if not models or not ap.exists():
        print("[ceiling] IFEval board/audit not found; skipping real panel")
        return []
    base = {m: pd.read_parquet(ds / f"{m}.parquet").set_index("key")["follow"] for m in models}
    keys = sorted(base[models[0]].index)
    Y = np.array([[int(base[m].get(k, 0)) for k in keys] for m in models])
    M, n = Y.shape
    lb = LeaderboardData(models, [str(k) for k in keys], Y,
                         model_meta=pd.DataFrame({"model": models}), name="ifeval")
    au = pd.read_csv(ap).set_index("model")
    uplus = np.array([float(au["u_plus_cp"].get(m, 0.0)) for m in models])
    uminus = np.array([0.0 if int(au["detected_fp_k"].get(m, 0)) == 0
                       else float(beta.ppf(ALPHA, int(au["detected_fp_k"].get(m, 0)),
                                           int(au["n_audited"].get(m, 1)) - int(au["detected_fp_k"].get(m, 0)) + 1))
                       for m in models])
    raw = Y.mean(1)
    out = []
    for variant in VARIANTS:
        U = np.broadcast_to((uplus if variant != "raw" else np.zeros(M))[:, None], (M, n))
        UL = np.broadcast_to((uminus if variant == "full" else np.zeros(M))[:, None], (M, n))
        ci = compute_clean_intervals(lb, u=U, u_lower=UL, alpha=ALPHA / 2,
                                     concentration="eb", simultaneity="bonferroni",
                                     contam_mode="none")
        cert = certify_partial_order(ci, reference=ci.table["a_minus"])
        edges = np.argwhere(cert.dominance)
        nrev = sum(1 for m, j in edges if raw[m] < raw[j])
        width = float(np.mean(cert.rank_max - cert.rank_min))
        out.append({"regime": "IFEval (real board)", "variant": variant,
                    "cert_edges": round(float(len(edges)), 1), "reversals": round(float(nrev), 2),
                    "rev_correct": np.nan, "false_dom_rate": np.nan,
                    "rank_width": round(width, 2), "clean_cov": np.nan})
        print(f"  [IFEval-real] {variant:12s} edges={len(edges):2d} reversals={nrev} width={width:.2f}")
    return out


def main():
    from joblib import Parallel, delayed
    rows = []
    print("\n[IFEval real board] ceiling deflation on real data (no known truth: "
          "edges/reversals/width only)")
    rows += real_ifeval_panel()
    for rname, contam_on, c_scale in [("weak-oracle", False, 0.0),
                                      ("weak-oracle+contam", True, 0.10)]:
        pop = build_population(contam=contam_on, c_scale=c_scale)
        models, _, _, _, theta_clean, r, c_m = pop
        # how many raw/clean order disagreements EXIST in this population (reversal supply)
        raw_pop = pop[1].mean(axis=1)
        disagree = int(sum(1 for a in range(len(models)) for b in range(len(models))
                           if raw_pop[a] < raw_pop[b] and theta_clean[a] > theta_clean[b]))
        print(f"\n[{rname}] M={len(models)} mean FP={r.mean():.3f} mean c_m={c_m.mean():.3f}; "
              f"raw-vs-clean disagreeing ordered pairs available={disagree}")
        res = Parallel(n_jobs=N_JOBS)(delayed(trial)(pop, contam_on, 8000 + t)
                                      for t in range(N_TRIALS))
        for v in VARIANTS:
            ne = np.mean([rr[v][0] for rr in res]); fd = np.mean([rr[v][1] for rr in res])
            nr = np.mean([rr[v][2] for rr in res]); nro = np.mean([rr[v][3] for rr in res])
            wd = np.mean([rr[v][4] for rr in res]); cv = np.mean([rr[v][5] for rr in res])
            rows.append({"regime": rname, "variant": v,
                         "cert_edges": round(float(ne), 1),
                         "reversals": round(float(nr), 2),
                         "rev_correct": round(float(nro), 2),
                         "false_dom_rate": round(float(fd), 3),
                         "rank_width": round(float(wd), 2),
                         "clean_cov": round(float(cv), 3)})
            print(f"  {v:12s} edges={ne:5.1f} reversals={nr:4.2f} (correct {nro:4.2f}) "
                  f"false_dom={fd:.3f} width={wd:4.2f} cov={cv:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/ceiling_ablation.csv", index=False)
    print(f"\nsaved -> {OUTDIR}/ceiling_ablation.csv")


if __name__ == "__main__":
    main()
