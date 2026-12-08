"""Finite-sample-vs-bias decomposition on REAL SWE-bench Verified.

Question: of the leaderboard's dissolution under RankSentry, how much is finite
sampling alone (n=500), and how much is the weak-oracle / contamination bias on
top? The corrections are peeled one layer at a time, reporting what each layer removes.

Two scopes:
  * FULL Verified (all agents): naive bootstrap (marginal, bias-blind) -> RankSentry
    finite-sample-only (c=0, no audit) -> + contamination c in {0.05, 0.10}. The
    weak-oracle layer is omitted here because the SWE-ABS audit only covers 29 agents.
  * SWE-ABS top tier (29 agents): finite-sample-only -> + SWE-ABS detected-FP debit
    -> + debit + contamination c in {0.05, 0.10}.

Metrics per layer: certified-edge density, fraction of (point-)adjacent pairs
certified, the raw-#1 agent's certified rank set, mean rank-set width.

Result: at n=500 the finite-sample layer ALONE already drives adjacent-pair
certifiability to 0% and the #1 rank set wide; weak-oracle and contamination
further erode the coarse-tier edges. The dissolution of FINE distinctions is a
finite-sample fact; the bias channels mostly worsen an already underpowered board.

Writes outputs/decomposition.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.audit.bounds import weak_oracle_u_from_audit_counts
from ranksentry.data import loaders
from ranksentry.pipeline import naive_bootstrap_rank_ci, run_ranksentry

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
ALPHA = 0.05


def _top1_rankset(res) -> str:
    t = res.cert.table.sort_values("point_rank").iloc[0]
    return f"[{int(t['rank_min'])},{int(t['rank_max'])}]"


def _row(scope, layer, res, summ=None):
    s = summ if summ is not None else res.summary()
    return {"scope": scope, "layer": layer,
            "edge_density": round(s["edge_density"], 3),
            "adj_cert_frac": round(s["frac_adjacent_certified"], 3),
            "top1_rankset": _top1_rankset(res),
            "mean_rank_width": round(s["mean_rank_width"], 1)}


def main():
    rows = []
    lb = loaders.build_leaderboard("verified", min_resolved=5)
    M, n = lb.Y.shape

    # ---- FULL Verified --------------------------------------------------------
    boot = naive_bootstrap_rank_ci(lb, n_boot=2000, alpha=ALPHA)
    # naive bootstrap: marginal rank CI; report its (over-confident) mean width and
    # adjacent certifiability (an adjacent pair is "certified" if the CIs are disjoint)
    lo = boot["boot_rank_lo"].reindex(lb.models).to_numpy()
    hi = boot["boot_rank_hi"].reindex(lb.models).to_numpy()
    order = np.argsort(boot["point_rank"].reindex(lb.models).to_numpy())
    adj = sum(1 for a, b in zip(order[:-1], order[1:]) if hi[a] < lo[b] or hi[b] < lo[a])
    rows.append({"scope": f"Verified full (M={M})", "layer": "naive bootstrap (marginal)",
                 "edge_density": float("nan"),
                 "adj_cert_frac": round(adj / (M - 1), 3),
                 "top1_rankset": f"[{int(lo[order[0]])},{int(hi[order[0]])}]",
                 "mean_rank_width": round(float(boot['boot_rank_width'].mean()), 1)})

    res_fs = run_ranksentry(lb, alpha=ALPHA, contam_mode="none")
    rows.append(_row(f"Verified full (M={M})", "+ finite-sample simultaneous (c=0)", res_fs))
    for c in (0.05, 0.10):
        res_c = run_ranksentry(lb, c=np.full((M, n), c), alpha=ALPHA, contam_mode="subtract")
        rows.append(_row(f"Verified full (M={M})", f"+ contamination c={c:.2f}", res_c))

    # ---- SWE-ABS top tier (29 agents) ----------------------------------------
    abs_df = loaders.load_swe_abs_audit()
    aud = [m for m in lb.models if m in set(abs_df["model"])]
    sub = lb.subset_models(aud)
    Ms, ns = sub.Y.shape

    res_s_fs = run_ranksentry(sub, alpha=ALPHA, contam_mode="none")
    rows.append(_row(f"SWE-ABS tier (M={Ms})", "finite-sample simultaneous (c=0)", res_s_fs))

    u = weak_oracle_u_from_audit_counts(sub, abs_df, delta=ALPHA, bound="clopper_pearson")
    res_s_u = run_ranksentry(sub, u=u, alpha=ALPHA, contam_mode="none")
    rows.append(_row(f"SWE-ABS tier (M={Ms})", "+ SWE-ABS detected-FP debit", res_s_u))
    for c in (0.05, 0.10):
        res_s_uc = run_ranksentry(sub, u=u, c=np.full((Ms, ns), c), alpha=ALPHA,
                                contam_mode="subtract")
        rows.append(_row(f"SWE-ABS tier (M={Ms})", f"+ debit + contamination c={c:.2f}", res_s_uc))

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    df.to_csv(f"{OUTDIR}/decomposition.csv", index=False)
    print(f"\nsaved -> {OUTDIR}/decomposition.csv")


if __name__ == "__main__":
    main()
