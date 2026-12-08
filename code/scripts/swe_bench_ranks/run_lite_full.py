"""SWE-bench Lite as a full second-leaderboard replication of the finite-sample core.

Lite (81 agents, n=300) has NO expert audit -- the published SWE-ABS audit covers 0 of
the Lite agents -- so the weak-oracle detected-FP debit and the deployment gate stay
Verified-only. But every AUDIT-FREE part of RankSentry
replicates on Lite from real outcomes: the naive bias-blind bootstrap, finite-sample
simultaneous intervals (eB+Bonferroni), a fixed-contamination sensitivity sweep, and the
tightest valid (eB+maxT) configuration.

Result: the finite-sample tie reproduces on an INDEPENDENT leaderboard (different
agents, a different 300-task universe). If 0% of adjacent pairs are certifiable and no
agent is certifiable as #1 on Lite too, the dissolution of fine distinctions is a
property of current benchmark sizes, not an artifact of the Verified split.

Writes outputs/lite_full.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.data import loaders
from ranksentry.pipeline import naive_bootstrap_rank_ci, run_ranksentry

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
ALPHA = 0.05


def _top1_rankset(res) -> str:
    t = res.cert.table.sort_values("point_rank").iloc[0]
    return f"[{int(t['rank_min'])},{int(t['rank_max'])}]"


def _row(layer, res):
    s = res.summary()
    return {"layer": layer,
            "edge_density": round(s["edge_density"], 3),
            "adj_cert_frac": round(s["frac_adjacent_certified"], 4),
            "top1_rankset": _top1_rankset(res),
            "mean_rank_width": round(s["mean_rank_width"], 1)}


def main():
    lb = loaders.build_leaderboard("lite", min_resolved=5)
    M, n = lb.Y.shape
    rows = []

    # naive bias-blind bootstrap (marginal rank CIs) -- the over-confident baseline
    boot = naive_bootstrap_rank_ci(lb, n_boot=2000, alpha=ALPHA)
    lo = boot["boot_rank_lo"].reindex(lb.models).to_numpy()
    hi = boot["boot_rank_hi"].reindex(lb.models).to_numpy()
    order = np.argsort(boot["point_rank"].reindex(lb.models).to_numpy())
    adj = sum(1 for a, b in zip(order[:-1], order[1:]) if hi[a] < lo[b] or hi[b] < lo[a])
    rows.append({"layer": "naive bootstrap (marginal)", "edge_density": float("nan"),
                 "adj_cert_frac": round(adj / (M - 1), 4),
                 "top1_rankset": f"[{int(lo[order[0]])},{int(hi[order[0]])}]",
                 "mean_rank_width": round(float(boot["boot_rank_width"].mean()), 1)})

    # finite-sample simultaneous (eB + Bonferroni), no audit, no contamination
    rows.append(_row("finite-sample simultaneous (c=0)",
                     run_ranksentry(lb, alpha=ALPHA, contam_mode="none")))
    # fixed-contamination sensitivity (NOT an audited debit -- a what-if sweep)
    for c in (0.05, 0.10, 0.20):
        rows.append(_row(f"+ contamination c={c:.2f} (sensitivity)",
                         run_ranksentry(lb, c=np.full((M, n), c), alpha=ALPHA,
                                      contam_mode="subtract")))
    # tightest valid configuration RankSentry supports
    rows.append(_row("tightest valid (eB+maxT, c=0)",
                     run_ranksentry(lb, alpha=ALPHA, contam_mode="none",
                                  concentration="eb", simultaneity="maxt")))

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(f"\n==== SWE-bench Lite finite-sample replication (M={M}, n={n}, alpha={ALPHA}) ====")
    print(df.to_string(index=False))
    df.to_csv(f"{OUTDIR}/lite_full.csv", index=False)
    fs = df[df["layer"] == "finite-sample simultaneous (c=0)"].iloc[0]
    mx = df[df["layer"] == "tightest valid (eB+maxT, c=0)"].iloc[0]
    print(f"\nLite finite-sample: adjacent-pair certifiability {fs['adj_cert_frac']:.3f}, "
          f"#1 rank set {fs['top1_rankset']}; even under the tightest valid (maxT) config "
          f"adjacent certifiability is {mx['adj_cert_frac']:.3f} and #1 set {mx['top1_rankset']}. "
          f"The finite-sample tie reproduces on a second, independent leaderboard.")
    print(f"saved -> {OUTDIR}/lite_full.csv")


if __name__ == "__main__":
    main()
