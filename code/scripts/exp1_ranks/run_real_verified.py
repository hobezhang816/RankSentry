"""Real certified-leaderboard result on SWE-bench Verified and Lite.

Shows: (1) naive bootstrap rank CIs vs RankCert finite-sample rank sets;
(2) contamination sensitivity -- how the certified partial order shrinks as the
inflation bound c grows (within Verified all instances are stale/pre-cutoff, so
contamination is unidentified and a fixed c is swept).

Writes committed artifacts so every reported number is traceable script->CSV:
  outputs/real_verified.csv             per-agent L/U/rank sets (Verified, c=0)
  outputs/real_leaderboard_summary.csv  Verified + Lite summary rows
  outputs/contamination_sensitivity.csv contamination sensitivity (Verified)
  outputs/real_verified_v1.txt          human-readable summary
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from rankcert.data import loaders
from rankcert.pipeline import naive_bootstrap_rank_ci, run_rankcert

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
pd.set_option("display.width", 170)
pd.set_option("display.max_colwidth", 46)

lines: list[str] = []
def log(s: str = "") -> None:
    print(s)
    lines.append(str(s))

GRID = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
summary_rows = []
sens_rows_verified = None

for bench in ("verified", "lite"):
    lb = loaders.build_leaderboard(bench, min_resolved=5)
    M, n = lb.Y.shape
    log(f"REAL SWE-bench {bench.capitalize()} leaderboard: M={M} agents x n={n} instances")

    boot = naive_bootstrap_rank_ci(lb, n_boot=2000, alpha=0.05)
    res0 = run_rankcert(lb, alpha=0.05, concentration="eb", simultaneity="bonferroni",
                        contam_mode="none")
    s0 = res0.summary()
    t = res0.cert.table.sort_values("point_rank")
    r1min, r1max = int(t.iloc[0]["rank_min"]), int(t.iloc[0]["rank_max"])

    summary_rows.append({
        "benchmark": f"SWE-bench {bench.capitalize()}", "M": M, "n": n,
        "boot_width": round(float(boot["boot_rank_width"].mean()), 1),
        "rankcert_width": round(s0["mean_rank_width"], 1),
        "top1_rankset": f"[{r1min},{r1max}]",
        "adj_cert_frac": round(s0["frac_adjacent_certified"], 4),
        "edge_density": round(s0["edge_density"], 3),
    })
    log(f"  naive bootstrap mean rank-width = {boot['boot_rank_width'].mean():.1f}")
    log(f"  RankCert (c=0) mean rank-set width = {s0['mean_rank_width']:.1f} / {M}; "
        f"raw-#1 rank set = [{r1min},{r1max}]")
    log(f"  adjacent-pair certifiable = {100*s0['frac_adjacent_certified']:.1f}%; "
        f"edge density = {s0['edge_density']:.3f} "
        f"({s0['n_certified_edges']} / {M*(M-1)//2} pairs)")

    if bench == "verified":
        # per-agent table (top of the leaderboard) for the committed CSV
        res0.cert.table.reset_index().to_csv(f"{OUTDIR}/real_verified.csv", index=False)
        st5 = res0.cert.top_k_status(5)
        log(f"  top-5 membership (c=0): certified-in={(st5=='in').sum()} "
            f"certified-out={(st5=='out').sum()} uncertain={(st5=='uncertain').sum()}")

        # contamination sensitivity sweep
        rows = []
        for cval in GRID:
            cmat = np.full((M, n), cval)
            res = run_rankcert(lb, c=cmat, alpha=0.05, concentration="eb",
                               simultaneity="bonferroni", contam_mode="subtract")
            s = res.summary(); s["c"] = cval
            rows.append(s)
        sens = pd.DataFrame(rows)[["c", "n_certified_edges", "edge_density",
                                   "frac_adjacent_certified", "mean_rank_width", "n_pinned_rank"]]
        sens.to_csv(f"{OUTDIR}/contamination_sensitivity.csv", index=False)
        sens_rows_verified = sens
        log("  contamination sensitivity (fixed c on all stale Verified):")
        for _, r in sens.iterrows():
            log(f"    c={r['c']:.2f}  edges={int(r['n_certified_edges'])}  "
                f"density={r['edge_density']:.4f}  rank_width={r['mean_rank_width']:.1f}")
    log("")

summary = pd.DataFrame(summary_rows)
summary.to_csv(f"{OUTDIR}/real_leaderboard_summary.csv", index=False)
log("=== real certified leaderboards ===")
log(summary.to_string(index=False))

with open(f"{OUTDIR}/real_verified_v1.txt", "w") as fh:
    fh.write("RankCert -- real certified leaderboards on SWE-bench Verified & Lite\n")
    fh.write("Source: swe-bench/experiments results (real per-instance Y); instance "
             "universe reconstructed from the experiments outcome files (no HuggingFace).\n")
    fh.write("alpha=0.05, empirical-Bernstein concentration, Bonferroni over 2M endpoints. "
             "u=0 (audit applied separately), contamination via fixed-c sweep.\n\n")
    fh.write("\n".join(lines) + "\n")
log(f"\nsaved -> {OUTDIR}/real_verified.csv, real_leaderboard_summary.csv, "
    f"contamination_sensitivity.csv, real_verified_v1.txt")
