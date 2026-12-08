"""REAL weak-oracle certified leaderboard on SWE-bench Verified (29 SWE-ABS-audited agents).

Uses the published SWE-ABS adversarial audit (real per-model false-positive counts)
as the weak-oracle bound u, then asks: of SWE-ABS's point re-ranking, how much is
statistically certifiable once finite-sample + weak-oracle uncertainty is
propagated? Baselines: raw leaderboard order, SWE-ABS point re-ranking.
"""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from ranksentry.audit.bounds import weak_oracle_u_from_audit_counts
from ranksentry.data import loaders
from ranksentry.pipeline import run_ranksentry

OUT = "outputs/swe_abs_rank_audit.txt"
lines = []
def log(s=""):
    print(s); lines.append(str(s))

lb = loaders.build_leaderboard("verified", min_resolved=5)
abs_df = loaders.load_swe_abs_audit()
audited = [m for m in lb.models if m in set(abs_df["model"])]
sub = lb.subset_models(audited, name="verified_sweabs")
log(f"REAL weak-oracle certified leaderboard: {sub.M} SWE-ABS-audited agents x {sub.n} Verified instances\n")

am = abs_df.set_index("model")
fp_rate = (am["fp_count"] / am["n_resolved"]).reindex(audited)
log("=== real SWE-ABS weak-oracle FP rates (top agents) ===")
log(f"  detected FP-among-passes: min={fp_rate.min():.3f} median={fp_rate.median():.3f} max={fp_rate.max():.3f}")
log(f"  SWE-ABS reorders rank by up to {int((am['newRank']-am['oldRank']).abs().max())} positions\n")

# baselines: raw order vs SWE-ABS point re-rank
orig_rank = am["oldRank"].reindex(audited)
abs_rank = am["newRank"].reindex(audited)
tau = kendalltau(orig_rank, abs_rank).statistic
n_flips = sum(1 for a in range(len(audited)) for b in range(a+1, len(audited))
              if (orig_rank.iloc[a]-orig_rank.iloc[b]) * (abs_rank.iloc[a]-abs_rank.iloc[b]) < 0)
n_pairs = sub.M*(sub.M-1)//2
log("=== baseline: raw leaderboard vs SWE-ABS POINT re-ranking ===")
log(f"  Kendall-tau(raw, SWE-ABS) = {tau:.3f}")
log(f"  SWE-ABS flips {n_flips}/{n_pairs} ({100*n_flips/n_pairs:.1f}%) of pairwise orderings vs raw\n")

# RankSentry: real weak-oracle u (CP-upper on SWE-ABS detected FP), finite-sample, alpha=0.05
u = weak_oracle_u_from_audit_counts(sub, abs_df, delta=0.05/2, bound="clopper_pearson", scale=1.0)
res_u = run_ranksentry(sub, u=u, alpha=0.05, contam_mode="none")
res0 = run_ranksentry(sub, alpha=0.05, contam_mode="none")  # no correction
s_u, s_0 = res_u.summary(), res0.summary()
log("=== RankSentry certified partial order ===")
log(f"  no correction      : certified edges {s_0['n_certified_edges']}/{n_pairs} "
    f"(density {s_0['edge_density']:.3f}), mean rank-set width {s_0['mean_rank_width']:.1f}")
log(f"  + REAL weak-oracle : certified edges {s_u['n_certified_edges']}/{n_pairs} "
    f"(density {s_u['edge_density']:.3f}), mean rank-set width {s_u['mean_rank_width']:.1f}")

# of SWE-ABS's flips, how many does RankSentry actually certify (in EITHER order)?
dom = res_u.cert.dominance
mod_idx = {m: i for i, m in enumerate(sub.models)}
certified_flips = 0
for a in range(len(audited)):
    for b in range(a+1, len(audited)):
        ia, ib = mod_idx[audited[a]], mod_idx[audited[b]]
        if dom[ia, ib] or dom[ib, ia]:
            certified_flips += 1
log(f"  of the {n_pairs} pairs, RankSentry (real u) certifies {certified_flips} "
    f"({100*certified_flips/n_pairs:.1f}%); the other {n_pairs-certified_flips} are within "
    f"weak-oracle+finite-sample uncertainty (SWE-ABS's re-rankings there are unsupported)\n")

# u-sensitivity (partial-identification): scale the FP rate up
log("=== partial-identification u-sensitivity (scale real FP rate) ===")
for sc in (1.0, 1.5, 2.0):
    usc = weak_oracle_u_from_audit_counts(sub, abs_df, delta=0.05/2, scale=sc)
    r = run_ranksentry(sub, u=usc, alpha=0.05, contam_mode="none")
    log(f"  scale={sc}: certified edges {r.summary()['n_certified_edges']}/{n_pairs} "
        f"(density {r.summary()['edge_density']:.3f})")

# top-1: can ANY agent be certified #1?
top1_status = res_u.cert.top_k_status(1)
log(f"\n  agents certifiable as the unique #1: {(top1_status=='in').sum()}; "
    f"certified rank-1 set size for raw-top model = "
    f"[{int(res_u.cert.table.iloc[0]['rank_min'])},{int(res_u.cert.table.iloc[0]['rank_max'])}]")

# Per-agent CSV: raw score, SWE-ABS FP rate, certified rank set
import os
os.makedirs("outputs", exist_ok=True)
tbl = res_u.cert.table.reset_index()[["model", "reference", "rank_min", "rank_max", "rank_width"]]
tbl = tbl.rename(columns={"reference": "raw_score"})
tbl["swe_abs_fp_rate"] = tbl["model"].map(fp_rate.to_dict())
tbl["swe_abs_old_rank"] = tbl["model"].map(am["oldRank"].to_dict())
tbl["swe_abs_new_rank"] = tbl["model"].map(am["newRank"].to_dict())
tbl.sort_values("raw_score", ascending=False).to_csv("outputs/swe_abs_weakoracle.csv", index=False)

with open(OUT, "w") as fh:
    fh.write("\n".join(lines) + "\n")
log(f"\nsaved -> {OUT}, outputs/swe_abs_weakoracle.csv")
