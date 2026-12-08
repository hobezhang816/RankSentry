"""Paired ceiling-deflated challenge certificate on real SWE-bench Verified.

Companion to run_reversal_audit.py. Same pre-registered candidate pairs (A higher
raw, small raw gap, A markedly dirtier by the published SWE-ABS expert FP rate), but
a STRONGER valid test for the clean reversal B > A: instead of comparing the marginal
endpoints (L_B > U_A), which adds two independent endpoint radii and ignores that the
two agents are scored on the SAME instances, the per-instance paired contrast is

    d_i = [ Y_B,i (1 - u^+_B) ]  -  [ Y_A,i (1 - u^-_A) ]            (v=0, pass-necessary)
        =  B's conservative clean floor  -  A's deflated clean ceiling

and certify B > A iff a one-sided lower confidence bound LCB(mean_i d_i) > 0. This
spends a single contrast radius and exploits positive cross-agent instance
correlation (Var(d) = Var(f)+Var(g)-2Cov < Var(f)+Var(g)), and pays a Bonferroni
factor of only the #candidate pairs, not O(M^2).

Level budget (joint 1-alpha): alpha/2 to the audit CP bounds (Bonferroni over the
one-sided agent-side events used), alpha/2 to the contrast LCBs (Bonferroni over the
#pairs, handled inside paired_dominance_certificate).

Writes outputs/paired_contrast.csv.
"""
import os
import numpy as np
import pandas as pd
from ranksentry.data import loaders
from ranksentry.audit.bounds import weak_oracle_u_from_audit_counts
from ranksentry.certify.concentration import clopper_pearson_interval
from ranksentry.certify.selection import paired_dominance_certificate
from ranksentry.pipeline import run_ranksentry

os.makedirs("outputs", exist_ok=True)
ALPHA = float(os.environ.get("RC_ALPHA", 0.05))
RAW_GAP = float(os.environ.get("RC_RAW_GAP", 0.04))   # "adjacent": raw within 4 pts
FP_GAP = float(os.environ.get("RC_FP_GAP", 0.05))     # A at least 5pts dirtier than B

lb = loaders.build_leaderboard("verified", min_resolved=5)
abs_df = loaders.load_swe_abs_audit()
audited = [m for m in lb.models if m in set(abs_df["model"])]
sub = lb.subset_models(audited, name="verified_sweabs")
am = abs_df.set_index("model")
raw = sub.raw_scores()
fp = (am["fp_count"] / am["n_resolved"]).reindex(sub.models)
idx = {m: i for i, m in enumerate(sub.models)}
Y = sub.Y.astype(float)                                  # (M, n) real outcome matrix

# DISCOVERY: pre-register candidate pairs from raw + SWE-ABS FP only (same rule as
# run_reversal_audit.py, so the two tests are evaluated on an identical candidate set).
cands = []
for A in sub.models:
    for B in sub.models:
        if A == B:
            continue
        if 0 < raw[A] - raw[B] <= RAW_GAP and fp[A] - fp[B] >= FP_GAP:
            cands.append((A, B))
K = len(cands)
print(f"[paired] pre-registered {K} candidate pairs "
      f"(raw_A>raw_B by <={RAW_GAP}, A dirtier by >={FP_GAP} SWE-ABS FP)\n")

# AUDIT bounds. alpha/2 split Bonferroni over the distinct one-sided agent-side events
# (an upper u^+ for every B that appears, a lower u^- for every A that appears).
B_agents = sorted({B for _, B in cands})
A_agents = sorted({A for A, _ in cands})
n_aud_events = max(len(B_agents) + len(A_agents), 1)
delta_aud = (ALPHA / 2.0) / n_aud_events


def _counts(m):
    return int(round(am.loc[m, "fp_count"])), int(round(am.loc[m, "n_resolved"]))


u_plus = {m: clopper_pearson_interval(*_counts(m), delta_aud, side="upper").hi for m in B_agents}
u_minus = {m: clopper_pearson_interval(*_counts(m), delta_aud, side="lower").lo for m in A_agents}

# MARGINAL baseline: RankSentry's global L/U partial order at the same audit input, to
# report the marginal L_B > U_A comparison.
u_mat = weak_oracle_u_from_audit_counts(sub, abs_df, delta=ALPHA / 2.0,
                                        bound="clopper_pearson")
res = run_ranksentry(sub, u=u_mat, alpha=ALPHA, contam_mode="none")
L, U = res.intervals.L, res.intervals.U

rows = []
for method in ("eb", "betting"):
    n_paired = n_marg = 0
    for A, B in cands:
        r = paired_dominance_certificate(
            Y[idx[B]], Y[idx[A]],
            u_plus_better=u_plus[B], u_minus_worse=u_minus[A],
            alpha=ALPHA, n_pairs=K, method=method,
            name_better=B, name_worse=A,
            L_better=float(L[idx[B]]), U_worse=float(U[idx[A]]),
        )
        n_paired += r.certified
        n_marg = sum(1 for a, b in cands if (float(L[idx[b]]) - float(U[idx[a]])) > 0)
        rows.append({"method": method, "A_higher_raw": A, "B_lower_raw": B,
                     "raw_A": round(raw[A], 3), "raw_B": round(raw[B], 3),
                     "fp_A": round(fp[A], 3), "fp_B": round(fp[B], 3),
                     "u_minus_A": round(u_minus[A], 3), "u_plus_B": round(u_plus[B], 3),
                     "paired_point_gap": round(r.point, 4),
                     "paired_lcb": round(r.lcb, 4),
                     "paired_certified": r.certified,
                     "marginal_gap": round(r.marginal_gap, 4),
                     "marginal_certified": r.marginal_certified})
    print(f"[paired/{method:7s}] certified reversals: paired={n_paired}/{K}  "
          f"marginal(L_B>U_A)={n_marg}/{K}  "
          f"median paired LCB={np.median([x['paired_lcb'] for x in rows if x['method']==method]):+.4f}")

df = pd.DataFrame(rows)
df.to_csv("outputs/paired_contrast.csv", index=False)

# Summary row set (one per method).
summ = (df.groupby("method")
          .agg(n_pairs=("A_higher_raw", "size"),
               paired_certified=("paired_certified", "sum"),
               marginal_certified=("marginal_certified", "sum"),
               median_paired_lcb=("paired_lcb", "median"),
               max_paired_lcb=("paired_lcb", "max"),
               median_marginal_gap=("marginal_gap", "median"))
          .reset_index())
summ.to_csv("outputs/paired_contrast_summary.csv", index=False)
print("\n" + summ.to_string(index=False))
print("\nsaved -> outputs/paired_contrast.csv, outputs/paired_contrast_summary.csv")
