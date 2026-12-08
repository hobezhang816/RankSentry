"""Pre-registered, non-circular reversal audit (discovery / confirmation separation).

DISCOVERY (signals independent of the LLM judge): among the SWE-ABS-audited Verified
agents, pre-register candidate reversal pairs (A above B by raw score, small raw gap,
but A markedly dirtier by the *published* SWE-ABS expert FP rate). These are the
natural "looks-better-but-overfit" candidates; the selection uses only raw scores and
the external SWE-ABS audit, never the judge.

CONFIRMATION: for each pre-registered pair, ask (i) does debiasing by the SWE-ABS FP
*point*-reverse the order, and (ii) does RankSentry *certify* the reversal (cleaner B's
clean floor above dirtier A's clean ceiling) at alpha=0.05? All pairs are written out,
certified or not.

Writes outputs/reversal_audit.csv.
"""
import os
import numpy as np
import pandas as pd
from ranksentry.data import loaders
from ranksentry.audit.bounds import weak_oracle_u_from_audit_counts
from ranksentry.pipeline import run_ranksentry

os.makedirs("outputs", exist_ok=True)
RAW_GAP = float(os.environ.get("RC_RAW_GAP", 0.04))   # "adjacent": raw within 4 pts
FP_GAP = float(os.environ.get("RC_FP_GAP", 0.05))     # A at least 5pts dirtier than B

lb = loaders.build_leaderboard("verified", min_resolved=5)
abs_df = loaders.load_swe_abs_audit()
audited = [m for m in lb.models if m in set(abs_df["model"])]
sub = lb.subset_models(audited, name="verified_sweabs")
am = abs_df.set_index("model")
raw = sub.raw_scores()
fp = (am["fp_count"] / am["n_resolved"]).reindex(sub.models)

# DISCOVERY: pre-register candidate pairs from raw + SWE-ABS FP only
cands = []
for A in sub.models:
    for B in sub.models:
        if A == B:
            continue
        if 0 < raw[A] - raw[B] <= RAW_GAP and fp[A] - fp[B] >= FP_GAP:
            cands.append((A, B))
print(f"[reversal] pre-registered {len(cands)} candidate pairs "
      f"(raw_A>raw_B by <={RAW_GAP}, A dirtier by >={FP_GAP} SWE-ABS FP)\n")

# CONFIRMATION: RankSentry with the real SWE-ABS u (CP-upper), alpha=0.05
u = weak_oracle_u_from_audit_counts(sub, abs_df, delta=0.05 / 2, bound="clopper_pearson")
res = run_ranksentry(sub, u=u, alpha=0.05, contam_mode="none")
idx = {m: i for i, m in enumerate(sub.models)}
L, U = res.intervals.L, res.intervals.U
dom = res.cert.dominance

rows, n_point, n_cert = [], 0, 0
for A, B in cands:
    cleanA, cleanB = raw[A] * (1 - fp[A]), raw[B] * (1 - fp[B])
    point_rev = cleanB > cleanA                       # debiased point reversal
    cert_rev = bool(dom[idx[B], idx[A]])              # RankSentry certifies B > A
    n_point += point_rev; n_cert += cert_rev
    rows.append({"A_higher_raw": A, "B_lower_raw": B,
                 "raw_A": round(raw[A], 3), "raw_B": round(raw[B], 3),
                 "sweabs_fp_A": round(fp[A], 3), "sweabs_fp_B": round(fp[B], 3),
                 "debiased_A": round(cleanA, 3), "debiased_B": round(cleanB, 3),
                 "point_reversal": point_rev, "ranksentry_certified": cert_rev,
                 "L_B": round(L[idx[B]], 3), "U_A": round(U[idx[A]], 3)})
df = pd.DataFrame(rows)
df.to_csv("outputs/reversal_audit.csv", index=False)
print(df.to_string(index=False) if len(df) else "  (no candidate pairs)")
print(f"\n[reversal] point reversals (debiased order flips): {n_point}/{len(cands)}")
print(f"[reversal] RankSentry-CERTIFIED reversals (L_B > U_A, alpha=0.05): {n_cert}/{len(cands)}")
print("=> the external SWE-ABS audit point-reverses several 'looks-better' pairs, but at "
      f"n=500 the clean intervals overlap, so RankSentry "
      f"{'certifies '+str(n_cert) if n_cert else 'certifies NONE'} of them --- the "
      "reorderings are point estimates only.")
print("\nsaved -> outputs/reversal_audit.csv")
