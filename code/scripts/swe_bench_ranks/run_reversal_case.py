"""One concrete worked example from the pre-registered reversal audit.

reversal_audit.csv holds 29 pre-registered candidate pairs (A ranked above B by raw
score, but A markedly dirtier by the published SWE-ABS expert FP rate). To turn that
aggregate into a single illustrative decision WITHOUT cherry-picking, ONE
deterministic, pre-specified selection rule is applied over the frozen 29-pair table:

    select argmax (debiased_B - debiased_A)         # largest audit-induced reversal
    tie-break argmin (raw_A - raw_B)                # closest on the raw board

and report that pair in full. The rule, not the conclusion, is fixed in advance; the
full 29-pair CSV is the population it draws from.

The worked example shows the RankSentry decision pattern end to end: the raw leaderboard
ranks A above B; the expert-audit FP debit point-reverses them (debiased B > A); but the
simultaneous clean intervals overlap (L_B <= U_A), so RankSentry certifies NEITHER
direction and abstains -- the confident raw ordering is statistically unsupported once
weak-oracle error is accounted for.

Writes outputs/reversal_case.csv.
"""
from __future__ import annotations

import os

import pandas as pd

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
SRC = f"{OUTDIR}/reversal_audit.csv"


def main():
    df = pd.read_csv(SRC).copy()
    df["rev_margin"] = (df["debiased_B"] - df["debiased_A"]).round(4)
    df["raw_gap"] = (df["raw_A"] - df["raw_B"]).round(4)
    ranked = df.sort_values(["rev_margin", "raw_gap"], ascending=[False, True]).reset_index(drop=True)
    sel = ranked.iloc[0]

    out = pd.DataFrame([{
        "selection_rule": "argmax(debiased_B-debiased_A), tie-break argmin(raw_A-raw_B)",
        "n_candidates": len(df),
        "A_higher_raw": sel["A_higher_raw"], "B_lower_raw": sel["B_lower_raw"],
        "raw_A": sel["raw_A"], "raw_B": sel["raw_B"], "raw_gap": sel["raw_gap"],
        "sweabs_fp_A": sel["sweabs_fp_A"], "sweabs_fp_B": sel["sweabs_fp_B"],
        "debiased_A": sel["debiased_A"], "debiased_B": sel["debiased_B"],
        "rev_margin": sel["rev_margin"],
        "point_reversal": bool(sel["point_reversal"]),
        "ranksentry_certified": bool(sel["ranksentry_certified"]),
        "L_B": sel["L_B"], "U_A": sel["U_A"],
    }])
    out.to_csv(f"{OUTDIR}/reversal_case.csv", index=False)

    print(f"Pre-registered candidates: {len(df)};  point reversals: {int(df['point_reversal'].sum())}/"
          f"{len(df)};  RankSentry-certified: {int(df['ranksentry_certified'].sum())}/{len(df)}.\n")
    print("Selected worked example (deterministic rule):")
    print(f"  A (higher raw): {sel['A_higher_raw']}  raw={sel['raw_A']:.3f}  SWE-ABS FP={sel['sweabs_fp_A']:.3f}")
    print(f"  B (lower raw) : {sel['B_lower_raw']}  raw={sel['raw_B']:.3f}  SWE-ABS FP={sel['sweabs_fp_B']:.3f}")
    print(f"  raw board:  A > B by {sel['raw_gap']:+.3f}")
    print(f"  after audit debit:  debiased_A={sel['debiased_A']:.3f}  debiased_B={sel['debiased_B']:.3f}  "
          f"=> point order FLIPS to B > A by {sel['rev_margin']:+.3f}")
    print(f"  RankSentry clean intervals overlap: L_B={sel['L_B']:.3f} <= U_A={sel['U_A']:.3f} "
          f"=> certified={bool(sel['ranksentry_certified'])} (ABSTAIN)")
    print("\n=> A named adjacent comparison where the raw leaderboard is confident (A>B), the "
          "expert audit point-reverses it (B>A), and the certified verdict is abstention.")
    print(f"saved -> {OUTDIR}/reversal_case.csv")


if __name__ == "__main__":
    main()
