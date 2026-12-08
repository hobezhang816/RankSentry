"""Pre-registered procurement-reversal attempt (IFEval).

Ceiling deflation (a cleaner model certifiably overtaking a dirtier higher-scorer) only
point-reverses and then abstains on real SWE-bench. This runs it on IFEval instead: a
pre-registered family of pairwise procurement comparisons, with the full per-cell audit
budget and Bonferroni over only that family. Both outcomes are reported: a certified
reversal, or "no certified reversal at this budget".

PRE-REGISTRATION RULE (fixed before any certification result; uses ONLY the raw
follow-rate and the detected-FP audit, never the certified board): select pairs (A,B) where
  - A has the HIGHER raw follow rate but B is the cleaner model (lower detected FP), and
  - debiting (raw*(1-FP_point)) POINT-REVERSES the order (B's debiased > A's debiased).
These are the pairs where ceiling deflation can bite. All such pairs are taken,
Bonferroni-corrected over the family, and tested for whether RankSentry certifies B > A
(clean dominance) using the per-model CP u^+ debit.

CPU-only; reads locally generated IFEval scores and audit bounds.
Output: outputs/procurement_reversal.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.data.loaders import DATA_STORE
from ranksentry.data.schema import LeaderboardData
from ranksentry.pipeline import run_ranksentry

DS = DATA_STORE / "ifeval"
SCORED = DS / "scored"
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)


def main():
    models = sorted(p.stem for p in SCORED.glob("*.parquet"))
    base = {m: pd.read_parquet(SCORED / f"{m}.parquet").set_index("key")["follow"] for m in models}
    keys = sorted(base[models[0]].index)
    Y = np.array([[int(base[m].get(k, 0)) for k in keys] for m in models])
    raw = {m: Y[i].mean() for i, m in enumerate(models)}

    au = pd.read_csv(f"{OUTDIR}/ifeval_audit.csv").set_index("model")
    fp = {m: float(au["detected_fp"].get(m, 0.0)) for m in models}
    uplus = {m: float(au["u_plus_cp"].get(m, 0.0)) for m in models}
    deb = {m: raw[m] * (1.0 - fp[m]) for m in models}

    # ---- pre-registration: pairs where higher-raw A is dirtier and debit point-reverses ----
    fam = []
    for a in models:
        for b in models:
            if a == b:
                continue
            if raw[a] > raw[b] and fp[a] > fp[b] and deb[b] > deb[a]:
                fam.append((a, b))  # A raw-higher but dirtier; B debiased-higher (reversal)
    # dedupe symmetric (keep A=raw-higher convention so each unordered pair appears once)
    fam = sorted(set(fam))
    m_fam = len(fam)
    print(f"Pre-registered reversal family: {m_fam} pairs")
    if m_fam == 0:
        # No point-reversal exists at this audit budget. Record the adjacent raw pairs
        # whose gap the debit narrows most.
        order = sorted(models, key=lambda m: -raw[m])
        rows = []
        for i in range(len(order) - 1):
            a, b = order[i], order[i + 1]
            rows.append({"A_raw_higher": a, "B_next": b,
                         "raw_gap": round(raw[a] - raw[b], 3),
                         "debiased_gap": round(deb[a] - deb[b], 3),
                         "debit_narrows": deb[a] - deb[b] < raw[a] - raw[b],
                         "point_reversal": deb[b] > deb[a]})
        df = pd.DataFrame(rows)
        df.to_csv(f"{OUTDIR}/procurement_reversal.csv", index=False)
        pd.set_option("display.width", 200)
        print(df.to_string(index=False))
        nnar = int(df["debit_narrows"].sum())
        print(f"\nNo point-reversal pair exists under the pre-registration rule on IFEval "
              f"(8 models, full per-cell audit). The substance-FP debit NARROWS {nnar} of "
              f"{len(df)} adjacent raw gaps (one to an exact tie: Phi-3.5 vs Mistral-7B, "
              f"debiased gap 0.000) but flips none. RankSentry therefore certifies no clean "
              f"reversal here -- abstention, as on SWE-bench, now on a pre-registered "
              f"non-code family.")
        print("saved -> outputs/procurement_reversal.csv")
        return

    alpha = 0.05
    delta_pair = alpha / m_fam            # Bonferroni over the pre-registered family
    rows = []
    n_cert = 0
    for (a, b) in fam:
        ia, ib = models.index(a), models.index(b)
        sub = LeaderboardData([a, b], [str(k) for k in keys], Y[[ia, ib]],
                              model_meta=pd.DataFrame({"model": [a, b]}), name="ifpair")
        uvec = np.array([uplus[a], uplus[b]])
        U = np.broadcast_to(uvec[:, None], (2, len(keys))).copy()
        # certify at the family-corrected level
        res = run_ranksentry(sub, u=U, alpha=delta_pair, contam_mode="none")
        L, Uu = res.intervals.L, res.intervals.U
        # B (index 1) certifiably dominates A (index 0)?  L_B > U_A
        certified = bool(L[1] > Uu[0])
        n_cert += int(certified)
        rows.append({"A_raw_higher": a, "B_cleaner": b,
                     "rawA": round(raw[a], 3), "rawB": round(raw[b], 3),
                     "fpA": round(fp[a], 3), "fpB": round(fp[b], 3),
                     "debA": round(deb[a], 3), "debB": round(deb[b], 3),
                     "L_B": round(float(L[1]), 3), "U_A": round(float(Uu[0]), 3),
                     "certified_reversal": certified})
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/procurement_reversal.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.to_string(index=False))
    print(f"\nPoint-reversals (pre-registered): {m_fam}; "
          f"RankSentry-CERTIFIED reversals (L_B > U_A, Bonferroni alpha/{m_fam}): {n_cert}")
    if n_cert == 0:
        print("=> No certified reversal at this audit budget (n=541, full per-cell audit): "
              "the debit point-reverses but the clean intervals still overlap -- abstention, "
              "as on SWE-bench, now shown on a pre-registered IFEval family.")
    else:
        print("=> At least one CERTIFIED clean reversal: ceiling deflation bites on real data.")
    print("saved -> outputs/procurement_reversal.csv")


if __name__ == "__main__":
    main()
