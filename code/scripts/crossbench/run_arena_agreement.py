"""Inter-adjudicator agreement on the Arena-Hard audit (robustness check).

The median 43.8% detected FP could be a single-adjudicator artifact (Qwen harsher /
baseline-favoring) rather than a property of the GPT-4 judge. The
SAME sampled cells (fixed seed) are re-run with a SECOND independent strong adjudicator
from a different family (Llama-3.3-70B-Instruct) and compared. If the two adjudicators agree on a
large fraction of cells and both report a high detected-FP, the disagreement with the weak
judge is robust; if they disagree, the detected rate is adjudicator-dependent.

Reads outputs/arena_audit_cells.csv (Qwen) and outputs/arena_audit_llama_cells.csv (Llama).
Writes outputs/arena_agreement.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

OUTDIR = "outputs"


def _kappa(a, b):
    n = len(a)
    po = np.mean(a == b)
    pa1 = np.mean(a); pb1 = np.mean(b)
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return (po - pe) / (1 - pe) if (1 - pe) > 0 else float("nan"), po


def main():
    q = pd.read_csv(f"{OUTDIR}/arena_audit_cells.csv")
    l = pd.read_csv(f"{OUTDIR}/arena_audit_llama_cells.csv")
    m = q.merge(l, on=["model", "qid", "weak_win"], suffixes=("_qwen", "_llama"))
    kappa, agree = _kappa(m["panel_win_qwen"].values, m["panel_win_llama"].values)
    # detected FP per adjudicator (among weak wins): panel says NOT a win
    wp = m[m["weak_win"] == 1]
    fp_q = float((wp["panel_win_qwen"] == 0).mean())
    fp_l = float((wp["panel_win_llama"] == 0).mean())
    wn = m[m["weak_win"] == 0]
    fn_q = float((wn["panel_win_qwen"] == 1).mean())
    fn_l = float((wn["panel_win_llama"] == 1).mean())
    # per-model detected-FP correlation across adjudicators
    pmq = wp.groupby("model")["panel_win_qwen"].apply(lambda s: (s == 0).mean())
    pml = wp.groupby("model")["panel_win_llama"].apply(lambda s: (s == 0).mean())
    from scipy.stats import spearmanr
    rho, _ = spearmanr(pmq, pml)
    row = {"n_cells": len(m), "cell_agreement": round(agree, 3), "cohens_kappa": round(kappa, 3),
           "qwen_detected_fp": round(fp_q, 3), "llama_detected_fp": round(fp_l, 3),
           "qwen_detected_fn": round(fn_q, 3), "llama_detected_fn": round(fn_l, 3),
           "per_model_fp_spearman": round(float(rho), 3)}
    pd.DataFrame([row]).to_csv(f"{OUTDIR}/arena_agreement.csv", index=False)
    print("Inter-adjudicator agreement (Qwen2.5-72B vs Llama-3.3-70B), same cells:")
    for k, v in row.items():
        print(f"  {k}: {v}")
    verdict = ("ROBUST: both adjudicators report a high detected FP and agree on most cells"
               if (fp_q > 0.25 and fp_l > 0.25 and agree > 0.7)
               else "ADJUDICATOR-DEPENDENT: report the detected rate as adjudicator-relative only")
    print(f"\n=> {verdict}")
    print(f"saved -> {OUTDIR}/arena_agreement.csv")


if __name__ == "__main__":
    main()
