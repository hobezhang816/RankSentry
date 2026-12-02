"""Certified Arena-Hard board: apply the weak-judge audit (u^+, v^+) to RankCert.

Combines the base Arena-Hard board with the panel audit (outputs/arena_audit.csv):
  u^+ = CP-upper detected FP among weak wins  -> debits the floor (Eq.3)
  u^- = detected FP (point/lower bound)       -> deflates the ceiling (ceiling deflation)
  v^+ = CP-upper detected FN among weak no-wins-> inflates the ceiling for false negatives (Eq.4)
all broadcast per model across questions. Reports the raw judge ranking vs the certified
partial order / rank sets, and the FDR-gated deployment set, to show that on a
cross-domain LLM-judge board the same conclusions hold: most fine judge-distinctions are
not certifiable, and the audit can reorder judge-gaming models (ceiling deflation).

Writes outputs/arena_certified.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import beta

from rankcert.certify.selection import certified_gate
from rankcert.pipeline import run_rankcert


def _cp_upper(k, n, delta):
    if n == 0:
        return 1.0
    return 1.0 if k >= n else float(beta.ppf(1 - delta, k + 1, n - k))
import importlib.util
spec = importlib.util.spec_from_file_location("rah", "scripts/crossbench/run_arenahard.py")
rah = importlib.util.module_from_spec(spec); spec.loader.exec_module(rah)

OUTDIR = "outputs"
ALPHA = 0.05


def main():
    lb = rah.build_arena_leaderboard()
    M, n = lb.Y.shape
    raw = lb.Y.mean(axis=1)
    aud = pd.read_csv(f"{OUTDIR}/arena_audit.csv").set_index("model")
    # FAMILYWISE audit bounds: split the audit error budget across all 2M (FP+FN) rates.
    delta_aud = 0.05 / (2 * M)
    u_plus, v_plus = [], []
    for m in lb.models:
        if m in aud.index:
            np_ = int(aud.loc[m, "n_pos_audited"]); kfp = int(round(aud.loc[m, "detected_fp"] * np_)) if np_ else 0
            nn_ = int(aud.loc[m, "n_neg_audited"]); kfn = int(round(aud.loc[m, "detected_fn"] * nn_)) if nn_ else 0
            u_plus.append(_cp_upper(kfp, np_, delta_aud)); v_plus.append(_cp_upper(kfn, nn_, delta_aud))
        else:
            u_plus.append(0.0); v_plus.append(0.0)
    u_plus = np.array(u_plus); v_plus = np.array(v_plus)
    U = np.broadcast_to(u_plus[:, None], (M, n)).copy()
    # u^- (ceiling deflation) requires a valid LOWER FP bound; the point detected-FP is
    # NOT one, so the certified table uses u^-=0 (no ceiling deflation). The point
    # detected FP is reported only as a separate sensitivity.
    UL = np.zeros((M, n))
    V = np.broadcast_to(v_plus[:, None], (M, n)).copy()

    base = run_rankcert(lb, alpha=ALPHA, contam_mode="none")
    cert = run_rankcert(lb, u=U, u_lower=UL, v=V, alpha=ALPHA, contam_mode="none")
    sb, sc = base.summary(), cert.summary()

    def top1(res):
        t = res.cert.table.sort_values("point_rank").iloc[0]
        return f"[{int(t['rank_min'])},{int(t['rank_max'])}]"

    # FDR deployment gate at a win-rate bar tau (clean), naive vs audited
    rows = []
    for tau in (0.30, 0.40, 0.50):
        gn = certified_gate(lb, tau, alpha=0.10, contam_mode="none")
        gr = certified_gate(lb, tau, alpha=0.10, u=U, contam_mode="none")
        rows.append({"tau": tau, "naive_certified": int(gn.selected.sum()),
                     "rankcert_certified": int(gr.selected.sum())})
    gate = pd.DataFrame(rows)

    summary = pd.DataFrame([
        {"config": "finite-sample only", "edge_density": round(sb["edge_density"], 3),
         "adj_cert_frac": round(sb["frac_adjacent_certified"], 4), "top1_set": top1(base),
         "mean_rank_width": round(sb["mean_rank_width"], 1)},
        {"config": "+ judge audit (u^+,v^+)", "edge_density": round(sc["edge_density"], 3),
         "adj_cert_frac": round(sc["frac_adjacent_certified"], 4), "top1_set": top1(cert),
         "mean_rank_width": round(sc["mean_rank_width"], 1)},
    ])
    summary.to_csv(f"{OUTDIR}/arena_certified.csv", index=False)
    gate.to_csv(f"{OUTDIR}/arena_gate.csv", index=False)
    print("Arena-Hard certified board (35 models x", n, "questions):")
    print(summary.to_string(index=False))
    print("\nFDR deployment gate (win-rate bar tau, alpha=0.10):")
    print(gate.to_string(index=False))
    print(f"\nmedian detected FP (point)={aud['detected_fp'].median():.3f}  FN={aud['detected_fn'].median():.3f}")
    print(f"median familywise CP-upper u^+={np.median(u_plus):.3f}  v^+={np.median(v_plus):.3f} "
          f"(delta_aud=0.05/{2*M}); certified table uses u^-=0 (valid)")
    print(f"saved -> {OUTDIR}/arena_certified.csv, {OUTDIR}/arena_gate.csv")


if __name__ == "__main__":
    main()
