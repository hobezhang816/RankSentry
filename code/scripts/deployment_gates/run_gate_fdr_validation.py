"""Cross-judge gate-FDR validation on a real board.

On real SWE-bench there is no complete clean ground truth, so the gate's FDR claim can
only be simulation-validated there. Here it is validated on the REAL IFEval board using
held-out judge labels to AVOID CIRCULARITY:

  - the gate DEBITS the weak (format-checker) score with judge J1's detected substance-FP
    (CP upper bound u^+), exactly as in the main pipeline;
  - the CLEAN TRUTH each model is scored against is defined by the INDEPENDENT judge J2
    (different 70B family), never the debiting judge;
  - the reported quantity is the empirical clean false-discovery proportion (FDP) of the
    admitted set: fraction of admitted models whose J2-clean follow-rate <= tau.

BOTH directions are run (Qwen debits / Llama truth, and swapped), bootstrapping the 541
prompts (B resamples) for FDR = E[FDP] and a 90% CI. Naive e-BH (raw score, audit-blind) is
the baseline. FDP is defined 0 when nothing is admitted.

Output: outputs/gate_fdr_validation.csv (CPU-only; reads locally generated judge labels).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import beta

from ranksentry.data.loaders import DATA_STORE
from ranksentry.certify.selection import certified_gate
from ranksentry.data.schema import LeaderboardData

DS = DATA_STORE / "ifeval"
SCORED = DS / "scored"
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
ALPHA = 0.10          # gate FDR target
B = 500               # prompt bootstrap resamples
DELTA_AUD = 0.05      # familywise audit level base (divided by M below)
RNG = np.random.default_rng(20260624)


def cp_upper(k: int, nn: int, delta: float) -> float:
    """Clopper-Pearson upper bound on a rate with k successes / nn trials at level delta."""
    if nn == 0:
        return 1.0
    if k >= nn:
        return 1.0
    return float(beta.ppf(1.0 - delta, k + 1, nn - k))


def main():
    models = sorted(p.stem for p in SCORED.glob("*.parquet"))
    if not models:
        print("no IFEval scored models"); return
    base = {m: pd.read_parquet(SCORED / f"{m}.parquet").set_index("key")["follow"] for m in models}
    keys = sorted(base[models[0]].index)
    Y = np.array([[int(base[m].get(k, 0)) for k in keys] for m in models])
    M, n = Y.shape
    raw = Y.mean(1)

    cells = pd.read_csv(f"{OUTDIR}/ifeval_audit_llama_cells.csv")
    # per-model audited counts + detected substance-FP (1 - genuine) for each judge
    fp_point, u_plus = {}, {}
    for j, col in [("qwen", "genuine_qwen"), ("llama", "genuine_llama")]:
        fp_point[j], u_plus[j] = {}, {}
        for m in models:
            g = cells[cells["model"] == m][col].values
            nn = g.size
            kfp = int((g == 0).sum())          # substance failures = not genuine
            fp_point[j][m] = kfp / nn if nn else 0.0
            u_plus[j][m] = cp_upper(kfp, nn, DELTA_AUD / M)

    def clean_truth(judge):  # point clean follow-rate under held-out judge
        return np.array([raw[i] * (1.0 - fp_point[judge][m]) for i, m in enumerate(models)])

    def u_vec(judge):
        return np.array([u_plus[judge][m] for m in models])

    lb = LeaderboardData(models, [str(k) for k in keys], Y,
                         model_meta=pd.DataFrame({"model": models}), name="ifeval")

    # representative bars spanning the clean-score range
    taus = [0.40, 0.45, 0.50, 0.55, 0.60]
    directions = [("Qwen", "Llama"), ("Llama", "Qwen")]

    rows = []
    for debit_j, truth_j in directions:
        dj, tj = debit_j.lower(), truth_j.lower()
        truth = clean_truth(tj)
        uv = u_vec(dj)
        U = np.broadcast_to(uv[:, None], (M, n)).copy()
        for tau in taus:
            truly_above = truth > tau               # held-out clean truth
            n_good = int(truly_above.sum())
            # bootstrap prompts
            fdp_naive, fdp_rc, adm_naive, adm_rc, miss_naive, miss_rc = ([] for _ in range(6))
            for _ in range(B):
                cols = RNG.integers(0, n, n)
                Yb = Y[:, cols]
                lbb = LeaderboardData(models, [f"b{p}" for p in range(n)], Yb,
                                      model_meta=pd.DataFrame({"model": models}), name="ifeval")
                Ub = U[:, cols]
                gn = certified_gate(lbb, tau, alpha=ALPHA, contam_mode="none").selected
                gr = certified_gate(lbb, tau, alpha=ALPHA, u=Ub, contam_mode="none").selected
                for sel, fdp_l, adm_l, miss_l in [(gn, fdp_naive, adm_naive, miss_naive),
                                                  (gr, fdp_rc, adm_rc, miss_rc)]:
                    ns = int(sel.sum())
                    false_adm = int((sel & ~truly_above).sum())
                    fdp_l.append(false_adm / ns if ns else 0.0)
                    adm_l.append(ns)
                    # missed-good: truly above tau but not admitted
                    miss_l.append(int((truly_above & ~sel).sum()) / n_good if n_good else 0.0)

            def stat(a):
                a = np.array(a); return a.mean(), np.quantile(a, 0.05), np.quantile(a, 0.95)
            for method, fdp_l, adm_l, miss_l in [("naive e-BH", fdp_naive, adm_naive, miss_naive),
                                                 ("RankSentry e-BH", fdp_rc, adm_rc, miss_rc)]:
                fdr, flo, fhi = stat(fdp_l)
                adm = np.mean(adm_l)
                miss = np.mean(miss_l)
                rows.append({"debit_judge": debit_j, "truth_judge": truth_j, "tau": tau,
                             "method": method, "n_truly_above": n_good,
                             "clean_FDR": round(fdr, 3), "FDR_lo": round(flo, 3),
                             "FDR_hi": round(fhi, 3), "mean_admitted": round(adm, 2),
                             "missed_good": round(miss, 3)})

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/gate_fdr_validation.csv", index=False)
    pd.set_option("display.width", 200)
    print("Cross-judge gate-FDR validation (IFEval, held-out judge = clean truth):")
    print(df.to_string(index=False))
    # summary
    naive_max = df[df["method"] == "naive e-BH"]["clean_FDR"].max()
    rc_max = df[df["method"] == "RankSentry e-BH"]["clean_FDR"].max()
    print(f"\nworst-case clean-FDR over all tau/directions:  naive={naive_max:.3f}  "
          f"RankSentry={rc_max:.3f}  (target alpha={ALPHA})")
    print("saved -> outputs/gate_fdr_validation.csv")


if __name__ == "__main__":
    main()
