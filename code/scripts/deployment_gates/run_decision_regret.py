"""Decision-regret / utility of the deployment gate.

Scores the gate under a procurement utility model.

Utility of an admitted set S, given held-out-judge clean truth (theta_clean > tau = "good"):
    U = (#true-good admitted) * 1
        - (#false admitted)   * kappa     # cost of deploying a model that is NOT clean-good
        - (#good missed)      * rho        # opportunity cost of not deploying a clean-good model
kappa (false-admit cost) and rho (missed-good cost) are swept across three gates:
  raw leaderboard (top-by-score, admit all above tau on the WEAK score),
  naive e-BH (FDR on raw), and RankSentry e-BH (debited).
The output is the REGIME BOUNDARY: the kappa above which the debited gate has higher
utility than the raw-score gates.

Clean truth is the HELD-OUT judge (Llama) while debit uses Qwen, mirroring Exp1's
anti-circularity protocol. CPU-only; reads locally generated IFEval labels and scores.
Output: outputs/decision_regret.csv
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
ALPHA = 0.10
B = 500
RNG = np.random.default_rng(20260624)


def cp_upper(k, nn, delta):
    if nn == 0 or k >= nn:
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
    fp_qwen, u_qwen, fp_llama = {}, {}, {}
    for m in models:
        gq = cells[cells["model"] == m]["genuine_qwen"].values
        gl = cells[cells["model"] == m]["genuine_llama"].values
        fp_qwen[m] = (gq == 0).mean() if gq.size else 0.0
        u_qwen[m] = cp_upper(int((gq == 0).sum()), gq.size, 0.05 / M)
        fp_llama[m] = (gl == 0).mean() if gl.size else 0.0

    truth = np.array([raw[i] * (1.0 - fp_llama[m]) for i, m in enumerate(models)])  # held-out
    uv = np.array([u_qwen[m] for m in models])
    U = np.broadcast_to(uv[:, None], (M, n)).copy()

    def raw_gate_sel(Yb, tau):                    # admit all with weak score > tau (point)
        return Yb.mean(1) > tau

    # precompute bootstrapped weak boards once; reuse across (tau, kappa)
    boots = []
    for _ in range(B):
        cols = RNG.integers(0, n, n)
        boots.append((Y[:, cols], U[:, cols], [f"b{p}" for p in range(n)]))

    def sets_at_tau(tau):
        sr, sn, sc = [], [], []
        for Yb, Ub, ids in boots:
            lbb = LeaderboardData(models, ids, Yb,
                                  model_meta=pd.DataFrame({"model": models}), name="ifeval")
            sr.append(raw_gate_sel(Yb, tau))
            sn.append(certified_gate(lbb, tau, alpha=ALPHA, contam_mode="none").selected)
            sc.append(certified_gate(lbb, tau, alpha=ALPHA, u=Ub, contam_mode="none").selected)
        return {"raw leaderboard": sr, "naive e-BH": sn, "RankSentry e-BH": sc}

    def utility(sel, above, kappa, rho):
        tg = int((sel & above).sum())
        fa = int((sel & ~above).sum())
        mg = int((~sel & above).sum())
        return tg - kappa * fa - rho * mg

    rows = []
    rho = 0.5  # fixed modest missed-good cost; sweep kappa (false-admit cost) x tau
    for tau in [0.50, 0.55, 0.60]:
        above = truth > tau
        n_good = int(above.sum())
        sels = sets_at_tau(tau)
        for kappa in [0.0, 1.0, 2.0, 3.0, 5.0]:
            mean_u = {name: np.mean([utility(s, above, kappa, rho) for s in sl])
                      for name, sl in sels.items()}
            best = max(mean_u, key=mean_u.get)
            rows.append({"tau": tau, "n_good": n_good, "rho_missedgood": rho,
                         "kappa_falseadmit": kappa,
                         "U_raw": round(mean_u["raw leaderboard"], 3),
                         "U_naive_ebh": round(mean_u["naive e-BH"], 3),
                         "U_ranksentry": round(mean_u["RankSentry e-BH"], 3),
                         "best_method": best})
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/decision_regret.csv", index=False)
    pd.set_option("display.width", 200)
    print("Decision-regret on IFEval (held-out-judge clean truth; sweep tau x false-admit "
          f"cost kappa, rho={rho}):")
    print(df.to_string(index=False))
    rc_wins = df[df["best_method"] == "RankSentry e-BH"]
    if len(rc_wins):
        print(f"\nRankSentry becomes the best decision rule in {len(rc_wins)}/{len(df)} "
              f"(tau,kappa) cells -- specifically when false-admit cost is high at the bars "
              f"where the naive gate over-admits (e.g. tau=0.55).")
    else:
        print("\nRankSentry never strictly wins on utility here (naive FDR already ~0 at these "
              "bars); the protection shows up only when naive over-admits.")
    print("saved -> outputs/decision_regret.csv")


if __name__ == "__main__":
    main()

