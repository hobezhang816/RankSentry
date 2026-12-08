"""FDR-controlled certified deployment-gate experiment.

(A) Semi-sim: does the selection control the CLEAN-score FDR under bias? Naive
    e-BH on raw scores over-selects (it admits contaminated / FP-gaming agents
    whose PUBLIC score clears tau but whose CLEAN score does not); RankSentry e-BH on
    debiased contributions controls FDR.  -> outputs/fdr_gate_sim.csv

(B) Real, reproducible no-go gate on SWE-bench Verified: the weak-oracle bound u
    comes from the published SWE-ABS expert audit (per-model false-positive counts,
    no GPU/API), so the gate is fully reproducible. Naive e-BH on raw scores admits
    several agents as clearing a tau bar; once the audited FPs are debited, RankSentry
    e-BH certifies far fewer (or none).  -> outputs/fdr_gate_real.csv

If a real LLM-judge audit CSV (outputs/judge_audit_verified_relaxed.csv) is present
it is additionally reported, but it is NOT required (that path needs a GPU).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.audit.bounds import (compute_weak_oracle_bounds,
                                    weak_oracle_u_from_audit_counts)
from ranksentry.certify.selection import certified_gate
from ranksentry.contamination.strata_assign import assign_contamination_strata
from ranksentry.data import loaders
from ranksentry.data.strata import assign_strata
from ranksentry.sim.semisim import SemiSimConfig, _audit, _generate

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
OUT = f"{OUTDIR}/fdr_gate.txt"
N_TRIALS = int(os.environ.get("RC_TRIALS", "300"))
N_JOBS = int(os.environ.get("RC_JOBS", "16"))
lines: list[str] = []
def log(s: str = "") -> None:
    print(s); lines.append(str(s))


def gate_trial(cfg, tau, seed):
    rng = np.random.default_rng(seed)
    data, theta, Z = _generate(cfg, rng)
    above = theta > tau
    res = {}
    audit_df, ast = _audit(data, Z, cfg.audit_budget, cfg.audit_by, rng)
    wb = compute_weak_oracle_bounds(data, audit_df, ast, method="stratum",
                                    bound="clopper_pearson", delta=cfg.alpha / 2,
                                    min_audit=cfg.min_audit)
    cst = assign_contamination_strata(data)
    gates = {
        "naive_raw": certified_gate(data, tau, alpha=cfg.alpha, contam_mode="none"),
        "ranksentry": certified_gate(data, tau, alpha=cfg.alpha, u=wb.u,
                                   fresh_mask=cst.fresh_mask, contam_mode="fresh_only"),
    }
    for name, g in gates.items():
        sel = g.selected
        ns = int(sel.sum())
        res[f"{name}_fdr"] = float((sel & ~above).sum() / ns) if ns else 0.0
        res[f"{name}_pow"] = float((sel & above).sum() / max(above.sum(), 1))
        res[f"{name}_nsel"] = ns
    return res


def run_sim(cfg, tau, n_trials, n_jobs, seed0=8000):
    from joblib import Parallel, delayed
    rows = Parallel(n_jobs=n_jobs)(delayed(gate_trial)(cfg, tau, seed0 + t) for t in range(n_trials))
    return pd.DataFrame(rows)


def main():
    common = dict(M=12, n=1200, theta_lo=0.15, theta_hi=0.85, audit_budget=500,
                  audit_by=("model",), leak_frac=0.4, min_audit=10, alpha=0.10)
    regimes = {
        "clean": SemiSimConfig(**common, c_true=0.0, fp_true=0.0),
        "hetero bias": SemiSimConfig(**common, c_true=0.10, c_hetero=True,
                                     fp_true=0.10, fp_hetero=True, fp_slope=0.6),
        "adversarial": SemiSimConfig(**common, c_true=0.20, c_hetero=True,
                                     fp_true=0.12, fp_hetero=True, fp_slope=0.9),
    }
    tau = 0.5
    log(f"=== (A) FDR-controlled gate, semi-sim (tau={tau}, alpha=0.10, target FDR<=0.10) ===")
    rows = []
    for name, cfg in regimes.items():
        df = run_sim(cfg, tau, N_TRIALS, N_JOBS)
        for m in ["naive_raw", "ranksentry"]:
            rows.append({"regime": name, "method": m,
                         "clean_FDR": round(df[f"{m}_fdr"].mean(), 3),
                         "power": round(df[f"{m}_pow"].mean(), 3),
                         "mean_selected": round(df[f"{m}_nsel"].mean(), 1)})
    sim = pd.DataFrame(rows)
    sim.to_csv(f"{OUTDIR}/fdr_gate_sim.csv", index=False)
    pd.set_option("display.width", 200)
    log(sim.to_string(index=False))

    # (A2) Theorem-2 stress: clean-FDR control across alpha levels AND under STRONG
    # shared-instance (cross-agent) dependence. e-BH controls FDR among valid e-values
    # under arbitrary dependence across agents; verified empirically here.
    log("\n=== (A2) FDR gate: alpha-sweep + strong shared-instance dependence (tau=0.5) ===")
    dep_regimes = {
        "clean": dict(c_true=0.0, fp_true=0.0),
        "adversarial": dict(c_true=0.20, c_hetero=True, fp_true=0.12,
                            fp_hetero=True, fp_slope=0.9),
        "adversarial + shared-dep": dict(c_true=0.20, c_hetero=True, fp_true=0.12,
                                         fp_hetero=True, fp_slope=0.9, agent_dependence=1.0),
    }
    drows = []
    for alpha in (0.05, 0.10, 0.20):
        for name, kw in dep_regimes.items():
            cfg = SemiSimConfig(**{**common, "alpha": alpha}, **kw)
            df = run_sim(cfg, 0.5, N_TRIALS, N_JOBS)
            for m in ["naive_raw", "ranksentry"]:
                drows.append({"regime": name, "alpha": alpha, "method": m,
                              "clean_FDR": round(df[f"{m}_fdr"].mean(), 3),
                              "power": round(df[f"{m}_pow"].mean(), 3),
                              "mean_selected": round(df[f"{m}_nsel"].mean(), 1)})
            log(f"  alpha={alpha} {name:26s} naive FDR={drows[-2]['clean_FDR']:.3f} "
                f"RankSentry FDR={drows[-1]['clean_FDR']:.3f} (target<= {alpha})")
    pd.DataFrame(drows).to_csv(f"{OUTDIR}/fdr_gate_depalpha.csv", index=False)
    log(f"saved -> {OUTDIR}/fdr_gate_depalpha.csv")

    # (B) REAL reproducible no-go gate on SWE-bench Verified via the SWE-ABS audit.
    log("\n=== (B) REAL reproducible deployment gate on SWE-bench Verified ===")
    log("    weak-oracle bound u from the published SWE-ABS expert audit (no GPU/API).")
    lb = loaders.build_leaderboard("verified", min_resolved=5)
    abs_df = loaders.load_swe_abs_audit()
    audited = [m for m in lb.models if m in set(abs_df["model"])]
    sub = lb.subset_models(audited, name="verified_sweabs")
    # per-model CP-upper FP bound on the SWE-ABS detected false positives
    u = weak_oracle_u_from_audit_counts(sub, abs_df, delta=0.05, bound="clopper_pearson")
    log(f"    {sub.M} top SWE-bench Verified agents, raw scores "
        f"{sub.raw_scores().min():.3f}..{sub.raw_scores().max():.3f}.")
    real_rows = []
    for tau in (0.5, 0.6, 0.7):
        gn = certified_gate(sub, tau, alpha=0.10, contam_mode="none")
        gr = certified_gate(sub, tau, alpha=0.10, u=u, contam_mode="none")
        nn, nr = int(gn.selected.sum()), int(gr.selected.sum())
        real_rows.append({"benchmark": "SWE-bench Verified", "tau": tau,
                          "naive_certified": nn, "ranksentry_certified": nr,
                          "false_admit_removed": nn - nr})
        log(f"  tau={tau}: naive e-BH selects {nn} agents; RankSentry e-BH (FP-debiased) "
            f"selects {nr} (removes {nn-nr} FP-inflated admissions)")
    pd.DataFrame(real_rows).to_csv(f"{OUTDIR}/fdr_gate_real.csv", index=False)

    # Optional: real LLM-judge gate, only if its (GPU-produced) CSV is present.
    jcsv = f"{OUTDIR}/judge_audit_verified_relaxed.csv"
    if os.path.exists(jcsv):
        log("\n  [optional] real local-LLM-judge audit found; reporting judge-based gate:")
        adf = pd.read_csv(jcsv)
        agents = [m for m in lb.models if m in set(adf["model"])]
        subj = lb.subset_models(agents)
        st = assign_strata(subj, by=["model"])
        wb = compute_weak_oracle_bounds(subj, adf[["model", "instance_id", "z"]], st,
                                        method="stratum", bound="clopper_pearson",
                                        delta=0.05, min_audit=5)
        for tau in (0.4, 0.5):
            gn = certified_gate(subj, tau, alpha=0.1, contam_mode="none")
            gr = certified_gate(subj, tau, alpha=0.1, u=wb.u, contam_mode="none")
            log(f"    tau={tau}: judge naive {int(gn.selected.sum())} -> RankSentry {int(gr.selected.sum())}")

    open(OUT, "w").write("\n".join(lines) + "\n")
    log(f"\nsaved -> {OUT}, fdr_gate_sim.csv, fdr_gate_real.csv")


if __name__ == "__main__":
    main()
