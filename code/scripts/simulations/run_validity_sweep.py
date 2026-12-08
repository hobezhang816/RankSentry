"""Statistical-validity + ablation sweep (semi-simulation).

Generative model injects known theta^clean, contamination inflation, and a
weak-oracle FP rate; audited labels reveal Z. Each configuration is run for
``n_trials`` trials, reporting simultaneous coverage of theta^clean, family-wise
false-dominance, interval width, and power.

Two ablation axes:
  (i)  AUDIT ablation -- per-model stratum audit (RankSentry) vs pooled vs none vs
       raw pass/fail; the latter two are the invalid shortcuts whose coverage
       collapses.
  (ii) CONCENTRATION ablation -- empirical-Bernstein / Hoeffding / betting / maxT,
       all valid, trading width for simultaneity tightness.

Writes outputs/validity_sweep.csv and outputs/validity_sweep_summary.txt.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ranksentry.sim.semisim import SemiSimConfig, run_semisim, summarize

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)
N_TRIALS = int(os.environ.get("RC_TRIALS", "300"))
N_JOBS = int(os.environ.get("RC_JOBS", "16"))

# Common biased generative regime used for the validity/ablation rows.
BASE = dict(M=12, theta_lo=0.15, theta_hi=0.85, c_true=0.10, c_hetero=True,
            fp_true=0.20, fp_hetero=True, fp_slope=0.6, leak_frac=0.5, alpha=0.05)

configs: list[tuple[str, dict]] = []

# (i) AUDIT ablation (fixed n=500, b=150, eb/bonferroni)
configs += [
    ("audit:stratum (RankSentry)", dict(n=500, audit_budget=150, audit_method="stratum",
                                      audit_by=("model", "benchmark"), contam_method="fresh_only")),
    ("audit:pooled (global)",    dict(n=500, audit_budget=150, audit_method="global",
                                      contam_method="fresh_only")),
    ("audit:pooled (mild hetero)", dict(n=500, audit_budget=150, audit_method="global",
                                        contam_method="fresh_only", fp_slope=0.25)),
    ("audit:none (no weak-oracle)", dict(n=500, audit_budget=150, audit_method="none",
                                         contam_method="fresh_only")),
    ("raw pass/fail (no correction)", dict(n=500, audit_budget=150, audit_method="none",
                                           contam_method="none", concentration="clopper_pearson")),
]

# (ii) CONCENTRATION ablation (RankSentry stratum audit, larger budget for power)
for conc in ("eb", "hoeffding", "betting"):
    configs.append((f"conc:{conc}", dict(n=2000, audit_budget=500, audit_method="stratum",
                                          audit_by=("model", "benchmark"),
                                          contam_method="fresh_only", concentration=conc)))
configs.append(("conc:maxT", dict(n=2000, audit_budget=500, audit_method="stratum",
                                  audit_by=("model", "benchmark"), contam_method="fresh_only",
                                  concentration="eb", simultaneity="maxt")))
configs.append(("simul:sidak", dict(n=2000, audit_budget=500, audit_method="stratum",
                                    audit_by=("model", "benchmark"), contam_method="fresh_only",
                                    concentration="eb", simultaneity="sidak")))

# (iii) SCALE grid (n x audit budget) -- power recovery
for n, b in [(500, 50), (500, 500), (2000, 50), (2000, 500)]:
    configs.append((f"grid:n{n}_b{b}", dict(n=n, audit_budget=b, audit_method="stratum",
                                            audit_by=("model", "benchmark"),
                                            contam_method="fresh_only")))

# (iv) FP-strength sweep
for fp in (0.05, 0.15, 0.30):
    configs.append((f"fp:{fp}", dict(n=1000, audit_budget=300, audit_method="stratum",
                                     audit_by=("model", "benchmark"), contam_method="fresh_only",
                                     fp_true=fp)))

# (v) false-negative correction validity (v=0 vs v>0)
for v in (0.0, 0.05):
    configs.append((f"v:{v}", dict(n=1000, audit_budget=300, audit_method="stratum",
                                   audit_by=("model", "benchmark"), contam_method="fresh_only",
                                   v_true=v)))

rows = []
for name, over in configs:
    params = {**BASE, **over}
    cfg = SemiSimConfig(**params)
    df = run_semisim(cfg, n_trials=N_TRIALS, n_jobs=N_JOBS, base_seed=1000)
    s = summarize(df)
    rows.append({
        "config": name,
        "audit_method": params.get("audit_method"),
        "contam_method": params.get("contam_method"),
        "concentration": params.get("concentration", "eb"),
        "simultaneity": params.get("simultaneity", "bonferroni"),
        "n": params["n"], "audit_budget": params["audit_budget"],
        "fp_true": params.get("fp_true", BASE["fp_true"]), "v_true": params.get("v_true", 0.0),
        "sim_coverage": round(float(s["simultaneous_coverage"]), 3),
        "false_dominance": round(float(s["false_dominance"]), 4),
        "mean_width": round(float(s["mean_width"]), 3),
        "power": round(float(s["power"]), 3),
        "edge_density": round(float(s["edge_density"]), 3),
        "n_trials": int(s["n_trials"]),
    })
    print(f"  {name:32s} cov={rows[-1]['sim_coverage']:.3f}  "
          f"false_dom={rows[-1]['false_dominance']:.4f}  width={rows[-1]['mean_width']:.3f}  "
          f"power={rows[-1]['power']:.3f}")

out = pd.DataFrame(rows)
out.to_csv(f"{OUTDIR}/validity_sweep.csv", index=False)

# human-readable summary
def get(name):
    r = out[out["config"] == name]
    return r.iloc[0] if len(r) else None

lines = [f"RankSentry -- validity / ablation sweep ({len(configs)} configs x {N_TRIALS} trials, alpha=0.05)",
         "Generative model: theta_clean in [0.15,0.85]; per-agent contamination + weak-oracle FP; "
         "audited labels = ground truth. Estimand = theta_clean. Full CSV: outputs/validity_sweep.csv\n",
         "=== KEY VALIDITY RESULT (main theorem, empirical) ==="]
for nm in ["audit:stratum (RankSentry)", "audit:pooled (global)", "audit:none (no weak-oracle)",
           "raw pass/fail (no correction)"]:
    r = get(nm)
    if r is not None:
        lines.append(f"  {nm:32s} simultaneous coverage = {r['sim_coverage']:.3f}  "
                     f"false-dominance = {r['false_dominance']:.4f}")
lines.append("=> the weak-oracle correction + per-model stratification are necessary for valid "
             "coverage of the clean estimand; the naive shortcuts collapse.\n")
lines.append("=== CONCENTRATION / SIMULTANEITY (all valid; width trade-off) ===")
for nm in ["conc:eb", "conc:hoeffding", "conc:betting", "conc:maxT", "simul:sidak"]:
    r = get(nm)
    if r is not None:
        lines.append(f"  {nm:14s} width={r['mean_width']:.3f}  power={r['power']:.3f}  cov={r['sim_coverage']:.3f}")
lines.append("\n=== POWER vs SCALE (n x audit budget) ===")
for nm in ["grid:n500_b50", "grid:n500_b500", "grid:n2000_b50", "grid:n2000_b500"]:
    r = get(nm)
    if r is not None:
        lines.append(f"  {nm:18s} width={r['mean_width']:.3f}  power={r['power']:.3f}")
open(f"{OUTDIR}/validity_sweep_summary.txt", "w").write("\n".join(lines) + "\n")
print(f"\nsaved -> {OUTDIR}/validity_sweep.csv, validity_sweep_summary.txt")
