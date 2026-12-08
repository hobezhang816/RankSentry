"""Does the real SWE-rebench recency gap survive confounder controls?

run_swe_rebench_recency.py reports a raw older-vs-recent resolve gap (pooled +0.079;
+0.064 within patch-length tertiles) for a SINGLE agent (OpenHands+Qwen3-Coder-480B).
That is suggestive of contamination but confounded: older issues may simply be easier,
from different repos, with different problem/patch sizes or hint availability.

Here per-issue resolve rate is regressed on a recency indicator while adjusting for the
confounders the metadata exposes -- repository (fixed effects), patch length, problem
statement length, hint availability, and test-suite size (FAIL_TO_PASS count) -- with
WLS weighted by trajectory count n and repo-clustered standard errors (the SWE-rebench
issues span ~1.6k GitHub repositories). This is an ADJUSTED ASSOCIATION on one agent,
not a causal multi-agent contamination certificate. The adjusted recency coefficient is
reported as computed, including attenuation.

Writes outputs/contamination_controls.csv.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

DS = Path(os.environ.get("RANKSENTRY_DATA", str(Path.cwd() / "ranksentry" / "data_store"))) / "rebench"
OUT = "outputs/contamination_controls.csv"


def _f2p_count(v):
    if isinstance(v, (list, np.ndarray)):
        return len(v)
    if isinstance(v, str):
        try:
            return len(json.loads(v))
        except Exception:
            return v.count(",") + 1 if v.strip() else 0
    return 0


def main():
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    res = pd.read_parquet(DS / "qwen3coder_resolved.parquet").set_index("instance_id")[["n", "resolve_rate"]]
    tk = pd.read_parquet(DS / "filtered.parquet").set_index("instance_id")
    j = res.join(tk, how="inner").copy()
    ts = pd.to_datetime(j["created_at"], errors="coerce", utc=True)
    j["year"] = ts.dt.year
    j = j[(j["year"] >= 2017) & (j["year"] <= 2024)].copy()
    j["recent"] = (j["year"] >= 2023).astype(float)
    j["logplen"] = np.log1p(j["patch"].fillna("").map(len))
    j["logproblen"] = np.log1p(j["problem_statement"].fillna("").map(len))
    j["has_hints"] = (j["hints_text"].fillna("").str.len() > 0).astype(float)
    j["lognf2p"] = np.log1p(j["FAIL_TO_PASS"].map(_f2p_count))
    j["repo"] = j["repo"].astype("category")

    specs = [
        ("unadjusted", "resolve_rate ~ recent"),
        ("adjusted (repo FE + controls)",
         "resolve_rate ~ recent + logplen + logproblen + has_hints + lognf2p + C(repo)"),
    ]
    rows = []
    for name, formula in specs:
        m = smf.wls(formula, data=j, weights=j["n"]).fit(
            cov_type="cluster", cov_kwds={"groups": j["repo"]})
        coef = m.params["recent"]
        lo, hi = m.conf_int().loc["recent"]
        rows.append({"spec": name, "recency_coef": round(float(coef), 4),
                     "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
                     "cluster_se": round(float(m.bse["recent"]), 4),
                     "p_value": round(float(m.pvalues["recent"]), 4),
                     "n_obs": int(m.nobs), "n_clusters": int(j["repo"].nunique())})
        print(f"  {name:30s} recency coef={coef:+.4f}  95% CI [{lo:+.4f},{hi:+.4f}]  "
              f"clustered SE={m.bse['recent']:.4f}  p={m.pvalues['recent']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    adj = rows[1]
    direction = "negative (recent resolve lower => older inflated)" if adj["recency_coef"] < 0 else "positive"
    survives = adj["ci_hi"] < 0
    print(f"\nAdjusted recency association is {direction}; CI excludes 0: {survives}.")
    print(f"  {'Survives confounder adjustment' if survives else 'Attenuates under controls -- kept as suggestive only'}.")
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
