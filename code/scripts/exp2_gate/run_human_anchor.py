"""Cross-check the certified IFEval / SWE-bench audit bounds against a labelled sample.

Reads human_audit/human_audit_final.csv (labels), human_audit/{ifeval,swe}_audit_sheet.csv
(row -> cell mapping), and the committed outputs/ifeval_audit_cells.csv + outputs/ifeval_audit.csv.

Computes, on the labelled cells only:
  * IFEval: agreement and Cohen's kappa between each judge column
    (72B primary, Qwen2.5-72B, Llama-3.3-70B) and the label, plus each side's
    detected substance-FP rate                       -> outputs/human_anchor.csv
  * SWE-bench: labelled FP rate with a CP upper bound vs the SWE-ABS
    detected-FP rate on the same models              -> outputs/human_anchor.csv
  * IFEval gate at tau in {0.30, 0.40, 0.50, 0.60}: admitted counts under the
    naive gate, the ifeval_audit.csv u^+, and a per-model CP u^+ re-derived from
    the labels (13 cells/model, so wider), with the two nesting flags
                                                     -> outputs/human_anchor_gate.csv

CPU-only. No GPU, no network. The gate section is skipped when the IFEval scored
parquets are absent.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from rankcert.certify.selection import certified_gate
from rankcert.data.schema import LeaderboardData

ROOT = Path(__file__).resolve().parents[2]
HA = ROOT / "human_audit"
OUTDIR = ROOT / "outputs"
DS = ROOT / "rankcert/data_store/ifeval"
os.makedirs(OUTDIR, exist_ok=True)
ALPHA = 0.05            # CP upper-bound level for the FP bound
GATE_ALPHA = 0.10       # matches run_ifeval_certify.py
GATE_TAUS = (0.30, 0.40, 0.50, 0.60)


def cp_upper(k: int, n: int, alpha: float = ALPHA) -> float:
    """One-sided Clopper-Pearson upper bound on a binomial rate (k of n)."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(1.0 - alpha, k + 1, n - k))


def cohen_kappa(a, b) -> float:
    a = np.asarray(a, int)
    b = np.asarray(b, int)
    po = float((a == b).mean())
    pe = sum(float((a == v).mean()) * float((b == v).mean()) for v in (0, 1))
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0


def _load_consensus():
    con = pd.read_csv(HA / "human_audit_final.csv")
    ife_sheet = pd.read_csv(HA / "ifeval_audit_sheet.csv").reset_index(drop=True)
    swe_sheet = pd.read_csv(HA / "swe_audit_sheet.csv").reset_index(drop=True)

    ci = con[con.source == "ifeval_audit_sheet.html"].copy()
    ci = ci.assign(
        model=ci.row.map(lambda r: ife_sheet.loc[r - 1, "model"]),
        key=ci.row.map(lambda r: str(ife_sheet.loc[r - 1, "key"])),
        jq=ci.row.map(lambda r: int(ife_sheet.loc[r - 1, "judge_qwen_genuine"])),
        jl=ci.row.map(lambda r: int(ife_sheet.loc[r - 1, "judge_llama_genuine"])),
    )
    cells = pd.read_csv(OUTDIR / "ifeval_audit_cells.csv").assign(key=lambda d: d.key.astype(str))
    ci = ci.merge(cells[["model", "key", "genuine"]].rename(columns={"genuine": "j72"}),
                  on=["model", "key"], how="left")
    assert ci.j72.notna().all() and (ci.id.astype(str) == ci.key).all(), "IFEval join mismatch"

    cs = con[con.source == "swe_audit_sheet.html"].copy()
    cs = cs.assign(
        model=cs.row.map(lambda r: swe_sheet.loc[r - 1, "model"]),
        swe_abs_fp=cs.row.map(lambda r: float(swe_sheet.loc[r - 1, "swe_abs_fp_count"])),
        swe_abs_n=cs.row.map(lambda r: float(swe_sheet.loc[r - 1, "swe_abs_n_resolved"])),
    )
    assert (cs.id.astype(str) == cs.row.map(lambda r: str(swe_sheet.loc[r - 1, "instance_id"]))).all()
    return ci, cs


def part_a_ifeval_validation(ci) -> pd.DataFrame:
    """label==0 is the substance-FP event."""
    h = ci.human_label.values.astype(int)
    n = len(h)
    k_h = int((h == 0).sum())
    rows = []
    for label, col, role in [
        ("72B judge (primary audit)", "j72", "primary"),
        ("Qwen2.5-72B (held-out)", "jq", "held-out"),
        ("Llama-3.3-70B (held-out)", "jl", "held-out"),
    ]:
        j = ci[col].values.astype(int)
        rows.append({
            "board": "IFEval", "comparator": label, "comparator_role": role,
            "n_cells": n, "agreement": round(float((j == h).mean()), 3),
            "cohen_kappa": round(cohen_kappa(h, j), 3),
            "human_fp_rate": round(k_h / n, 3),
            "human_fp_cp_upper": round(cp_upper(k_h, n), 3),
            "comparator_fp_rate": round(float((j == 0).mean()), 3),
        })
    return pd.DataFrame(rows)


def part_c_swe_a1_direction(cs) -> pd.DataFrame:
    h = cs.human_label.values.astype(int)
    n = len(h)
    k_h = int((h == 0).sum())
    abs_rate = (cs.swe_abs_fp / cs.swe_abs_n)
    return pd.DataFrame([{
        "board": "SWE-bench Verified", "comparator": "SWE-ABS expert audit",
        "comparator_role": "primary", "n_cells": n,
        "agreement": np.nan, "cohen_kappa": np.nan,
        "human_fp_rate": round(k_h / n, 3),
        "human_fp_cp_upper": round(cp_upper(k_h, n), 3),
        "comparator_fp_rate": round(float(abs_rate.mean()), 3),
    }])


def part_b_gate_robustness(ci) -> pd.DataFrame:
    """Re-run the IFEval certified gate with a per-model u^+ re-derived from the labels."""
    scored = DS / "scored"
    models = sorted(p.stem for p in scored.glob("*.parquet"))
    if not models:
        print("[human_anchor] no IFEval scored parquets; skipping gate robustness")
        return pd.DataFrame()
    base = {m: pd.read_parquet(scored / f"{m}.parquet").set_index("key")["follow"] for m in models}
    keys = sorted(base[models[0]].index)
    Y = np.array([[int(base[m].get(k, 0)) for k in keys] for m in models])
    M, n = Y.shape
    lb = LeaderboardData(models, [str(k) for k in keys], Y,
                         model_meta=pd.DataFrame({"model": models}), name="ifeval")

    # the committed per-model u^+ from outputs/ifeval_audit.csv
    au = pd.read_csv(OUTDIR / "ifeval_audit.csv").set_index("model")
    u_llm = np.array([float(au["u_plus_cp"].get(m, 0.0)) for m in models])

    # per-model CP upper on the 13-cell labelled sample
    g = ci.assign(fp=(ci.human_label == 0).astype(int)).groupby("model")["fp"].agg(["sum", "size"])
    u_hum = np.array([cp_upper(int(g["sum"].get(m, 0)), int(g["size"].get(m, 0))) if m in g.index
                      else float(u_llm[i]) for i, m in enumerate(models)])

    U_llm = np.broadcast_to(u_llm[:, None], (M, n)).copy()
    U_hum = np.broadcast_to(u_hum[:, None], (M, n)).copy()

    rows = []
    for tau in GATE_TAUS:
        gn = certified_gate(lb, tau, alpha=GATE_ALPHA, contam_mode="none")
        gl = certified_gate(lb, tau, alpha=GATE_ALPHA, u=U_llm, contam_mode="none")
        gh = certified_gate(lb, tau, alpha=GATE_ALPHA, u=U_hum, contam_mode="none")
        # monotone-safety: a wider (more conservative) u^+ can only SHRINK the admitted
        # set, never create a new admission -- so the two flags below check nesting,
        # gh.selected subset-of gl.selected subset-of gn.selected.
        human_subset_llm = bool((gh.selected <= gl.selected).all())
        llm_subset_naive = bool((gl.selected <= gn.selected).all())
        rows.append({"tau": tau,
                     "naive_admitted": int(gn.selected.sum()),
                     "llm_u_admitted": int(gl.selected.sum()),
                     "human_u_admitted": int(gh.selected.sum()),
                     "human_subset_llm": human_subset_llm,
                     "llm_subset_naive": llm_subset_naive})
    print(f"[human_anchor] IFEval u^+ : committed median={np.median(u_llm):.3f}  "
          f"label-derived median={np.median(u_hum):.3f} (wider: 13 cells/model)")
    return pd.DataFrame(rows)


def main():
    ci, cs = _load_consensus()
    val = pd.concat([part_a_ifeval_validation(ci), part_c_swe_a1_direction(cs)],
                    ignore_index=True)
    val.to_csv(OUTDIR / "human_anchor.csv", index=False)
    print("\n=== human-anchor validation (human_label==0 = substance false positive) ===")
    print(val.to_string(index=False))

    gate = part_b_gate_robustness(ci)
    if not gate.empty:
        gate.to_csv(OUTDIR / "human_anchor_gate.csv", index=False)
        print("\n=== IFEval gate: LLM-anchored vs human-anchored u^+ (alpha=0.10) ===")
        print(gate.to_string(index=False))
    print(f"\nsaved -> {OUTDIR}/human_anchor.csv, {OUTDIR}/human_anchor_gate.csv")


if __name__ == "__main__":
    main()
