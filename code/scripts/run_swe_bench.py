"""Compute rank sets and deployment decisions from downloaded public SWE-bench data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ranksentry.audit.bounds import _fp_interval, weak_oracle_u_from_audit_counts
from ranksentry.certify.selection import certified_gate, certified_reject_gate
from ranksentry.data.loaders import DATA_STORE, load_swe_abs_audit
from ranksentry.data.offline import available_offline, build_leaderboard_offline
from ranksentry.pipeline import naive_bootstrap_rank_ci, run_ranksentry


def deployment_decisions(board, audit, tau):
    """Verified gates: A1-free no-go on the full board; A1-conditional admit on audited agents."""
    counts = {r.model: (int(r.fp_count), int(r.n_resolved)) for r in audit.itertuples()}
    lower = np.zeros(board.Y.shape)
    for i, model in enumerate(board.models):
        if model in counts:
            lower[i, :] = _fp_interval(*counts[model], 0.05, "clopper_pearson")[0]
    no_go = certified_reject_gate(board, tau, alpha=0.10, u_lower=lower)
    models = [m for m in board.models if m in counts]
    admitted = []
    naive = []
    if models:
        audited = board.subset_models(models)
        upper = weak_oracle_u_from_audit_counts(audited, audit, delta=0.05)
        admitted = certified_gate(audited, tau, alpha=0.10, u=upper,
                                  contam_mode="none").selected_models()
        naive = certified_gate(audited, tau, alpha=0.10,
                               contam_mode="none").selected_models()
    return {
        "tau": tau, "gate_alpha": 0.10, "audit_delta": 0.05,
        "full_board_size": board.M, "audited_board_size": len(models),
        "no_go_A1_free": no_go.selected_models(),
        "admit_A1_conditional": admitted, "admit_naive_raw": naive,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=["verified", "lite"], default="verified")
    parser.add_argument("--bootstrap", type=int, default=2000, help="Raw-rank bootstrap draws.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tau", type=float, default=0.60, help="Verified deployment threshold.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.bootstrap < 1 or args.seed < 0 or not 0 < args.tau < 1:
        parser.error("--bootstrap must be positive, --seed nonnegative, and 0 < --tau < 1")
    if not available_offline(args.benchmark):
        parser.error("No cached outcomes. Run python scripts/fetch_data.py first; use the same RANKSENTRY_DATA.")
    audit_path = DATA_STORE / "audit/swe_abs_data.json"
    if args.benchmark == "verified" and not audit_path.is_file():
        parser.error("Missing SWE-ABS audit. Run python scripts/fetch_data.py first.")

    board = build_leaderboard_offline(args.benchmark, min_resolved=5)
    result = run_ranksentry(board, alpha=0.05, concentration="eb",
                            simultaneity="bonferroni", contam_mode="none")
    bootstrap = naive_bootstrap_rank_ci(board, n_boot=args.bootstrap, seed=args.seed)
    summary = {**result.summary(), "n": board.n, "rank_alpha": 0.05,
               "bootstrap_draws": args.bootstrap, "seed": args.seed,
               "mean_bootstrap_rank_width": float(bootstrap.boot_rank_width.mean()),
               "rank_assumptions": "u=0 and c=0 baseline; no audit or contamination debits"}
    if args.benchmark == "verified":
        summary["gates"] = deployment_decisions(board, load_swe_abs_audit(audit_path), args.tau)
    destination = args.output_dir or Path("outputs") / args.benchmark
    destination.mkdir(parents=True, exist_ok=True)
    result.cert.table.sort_values("point_rank").to_csv(destination / "ranks.csv")
    bootstrap.to_csv(destination / "bootstrap_ranks.csv")
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved results to {destination}")


if __name__ == "__main__":
    main()
