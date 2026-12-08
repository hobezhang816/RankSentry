"""Run a seeded RankSentry validity experiment without downloading data."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ranksentry.sim.semisim import SemiSimConfig, run_semisim, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/synthetic"))
    args = parser.parse_args()
    if args.trials < 1 or args.jobs == 0 or args.seed < 0:
        parser.error("--trials must be positive, --jobs nonzero, and --seed nonnegative")

    config = SemiSimConfig(
        M=12, n=500, theta_lo=0.15, theta_hi=0.85,
        c_true=0.10, c_hetero=True, fp_true=0.20, fp_hetero=True,
        fp_slope=0.6, leak_frac=0.5, alpha=0.05, audit_budget=150,
        audit_method="stratum", audit_by=("model", "benchmark"),
        contam_method="fresh_only",
    )
    trials = run_semisim(config, n_trials=args.trials, n_jobs=args.jobs, base_seed=args.seed)
    summary = summarize(trials).to_dict()
    summary["n_trials"] = args.trials
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trials.to_csv(args.output_dir / "trials.csv", index=False)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    parameters = {"config": asdict(config), "trials": args.trials,
                  "jobs": args.jobs, "seed": args.seed}
    (args.output_dir / "parameters.json").write_text(json.dumps(parameters, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
