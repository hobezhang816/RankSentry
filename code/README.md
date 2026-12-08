# RankSentry implementation and reproduction

See the [repository README](../README.md) for the paper and a synthetic example
using the public Python API.

## Install

From the repository root, with Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e "code[dev]"
cd code
OMP_NUM_THREADS=1 python -m pytest
```

Run the commands below from `code/`. Scripts write tables and logs to
`outputs/`. The default download and generation cache is `ranksentry/data_store/`.
Set `RANKSENTRY_DATA` to use a different cache. Both directories are ignored by Git.
The two SWE-bench integration tests run after the outcomes are downloaded.
Experimental datasets, CSV result tables, human audit labels and paper plotting
tools are not included in this repository. The core tests and synthetic examples
run without them. Data-dependent drivers need public downloads or inputs supplied
by the person running them, as described below.

## CPU experiments

### Synthetic simulations

```bash
RC_TRIALS=5 RC_JOBS=1 python scripts/simulations/run_validity_sweep.py
python scripts/simulations/run_bakeoff.py
python scripts/simulations/run_bakeoff_misspec.py
python scripts/simulations/run_ceiling_ablation.py
```

The first command is a smoke run. Omit its overrides for the full validity sweep.
The ceiling ablation also adds an IFEval panel when scores and the primary audit
are available.

### SWE-bench ranks, gates and semi-simulations

```bash
python scripts/fetch_data.py
python scripts/swe_bench_ranks/run_swe_bench_rank_comparison.py
python scripts/swe_bench_ranks/run_rank_interval_methods.py
python scripts/swe_bench_ranks/run_swe_abs_rank_audit.py
python scripts/deployment_gates/run_swe_bench_no_go.py
python scripts/deployment_gates/run_gate_sweep.py
python scripts/simulations/run_real_structured_semisim.py
```

The fetcher pins [swe-bench/experiments](https://github.com/swe-bench/experiments/tree/7b0ed87e23b20f4250b17d4f69ef7fa008f1cca0)
and [SWE-ABS](https://github.com/OpenAgentEval/SWE-ABS/blob/d5336305efce0064854311cce86f71a46a1fc12b/docs/swe_abs_data.json).
The reconstructed Verified board matches the 172 published model IDs and raw
scores. The Lite board has 81 agents and 300 tasks. A different outcome revision
can be downloaded with `RANKSENTRY_EXP_REV=<commit>` and a separate
`RANKSENTRY_DATA` directory. The no-go driver also downloads Verified metadata
from [Hugging Face](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified)
for its repository, module and file sensitivity analysis.

| Paper analysis | Drivers |
| --- | --- |
| SWE-bench rank decomposition, paired contrasts and power | `scripts/swe_bench_ranks/` includes `run_decomposition.py`, `run_paired_contrast.py`, `run_repo_cluster.py`, `run_power_planning.py` and `run_power_surface.py`. |
| Deployment gates | `scripts/deployment_gates/` includes `run_fdr_gate.py`, `run_gate_stability.py` and `run_gate_detail.py`. The fine bar sweep uses the human audit bounds when `run_random_audit_uplus.py` has produced them. |
| Bias and gate ablations | After the SWE-bench fetch, run `scripts/simulations/run_component_ablation.py` and `run_gate_ablation.py` in the same directory as the other simulation drivers. |
| Human consensus checks | `scripts/deployment_gates/run_human_anchor.py --audit-dir PATH` computes label agreement and false-positive summaries from externally supplied inputs. Its IFEval admission comparison also uses regenerated scores and audit bounds. |

### Externally supplied human audit labels

Human audit CSVs are not distributed with this code. To run these analyses,
provide your own audit inputs or separately obtained inputs in the following
formats. A `human_label` of `1` means genuine and `0` means a semantic false
positive.

| Input filename | Required columns |
| --- | --- |
| `ifeval_consensus_labels.csv` | `model`, `key`, `human_label`, `judge_qwen_genuine`, `judge_llama_genuine` |
| `swe_consensus_labels.csv` | `model`, `instance_id`, `human_label`, `swe_abs_fp_count`, `swe_abs_n_resolved` |
| `swe_random_sample_labels.csv` | `model`, `instance_id`, `human_label`; optional `reviewer_a_label` and `reviewer_b_label` for reviewer agreement |

Keep unlabelled random-sample rows with a blank `human_label` when counting agents
without reviewed patches. Set an external directory for both drivers:

```bash
export RANKSENTRY_AUDIT_DIR=/absolute/path/to/audit_inputs
python scripts/deployment_gates/run_human_anchor.py
python scripts/deployment_gates/run_random_audit_uplus.py
```

Alternatively, pass `--audit-dir PATH` to `run_human_anchor.py` or `--labels FILE`
to `run_random_audit_uplus.py`. The random-sample driver also needs the SWE-bench
outcomes and SWE-ABS data from `scripts/fetch_data.py`. Without external labels,
the drivers stop with an input error; the published human-audit results cannot
be reproduced from this public repository alone.

### SWE-rebench and SWE-bench judge audits

```bash
python -m pip install -e ".[data]"
python scripts/contamination/run_swe_rebench_recency.py
python scripts/contamination/run_swe_rebench_controls.py
```

The recency driver fetches [SWE-rebench tasks](https://huggingface.co/datasets/nebius/SWE-rebench)
and aggregates [OpenHands trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories).
The controls reuse the downloaded data. The SWE-bench patch judge drivers in
`scripts/judge_audit/` additionally need the pinned SWE-bench outcomes, Verified
metadata, publicly available model patches and the Linux/CUDA `gpu` extra.
Run `run_judge_swe_abs.py` with `RC_JUDGE_MODEL` set to the judge weights before
running `run_judge_calibration.py`.

## Cross-benchmark workflows

Install data and verifier dependencies with
`python -m pip install -e ".[data,ifeval]"`. Install `.[gpu]` on a Linux/CUDA
host for generation and judging. For IFEval, AIME, GPQA and LiveCodeBench,
place a `model_roster.json` in the cache directory shown below. Give each
model entry a unique `name` and Hugging Face model ID `repo`. Optional `tp`
sets tensor parallelism and `local` points to local model weights. For AIME
and LiveCodeBench, include the model's documented training `cutoff` as
`YYYY-MM-DD` or `YYYY-MM`. Generate responses once per roster entry. The
original generation files, weight revisions and complete roster configurations
are unavailable, so these workflows support fresh runs with a supplied roster.
The given datasets are usable inputs for those runs.

| Benchmark | Cache directory | Commands in execution order |
| --- | --- | --- |
| IFEval | `ifeval/` | `prepare_prompt_datasets.py ifeval` → `run_ifeval_generate.py MODEL` → `run_ifeval_score.py` → `run_ifeval_audit.py` → `run_ifeval_certify.py`. Run `run_ifeval_second_judge.py` after the primary audit for judge agreement. |
| AIME | `reasoning/` | `prepare_prompt_datasets.py aime` → `run_reasoning_generate.py aime MODEL` → `run_aime_audit.py` → `run_aime_contamination.py`. |
| GPQA Diamond | `reasoning/` | `prepare_prompt_datasets.py gpqa` → `run_reasoning_generate.py gpqa MODEL` → repeat generation with `RC_SHUFFLE_SEED=1` → `run_gpqa_certify.py`. |
| LiveCodeBench | `lcb/` | `prepare_livecodebench.py` → `run_lcb_generate.py MODEL` → `run_lcb_eval.py` → `run_lcb_contamination.py` → `run_lcb_bridge.py`. |
| Arena-Hard | `arena/` | `run_arenahard.py` → `run_arenahard_audit.py` → `run_arenahard_certify.py`. The first driver fetches the public judgment board and needs no GPU. |

Invoke each entry with `python scripts/crossbench/` followed by its filename
and arguments. `prepare_prompt_datasets.py` fetches [IFEval](https://huggingface.co/datasets/google/IFEval),
[AIME 1983–2024](https://huggingface.co/datasets/di-zhang-fdu/AIME_1983_2024)
and [GPQA Diamond](https://huggingface.co/datasets/Idavidrein/gpqa) at fixed
revisions. GPQA requires Hugging Face dataset access. The IFEval scorer uses
[Google's verifier](https://github.com/google-research/google-research/tree/master/instruction_following_eval).
Place the `instruction_following_eval` package at
`code/ranksentry/ifeval_lib/instruction_following_eval/` in the repository.

For Arena-Hard judge agreement, run `run_arenahard_audit.py` a second time
with `RC_JUDGE` pointing to the Llama judge weights and
`RC_AUDIT_OUT=outputs/arena_audit_llama.csv`. Use the same `RC_AUDIT_POS` and
`RC_AUDIT_NEG` settings in both runs, then run `run_arena_agreement.py`.
For IFEval judge paths use `RC_JUDGE_MODEL` and `RC_JUDGE2_MODEL`.

The decision-regret and gate-FDR validation drivers reuse the new IFEval
scores and second-judge labels. The procurement example uses IFEval scores
and primary audit bounds. The audit-budget sweep reuses IFEval and AIME
scores and primary audit cells.

Run LiveCodeBench preparation and execution in an isolated container or VM
without credentials or network access when processing cached data. Preparation
decodes serialized test data, and evaluation executes model-generated Python.

## Library layout

- `src/ranksentry/audit/` estimates weak-oracle error bounds.
- `src/ranksentry/contamination/` assigns exposure strata and bounds contamination.
- `src/ranksentry/certify/` builds simultaneous intervals, partial orders and gates.
- `src/ranksentry/sim/` and `src/ranksentry/baselines.py` implement validation and comparators.
- `src/ranksentry/pipeline.py` exposes `run_ranksentry`.

The [MIT License](LICENSE) covers the implementation. Benchmark data obtained
from external providers is subject to their terms.
