# RankCert — Code and Results

Reference implementation of *RankCert: Certifying Close Comparisons in AI
Leaderboards with FDR-Controlled Deployment Decisions*. See the
[top-level README](../README.md) for an overview.

RankCert is a distribution-free framework that certifies the credibility of
leaderboard comparisons. It takes an observed leaderboard, a weak-oracle audit, and
a contamination budget, and propagates them into simultaneous **clean-performance
intervals**, a **certified partial order** with rank confidence sets, and
**FDR-controlled deployment gates**. Abstention is a valid output: when the data
cannot support a fine ordering, RankCert returns no certificate; when a system can
be certified *below* a deployment bar, it returns an assumption-light **no-go**.

---

## Method

![RankCert pipeline](figures/pipeline.png)

Four stages, implemented in `src/rankcert/`:

**(1) Audit** (`audit/`) — stratified-sample passing outputs; label semantic
correctness `Z` with a weak oracle (expert audit / open-weights LLM judge / program
checker / option shuffle); two-sided Clopper–Pearson false-positive bounds
`[u⁻, u⁺]` per (model, stratum).

**(2) Contamination** (`contamination/`) — split stale vs fresh cells (issue date vs
model cutoff; static vs live source); repo-matched inflation bound `c`, fresh-only
estimation, or a sensitivity sweep.

**(3) Intervals** (`certify/{concentration,multiple_testing,intervals}.py`) —

```
floor    f = Y(1 − u⁺) − c        L = lcb(f)      # upper FP bound deflates the floor
ceiling  g = Y(1 − u⁻) + v(1 − Y)  U = ucb(g)      # lower FP bound deflates the ceiling
```

Finite-sample radii: empirical Bernstein / Hoeffding / Clopper–Pearson / WSR
betting. Simultaneity: Bonferroni / Šidák / maxT bootstrap, so that
`P(∀m: θ_clean_m ∈ [L_m, U_m]) ≥ 1 − α`.

**(4) Certify** (`certify/{partial_order,selection}.py`) — dominance `m ≻ j ⇔ L_m > U_j`,
rank sets `[r_min, r_max]`, top-k membership (Theorem 1, FWER); betting e-values +
e-BH for deployment gates under arbitrary dependence (Theorem 2).

The ceiling deflation `U = ucb(Y(1−u⁻))` is the mechanism behind the framework's
primary deliverable, the **A1-free certified no-go**: it needs only the FP *lower*
bound that an adversarial detect-only audit supplies for free (true FP ≥ detected
FP), so it holds whether or not the audit-completeness assumption A1 does.

---

## Layout

```
src/rankcert/
  data/          schema.py (LeaderboardData), loaders.py, offline.py, strata.py
  audit/         bounds.py (u⁻, u⁺ + learned q_φ), llm_judge.py (vLLM judge)
  contamination/ strata_assign.py, bounds.py
  certify/       concentration.py, multiple_testing.py, intervals.py,
                 partial_order.py, selection.py (e-values, e-BH, admit/reject gates)
  sim/           semisim.py, metrics.py  (known-target validation engine)
  baselines.py   Mogstad, Rank-Intervals, PPI-Ranking comparators
  pipeline.py    run_rankcert(...)

scripts/
  exp1_ranks/    certified ranks on the SWE boards, reversal / paired contrast, power
  exp2_gate/     FDR deployment gates (A1-free no-go, bar sweep, u⁺ gate, stability)
  validity_sim/  known-target validation, baseline bake-off, ablations
  judge_audit/   open-weights LLM-judge patch audit (GPU) + expert validation
  contamination/ SWE-rebench recency + confounder controls
  crossbench/    Arena-Hard, IFEval, AIME/GPQA, LiveCodeBench (GPU gen + CPU certify)

tests/           pytest suite (concentration, audit, contamination, sim, selection)
outputs/         all result CSVs backing the paper's tables and figures
human_audit/     audit sheets and labels for the A1 analysis
figures/         PNG figures used in the READMEs
```

---

## Install and run

The statistical core is **CPU-only** and depends on
numpy / scipy / pandas / scikit-learn / statsmodels / networkx / joblib.

Python ≥ 3.10. Install from the repository root; every other command in this file is
run from inside `code/`.

```bash
pip install -e "code[dev]"       # core + pytest  (extras: data, viz, ifeval, gpu)
cd code
python -m pytest                 # unit tests (2 tests skip until the data below is fetched)

# Download the public SWE-bench outcome files and the SWE-ABS audit used by the
# real-data experiments (standard library only, a few MB) into rankcert/data_store/.
python scripts/fetch_data.py
```

### Programmatic use

A self-contained example on a synthetic board:

```python
import numpy as np
from rankcert.data.schema import LeaderboardData
from rankcert.pipeline import run_rankcert
from rankcert.certify.selection import certified_gate, certified_reject_gate

rng = np.random.default_rng(0)
M, n = 6, 500
true_rate = np.array([0.80, 0.70, 0.62, 0.60, 0.45, 0.30])[:, None]
Y = (rng.random((M, n)) < true_rate).astype(int)            # (models x instances) pass matrix
lb = LeaderboardData(models=[f"model_{k}" for k in range(M)],
                     instance_ids=[f"task_{i}" for i in range(n)], Y=Y)

u_upper = np.full((M, n), 0.05)   # per-(model, instance) false-positive upper bound u+
u_lower = np.full((M, n), 0.02)   # false-positive lower bound u- (e.g. detected FPs)

res  = run_rankcert(lb, u=u_upper, u_lower=u_lower, alpha=0.05)
print(res.cert.table)                                                  # intervals + rank sets
gate = certified_gate(lb, tau=0.5, u=u_upper, alpha=0.10)              # ADMIT (needs A1)
nogo = certified_reject_gate(lb, tau=0.5, u_lower=u_lower, alpha=0.10) # NO-GO (A1-free)
print("admit:", gate.selected_models(), "| no-go:", nogo.selected_models())
```

On real data, build the board with `rankcert.data.loaders.build_leaderboard("verified")`
after running `scripts/fetch_data.py`, and derive `u` / `u_lower` from an audit with
`rankcert.audit.bounds` (see `scripts/exp1_ranks/run_real_verified.py` and
`scripts/exp2_gate/run_robust_gate.py` for the full real-data workflow).

### Experiment drivers

Each script writes its CSV(s) into `outputs/` and is invoked from this `code/`
directory. The committed CSVs in `outputs/` are the ones the paper reports.

```bash
# Experiment 1 — certified ranks
python scripts/exp1_ranks/run_real_verified.py       # Verified (172) / Lite (81) boards
python scripts/exp1_ranks/run_real_tight.py          # tightest-valid intervals
python scripts/exp1_ranks/run_decomposition.py       # finite-sample vs bias decomposition
python scripts/exp1_ranks/run_paired_contrast.py     # paired ceiling-deflated contrast
python scripts/exp1_ranks/run_power_planning.py      # MDE / sample-size analysis

# Experiment 2 — deployment gates
python scripts/exp2_gate/run_robust_gate.py          # A1-free no-go + breakdown + cluster
python scripts/exp2_gate/run_fdr_gate.py             # FDR gate: sim + real + dependence
python scripts/exp2_gate/run_gate_sweep.py           # fine clean-bar grid
python scripts/validity_sim/run_real_structured_semisim.py   # known-target clean-FDR

# Validity and baselines
python scripts/validity_sim/run_validity_sweep.py    # validity & ablation sweep
python scripts/validity_sim/run_bakeoff.py           # bootstrap / Mogstad / Rank-Int / PPI

# Cross-benchmark boards
python scripts/crossbench/run_ifeval_certify.py      # IFEval
python scripts/crossbench/run_aime_contamination.py  # AIME
python scripts/crossbench/run_gpqa_certify.py        # GPQA option shuffle
python scripts/crossbench/run_lcb_contamination.py   # LiveCodeBench contamination
```

### What can be re-run from this repository

All result tables in the paper are committed in `outputs/`, so every reported number can
be inspected without re-running anything. Re-running needs the following inputs:

| Scripts | Inputs | Hardware |
| --- | --- | --- |
| `validity_sim/` except the two below | none (synthetic) | CPU |
| `exp1_ranks/*`, `exp2_gate/*` (except `run_procurement_reversal.py`), `validity_sim/run_real_structured_semisim.py` | `python scripts/fetch_data.py`; some drivers (e.g. `run_robust_gate.py`) also download SWE-bench instance metadata from HuggingFace on first use | CPU |
| `contamination/run_real_contamination.py`, then `run_contamination_controls.py` | SWE-rebench parquets, downloaded from HuggingFace by the first script (`pip install -e ".[data]"`) | CPU |
| `crossbench/*`, `validity_sim/run_audit_budget_sweep.py`, `exp2_gate/run_procurement_reversal.py` | per-model generations / scores for IFEval, AIME, GPQA, LiveCodeBench, Arena-Hard (not bundled, see below) | GPU for generation, CPU otherwise |

**SWE-bench data drift.** `fetch_data.py` reads the public
[`swe-bench/experiments`](https://github.com/swe-bench/experiments) repository, which keeps
receiving new submissions and has changed its file layout over time. The paper uses a
172-agent Verified board (agents listed in `outputs/real_verified.csv`) and an 81-agent
Lite board. Set
`RANKCERT_EXP_REV=<commit>` to pin the fetch to a fixed revision; fetching from the moving
`main` branch can give a different set of agents.

**Cross-benchmark boards.** The model generations, judge outputs and per-benchmark model
rosters (`rankcert/data_store/<bench>/model_roster.json`) used in the paper are not
bundled, so these boards cannot be regenerated out of the box: the generation scripts
expect a roster of open-weights models and their local weights. The pipelines are:

- **IFEval:** `run_ifeval_generate.py` (GPU) → `run_ifeval_score.py` (CPU, official
  verifier) → `run_ifeval_audit.py` / `run_ifeval_judge2.py` (GPU judges) → `run_ifeval_certify.py`.
  The scorer needs Google's verifier package at
  `rankcert/ifeval_lib/instruction_following_eval/` (a checkout of
  [google-research/instruction_following_eval](https://github.com/google-research/google-research/tree/master/instruction_following_eval),
  keeping the package name) and `pip install -e ".[ifeval]"`.
- **AIME:** `run_reasoning_generate.py` (GPU) → `run_aime_audit.py` (GPU judge) →
  `run_aime_contamination.py`.
- **GPQA:** `run_reasoning_generate.py` (GPU) in the primary option order and again with
  `RC_SHUFFLE_SEED=1` → `run_gpqa_certify.py`.
- **LiveCodeBench:** `prep_lcb.py` → `run_lcb_generate.py` (GPU) → `run_lcb_eval.py` →
  `run_lcb_contamination.py`, `run_lcb_bridge.py`. The executed outcomes are shipped as
  `outputs/lcb_outcomes.parquet`.
- **Arena-Hard:** `run_arenahard.py` (CPU, downloads the public judgments) →
  `run_arenahard_audit.py` (GPU judge; second judge via `run_llama_judge.py`, agreement via
  `run_arena_agreement.py`) → `run_arenahard_certify.py`, which can reuse the shipped
  `outputs/arena_audit.csv`.

> **Security note (LiveCodeBench).** `prep_lcb.py` unpickles test data from the public
> dataset, and `run_lcb_eval.py` executes model-generated Python with your user's
> permissions. Run these only inside an isolated container or VM without credentials or
> network access.

Data caches live under `rankcert/data_store/` inside `code/` (the SWE-bench fetcher and
loaders also honour `$RANKCERT_DATA`). Scripts that download from HuggingFace honour
`$HF_ENDPOINT` (default `https://huggingface.co`); model weights go to the usual
HuggingFace cache (`$HF_HOME`).

The paper figures are provided as finished files in `figures/`; the CSVs they are drawn from are in `outputs/`.

---

## Results

### Coarse structure is certified; close ranks are not

Under the tightest valid construction (empirical Bernstein + maxT) RankCert certifies
**57.2%** of all pairwise dominance relations on SWE-bench Verified (34.1% on Lite) —
the coarse tiers are real. But **no two leaderboard-adjacent agents are
distinguishable** (0.0% of adjacent pairs, every configuration), and no agent is
certifiable as #1 under any valid construction (raw-#1 rank set `[1,57]` at best).
Among the 29 expert-audited top agents RankCert certifies **0 / 406** pairwise
orderings, with or without the audit debit; the stronger paired ceiling-deflated
contrast still certifies **0 / 29** pre-registered reversals.

<p align="center"><img src="figures/fig_rankwidth_hist.png" width="70%"></p>

The naive bootstrap assigns every agent a similar narrow rank set (mean width 17.1);
a valid simultaneous certificate spreads them across most of the board (119.0 of 172).
The cause is finite sampling, not the debits: simultaneity alone drives adjacent
certifiability to 0%, and resolving real 1–2 point gaps would need roughly **40×**
today's sample budget.

The phenomenon generalizes across eight boards and five oracle types. Where the
oracle has measured weakness the debit changes the certified conclusion (SWE-bench
judge span 0.39→0.05 edge density, IFEval 0.39→0.14, Arena-Hard 0.23→0.00,
LiveCodeBench 0.04→0.00), while sanity boards (AIME, GPQA) are left untouched.

<p align="center"><img src="figures/fig_generality.png" width="62%"></p>

### The deployment gate decides even where ranks tie

**A1-free no-go (primary).** Betting on the ceiling `Y(1−u⁻)` needs only the FP lower
bound an adversarial audit supplies for free. On the full 172-agent Verified board it
places **39 / 72 / 127** agents provably below the 50 / 60 / 70% clean bars, and stays
non-vacuous (6 / 13 / 49) under a stricter repo-block cluster-robust e-value.

<p align="center"><img src="figures/fig_gate_sweep.png" width="88%"></p>

**Admit (secondary, needs A1).** The naive e-BH gate admits all 29 top agents at
τ=0.60; after the expert-audit debit only **1** survives. With per-model audit
bounds for the 20 patch-shipping agents, 17 are admitted at τ=0.50 (3 / 20 under a
joint Bonferroni level).

**Calibration against a known clean target.** In a real-structured semi-simulation
the naive gate's clean-FDR runs **0.39–0.77** against its 0.10 target, while RankCert
holds clean-FDR at **0.00** and still admits a non-vacuous 10 / 29. The same pattern
replicates judge-relative on IFEval.

<p align="center"><img src="figures/fig_fdr_vs_bias.png" width="62%"></p>

Across bias regimes RankCert is the only comparator valid in both channels
(coverage 1.00, false-dominance 0.00 under weak-oracle *and* contamination bias); the
raw-targeting baselines are valid for the public order but make false clean-dominance
claims under bias. The cost is lower power — with only the weak-oracle channel
active, PPI-Ranking is competitive and certifies more edges.

---

## License

RankCert code is released under the MIT License (see [`LICENSE`](LICENSE)).
