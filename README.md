<div align="center">

# RankSentry

### Certifying Close Comparisons in AI Leaderboards with FDR-Controlled Deployment Decisions

[![AAAI-27](https://img.shields.io/badge/AAAI-2027-1565C0.svg)](https://aaai.org/conference/aaai/aaai-27/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.04061-b31b1b.svg)](https://arxiv.org/abs/2612.04061)
[![PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](https://arxiv.org/pdf/2612.04061)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue.svg)

Zhengtao Yao<sup>1\*</sup>, Hongbo Zhang<sup>2\*</sup>, Liuyang Song<sup>2</sup>, Haoyang Yao<sup>2</sup>, Rong Fu<sup>3</sup>,<br>
Jingyu Sun<sup>4</sup>, Chenhao Wei<sup>5</sup>, Lingyu Jiang<sup>6</sup>, Guang Yang<sup>5</sup>, Siheng Wang<sup>6†</sup>

<sup>1</sup>University of Southern California &nbsp; <sup>2</sup>Peking University &nbsp; <sup>3</sup>University of Macau<br>
<sup>4</sup>University of Manchester &nbsp; <sup>5</sup>Stevens Institute of Technology &nbsp; <sup>6</sup>Westlake University

<sup>\*</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding author

[**Paper**](https://arxiv.org/abs/2612.04061) · [**Quick start**](#install-and-test) · [**Reproduction**](#synthetic-reproduction) · [**Citation**](#citation-and-license)

</div>

---

## Overview

> When two systems score closely on a leaderboard, is the difference real?

RankSentry is a distribution-free framework that certifies the credibility of
leaderboard comparisons. It takes an observed leaderboard, a weak-oracle audit, and a
contamination budget, and propagates them into

- 📏 simultaneous **clean-performance intervals**,
- 🪜 a **certified partial order** with rank confidence sets, and
- 🚦 **FDR-controlled deployment gates** (admit / no-go).

Abstention is a valid output: when the data cannot support a fine ordering, RankSentry
returns no certificate; when a system can be certified *below* a deployment bar, it
returns an assumption-light **no-go**.

<p align="center"><img src="docs/assets/pipeline.png" alt="RankSentry workflow: audit and contamination bounds, clean intervals, ranking certificates and deployment gates" width="100%"></p>

<p align="center"><sub>From observed scores and audit evidence to certified rankings and deployment decisions.</sub></p>

## Repository scope

This minimal release contains the statistical library, three reproduction commands,
tests and installation metadata. Datasets, human-label CSVs, saved results,
plotting tools, paper-writing utilities and internal experiment orchestration
are maintained separately. The commands reproduce core methods, **not every
paper experiment, human audit, cross-benchmark run, ablation, figure or table**.

```text
code/
├── src/ranksentry/       statistical implementation and data loaders
├── scripts/
│   ├── fetch_data.py     public data download
│   ├── run_synthetic.py  seeded validity experiment
│   └── run_swe_bench.py  rank sets and deployment decisions
├── tests/               unit and integration tests
└── pyproject.toml       package metadata and dependencies
docs/assets/            README workflow illustration
```

## Install and test

Requires Python 3.10 or newer. All public workflows run on CPU.

```bash
git clone https://github.com/hobezhang816/RankSentry.git
cd RankSentry
python -m venv .venv
source .venv/bin/activate
python -m pip install -e "code[dev]"
cd code
python -m pytest
```

On Windows, use `.venv\Scripts\activate` to activate the environment. Run the
remaining commands from `code/`. Unit tests need no downloads or private data.
Two integration tests skip until the public SWE-bench cache is available.

## Synthetic reproduction

```bash
python scripts/run_synthetic.py --trials 20 --jobs 1 --seed 1000
```

This runs the stratum-audit validity configuration: 12 models, 500 instances,
an audit budget of 150, heterogeneous false positives and contamination, and
rank confidence parameter `alpha=0.05`. Increase `--trials` for a longer run;
a short run checks functionality rather than establishing population coverage.

| Output in `outputs/synthetic/` | Content |
| --- | --- |
| `trials.csv` | Per-trial coverage, false dominance, width and power. |
| `summary.json` | Aggregate metrics and trial count. |
| `parameters.json` | Full configuration, seed and worker count. |

Use `--output-dir PATH` to change the destination. All result files are generated
locally and ignored by Git; no result CSV is shipped with the code.

## SWE-bench reproduction

```bash
export RANKSENTRY_DATA="$PWD/ranksentry/data_store"
python scripts/fetch_data.py
python scripts/run_swe_bench.py --benchmark verified --tau 0.60
python scripts/run_swe_bench.py --benchmark lite
```

The fetcher downloads public GitHub JSON files without Hugging Face credentials.
It pins outcomes to
[`7b0ed87`](https://github.com/swe-bench/experiments/tree/7b0ed87e23b20f4250b17d4f69ef7fa008f1cca0)
and SWE-ABS counts to
[`d533630`](https://github.com/OpenAgentEval/SWE-ABS/tree/d5336305efce0064854311cce86f71a46a1fc12b).
The reference boards contain 172 Verified agents on 500 tasks and 81 Lite agents
on 300 tasks, retaining agents with at least five resolved instances.

Use the same `RANKSENTRY_DATA` for fetching, running and integration tests.
Its default is `ranksentry/data_store/` under the working directory. To download
another outcome revision, set `RANKSENTRY_EXP_REV` and use a fresh cache.

Each run writes `ranks.csv`, `bootstrap_ranks.csv` and `summary.json` under
`outputs/verified/` or `outputs/lite/`. Options: `--output-dir PATH`,
`--bootstrap N` (default 2000) and `--seed S` (default 0).

Interpret the outputs with these assumptions:

- Rank sets use empirical Bernstein and Bonferroni at `alpha=0.05` with
  **zero audit and contamination debits** (`u=0`, `c=0`). This is the baseline
  rank-uncertainty configuration, not the full audited analysis.
- Verified no-go uses SWE-ABS false-positive lower bounds on the full board,
  without audit-completeness assumption A1.
- Verified admit uses upper bounds on the audited tier only and is
  **conditional on A1**. The raw-score gate is included for comparison.
  Gate FDR parameter is `0.10`; per-model audit confidence parameter is `0.05`.
- Lite reports ranks only; Verified audit counts are not transferred to Lite.

The optional `code[data]` extra enables additional Hugging Face/Parquet loaders.
It is not required for the commands above. Run any script with `--help` for usage.

## Library API

```python
import numpy as np
from ranksentry.data.schema import LeaderboardData
from ranksentry.pipeline import run_ranksentry
from ranksentry.certify.selection import certified_gate, certified_reject_gate

rng = np.random.default_rng(0)
Y = (rng.random((3, 500)) < np.array([0.8, 0.6, 0.4])[:, None]).astype(int)
board = LeaderboardData(["A", "B", "C"], [str(i) for i in range(500)], Y)
u_upper = np.full(Y.shape, 0.05)  # illustrative inputs, not estimated audit bounds
u_lower = np.full(Y.shape, 0.01)
result = run_ranksentry(board, u=u_upper, u_lower=u_lower,
                       contam_mode="none", alpha=0.05)
print(result.cert.table)
print(certified_gate(board, 0.5, u=u_upper, contam_mode="none").selected_models())
print(certified_reject_gate(board, 0.5, u_lower=u_lower).selected_models())
```

For real applications, supply justified audit bounds and a contamination budget
or fresh-instance mask consistent with the paper's assumptions.

## Citation and license

```bibtex
@inproceedings{ranksentry2027,
  title = {RankSentry: Certifying Close Comparisons in AI Leaderboards with FDR-Controlled Deployment Decisions},
  author = {Yao, Zhengtao and Zhang, Hongbo and Song, Liuyang and Yao, Haoyang and Fu, Rong and Sun, Jingyu and Wei, Chenhao and Jiang, Lingyu and Yang, Guang and Wang, Siheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027},
  eprint = {2612.04061},
  archivePrefix = {arXiv}
}
```

Code: [MIT License](LICENSE). Downloaded data remains subject to its upstream
terms. Machine-readable citation: [CITATION.cff](CITATION.cff).
