<div align="center">

# RankSentry

### Certifying Close Comparisons in AI Leaderboards with FDR-Controlled Deployment Decisions

[![AAAI 2027 Oral](https://img.shields.io/badge/AAAI-2027%20Oral-1565C0.svg)](https://aaai.org/conference/aaai/aaai-27/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.04061-b31b1b.svg)](https://arxiv.org/abs/2612.04061)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue.svg)

Zhengtao Yao<sup>1\*</sup>, Hongbo Zhang<sup>2\*</sup>, Liuyang Song<sup>2</sup>, Haoyang Yao<sup>2</sup>, Rong Fu<sup>3</sup>,<br>
Jingyu Sun<sup>4</sup>, Chenhao Wei<sup>5</sup>, Lingyu Jiang<sup>6</sup>, Guang Yang<sup>5</sup>, Siheng Wang<sup>6†</sup>

<sup>1</sup>University of Southern California &nbsp; <sup>2</sup>Peking University &nbsp; <sup>3</sup>University of Macau<br>
<sup>4</sup>University of Manchester &nbsp; <sup>5</sup>Stevens Institute of Technology &nbsp; <sup>6</sup>Westlake University

<sup>\*</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding author

[**Quick start**](#install-and-test) · [**Reproduction**](#reproducing-the-paper) · [**Citation**](#citation-and-license)

</div>

---

## News

- **2026-12** — RankSentry has been selected for an **oral presentation at AAAI 2027**!
- **2026-12** — Our paper has been accepted to **AAAI 2027**! The preprint and code are available.

## Overview

RankSentry certifies close leaderboard comparisons using audit, contamination,
and finite-sample bounds. It produces **clean-performance intervals**, **rank
confidence sets**, and **FDR-controlled deployment decisions** (admit / no-go),
and abstains when the evidence is insufficient.

<p align="center"><img src="docs/assets/pipeline.png" alt="RankSentry workflow: audit and contamination bounds, clean intervals, ranking certificates and deployment gates" width="100%"></p>

## Reproducing the paper

This release provides the core library, synthetic validity experiments, and
public-data SWE-bench workflows. It does not reproduce every paper table or
figure; human audit data and internal experiment scripts are maintained
separately. Downloads and generated results are not bundled with the code.

### Install and test

Requires **Python 3.10+**; the workflows below run on CPU.

```bash
git clone https://github.com/hobezhang816/RankSentry.git
cd RankSentry
python -m venv .venv
source .venv/bin/activate
python -m pip install -e "code[dev]"
cd code
python -m pytest
```

On Windows, activate with `.venv\Scripts\activate`. Run the remaining commands
from `code/`. Unit tests require no downloads; two integration tests skip until
the SWE-bench cache is available.

### Synthetic experiments

```bash
python scripts/run_synthetic.py --trials 20 --jobs 1 --seed 1000
```

Runs a seeded validity experiment with 12 models, 500 instances, and an audit
budget of 150. Outputs `trials.csv`, `summary.json`, and `parameters.json` to
`outputs/synthetic/`. Increase `--trials` for coverage estimates; 20 trials are
a quick functionality check.

### SWE-bench experiments

```bash
export RANKSENTRY_DATA="$PWD/ranksentry/data_store"
python scripts/fetch_data.py
python scripts/run_swe_bench.py --benchmark verified --tau 0.60
python scripts/run_swe_bench.py --benchmark lite
```

The fetcher uses public GitHub data pinned to
[SWE-bench `7b0ed87`](https://github.com/swe-bench/experiments/tree/7b0ed87e23b20f4250b17d4f69ef7fa008f1cca0)
and [SWE-ABS `d533630`](https://github.com/OpenAgentEval/SWE-ABS/tree/d5336305efce0064854311cce86f71a46a1fc12b);
no Hugging Face credentials are needed. Keep the same `RANKSENTRY_DATA` when
fetching, running, and testing.

Results are saved as `ranks.csv`, `bootstrap_ranks.csv`, and `summary.json` in
`outputs/verified/` or `outputs/lite/`.

- **Ranks:** empirical Bernstein / Bonferroni at `alpha=0.05`, with `u=0, c=0`
  (the unaudited rank-uncertainty baseline).
- **Verified gates:** no-go uses audit lower bounds without assumption A1;
  admit applies only to audited agents and is conditional on A1. Gate FDR is
  `0.10`, with per-model audit confidence parameter `0.05`.
- **Lite:** ranks only; Verified audits are not transferred to Lite.

Use `--output-dir PATH` to change output locations. SWE-bench also supports
`--bootstrap N` (default 2000) and `--seed S` (default 0).
Run either experiment script with `--help` for all options.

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
