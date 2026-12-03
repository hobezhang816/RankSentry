<div align="center">

# RankCert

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

[**Paper**](https://arxiv.org/abs/2612.04061) · [**Quick start**](#quick-start) · [**Reproducing the paper**](#reproducing-the-paper) · [**Citation**](#citation)

</div>

---

## News

- **2026-12** — RankCert is accepted at **AAAI-27**. The paper is on [arXiv](https://arxiv.org/abs/2612.04061) and the code is released.

## Overview

> When two systems score closely on a leaderboard, is the difference real?

RankCert is a distribution-free framework that certifies the credibility of
leaderboard comparisons. It takes an observed leaderboard, a weak-oracle audit, and a
contamination budget, and propagates them into

- 📏 simultaneous **clean-performance intervals**,
- 🪜 a **certified partial order** with rank confidence sets, and
- 🚦 **FDR-controlled deployment gates** (admit / no-go).

Abstention is a valid output: when the data cannot support a fine ordering, RankCert
returns no certificate; when a system can be certified *below* a deployment bar, it
returns an assumption-light **no-go**.

<p align="center"><img src="code/figures/pipeline.png" width="95%"></p>

## Repository structure

```
.
├── code/                 Python package, experiment scripts, tests and result CSVs
│   ├── src/rankcert/     the RankCert library (audit, contamination, certify, sim, baselines)
│   ├── scripts/          experiment drivers behind the paper's tables and figures
│   ├── tests/            pytest suite
│   ├── outputs/          result CSVs reported in the paper
│   ├── human_audit/      human audit sheets and labels
│   ├── figures/          figures used in the READMEs
│   ├── pyproject.toml
│   ├── LICENSE           copy of the MIT license, shipped with the package
│   └── README.md         detailed code documentation
├── CITATION.cff
├── LICENSE
└── README.md
```

## Quick start

```bash
git clone https://github.com/hobezhang816/Rankcert.git rankcert
cd rankcert
pip install -e "code[dev]"
cd code
python -m pytest
```

A minimal end-to-end example on a synthetic leaderboard:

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

u_upper = np.full((M, n), 0.05)   # false-positive upper bound u+ from the audit
u_lower = np.full((M, n), 0.02)   # false-positive lower bound u- (e.g. detected FPs)

res  = run_rankcert(lb, u=u_upper, u_lower=u_lower, alpha=0.05)
print(res.cert.table)                                                  # intervals + rank sets
gate = certified_gate(lb, tau=0.5, u=u_upper, alpha=0.10)              # ADMIT (needs A1)
nogo = certified_reject_gate(lb, tau=0.5, u_lower=u_lower, alpha=0.10) # NO-GO (A1-free)
print("admit:", gate.selected_models(), "| no-go:", nogo.selected_models())
```

## Reproducing the paper

The statistical core is CPU-only. All result tables reported in the paper are committed
as CSVs in `code/outputs/`.

- **Simulations** re-run on a CPU with no external data.
- **SWE-bench experiments** re-run on a CPU: `python scripts/fetch_data.py` (run inside
  `code/`) downloads the public SWE-bench outcomes and the SWE-ABS audit (a few MB), and
  the human audit labels are in `code/human_audit/`. The upstream
  `swe-bench/experiments` repository keeps changing; pin it with `RANKCERT_EXP_REV=<commit>`
  to get the paper's boards.
- **Cross-benchmark boards** (IFEval, Arena-Hard, AIME, GPQA, LiveCodeBench): the model
  generations, judge labels and model rosters are not bundled. The pipelines are provided
  as GPU scripts (Linux + CUDA, `pip install -e "code[gpu]"`) and need a roster of
  open-weights models to be supplied.

See [`code/README.md`](code/README.md) for every experiment driver and the exact inputs
each one needs.

## Main findings

| Finding | Evidence (SWE-bench Verified unless noted) |
| --- | --- |
| **Coarse structure is certified; close ranks are not.** | 57.2% of all pairwise dominance relations certified, but **0%** of leaderboard-adjacent pairs; no agent certifiable as #1. |
| **The deployment gate decides even where ranks tie.** | The A1-free no-go places **39 / 72 / 127** of 172 agents provably below the 50 / 60 / 70% clean bars. |
| **Calibrated against a known clean target.** | Naive gate clean-FDR is 0.39–0.77 against a 0.10 target; RankCert holds it at **0.00** while remaining non-vacuous. |
| **It generalizes.** | Same pattern across eight boards (SWE-bench, IFEval, Arena-Hard, LiveCodeBench, AIME, GPQA, …) and five oracle types. |

<p align="center">
  <img src="code/figures/fig_rankwidth_hist.png" width="48%">
  <img src="code/figures/fig_gate_sweep.png" width="48%">
</p>

## Citation

If you find RankCert useful, please cite:

```bibtex
@inproceedings{rankcert2027,
  title     = {RankCert: Certifying Close Comparisons in AI Leaderboards with
               FDR-Controlled Deployment Decisions},
  author    = {Yao, Zhengtao and Zhang, Hongbo and Song, Liuyang and Yao, Haoyang and
               Fu, Rong and Sun, Jingyu and Wei, Chenhao and Jiang, Lingyu and
               Yang, Guang and Wang, Siheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  eprint    = {2612.04061},
  archivePrefix = {arXiv}
}
```

## License

The RankCert code is released under the [MIT License](LICENSE). `code/human_audit/`
contains excerpts of public benchmark data (SWE-bench issues and patches, IFEval prompts) that remain under their original licenses.
