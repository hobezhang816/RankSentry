# RankSentry Python implementation

RankSentry computes simultaneous score intervals, partial orders, rank sets and
FDR-controlled deployment decisions. Python 3.10 or newer is required; the public
workflows run on CPU.

From a repository checkout:

```bash
python -m pip install -e "code[dev]"
cd code
python scripts/run_synthetic.py --trials 20 --jobs 1 --seed 1000
python -m pytest
```

The public checkout has three entry points in `scripts/`: `fetch_data.py`,
`run_synthetic.py` and `run_swe_bench.py`. See the
[project README](https://github.com/hobezhang816/RankSentry#readme) for inputs,
outputs, assumptions and complete commands. Run scripts and tests from a Git
checkout; the wheel contains the library.

Public APIs include `ranksentry.pipeline.run_ranksentry`,
`ranksentry.certify.selection.certified_gate` and
`ranksentry.certify.selection.certified_reject_gate`. Implementations live in
`src/ranksentry/`; tests live in `tests/`.

Datasets, audit labels, paper-specific workflows, plotting and writing utilities
are excluded. These commands reproduce core methods, not every paper experiment
or table. Code is licensed under [MIT](LICENSE).
