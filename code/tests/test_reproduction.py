"""Exercise the public commands without downloading benchmark data."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from ranksentry.data.offline import build_leaderboard_offline
from ranksentry.pipeline import run_ranksentry

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def run_script(name, cwd, *arguments, cache=None):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
           "RANKSENTRY_DATA": str(cache or cwd / "empty-cache")}
    return subprocess.run([sys.executable, str(SCRIPTS / name), *map(str, arguments)],
                          cwd=cwd, env=env, capture_output=True, text=True, timeout=60)


def test_seeded_synthetic_reproduction(tmp_path):
    for name in ["first", "second"]:
        result = run_script("run_synthetic.py", tmp_path, "--trials", 2,
                            "--seed", 17, "--output-dir", tmp_path / name)
        assert result.returncode == 0, result.stderr
    for filename in ["trials.csv", "summary.json", "parameters.json"]:
        assert (tmp_path / "first" / filename).read_bytes() == (tmp_path / "second" / filename).read_bytes()
    summary = json.loads((tmp_path / "first/summary.json").read_text())
    assert summary["n_trials"] == 2
    assert 0 <= summary["simultaneous_coverage"] <= 1
    assert len(pd.read_csv(tmp_path / "first/trials.csv")) == 2


def toy_cache(cache, split):
    instances = [f"django__django-{i}" for i in range(40)]
    audit = []
    for i, count in enumerate([30, 22, 10]):
        model = f"model_{i}"
        path = cache / "experiments_lite/evaluation" / split / model / "results/results.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"generated": instances, "resolved": instances[:count]}))
        audit.append({"model": model, "modelKey": model,
                      "oldCount": count, "newCount": count - 2})
    if split == "verified":
        path = cache / "audit/swe_abs_data.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"data": audit}))


@pytest.mark.parametrize("benchmark", ["verified", "lite"])
def test_swe_command_uses_cache_and_core_rank_api(tmp_path, benchmark):
    cache = tmp_path / "cache"
    toy_cache(cache, benchmark)
    output = tmp_path / "run"
    result = run_script("run_swe_bench.py", tmp_path, "--benchmark", benchmark,
                        "--bootstrap", 12, "--output-dir", output, cache=cache)
    assert result.returncode == 0, result.stderr
    board = build_leaderboard_offline(benchmark, store=cache / "experiments_lite", min_resolved=5)
    expected = run_ranksentry(board, alpha=0.05, concentration="eb",
                              simultaneity="bonferroni", contam_mode="none")
    actual = pd.read_csv(output / "ranks.csv", index_col="model")
    pd.testing.assert_frame_equal(actual, expected.cert.table.sort_values("point_rank"))
    summary = json.loads((output / "summary.json").read_text())
    assert summary["M"] == 3 and summary["n"] == 40
    assert ("gates" in summary) == (benchmark == "verified")
    if benchmark == "verified":
        assert summary["gates"]["audited_board_size"] == 3
        assert set(summary["gates"]["admit_A1_conditional"]) <= set(summary["gates"]["admit_naive_raw"])


def test_missing_cache_has_actionable_error(tmp_path):
    result = run_script("run_swe_bench.py", tmp_path)
    assert result.returncode == 2
    assert "fetch_data.py" in result.stderr and "Traceback" not in result.stderr
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("script", ["fetch_data.py", "run_synthetic.py", "run_swe_bench.py"])
def test_help_is_offline_and_has_no_outputs(tmp_path, script):
    result = run_script(script, tmp_path, "--help")
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
    assert not (tmp_path / "empty-cache").exists()
    assert not (tmp_path / "outputs").exists()
