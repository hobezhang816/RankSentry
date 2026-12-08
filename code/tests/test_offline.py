"""Tests for the HuggingFace-free offline leaderboard loader."""
import numpy as np
import pytest

from ranksentry.data.offline import (available_offline, build_leaderboard_offline,
                                    repo_from_instance_id)


def test_repo_from_instance_id():
    assert repo_from_instance_id("astropy__astropy-12345") == "astropy/astropy"
    assert repo_from_instance_id("django__django-11099") == "django/django"
    assert repo_from_instance_id("scikit-learn__scikit-learn-25500") == "scikit-learn/scikit-learn"
    # graceful on a malformed id
    assert repo_from_instance_id("weird-id") == "weird"


@pytest.mark.skipif(not available_offline("verified"),
                    reason="cached experiments outcomes not present (run scripts/fetch_data.py)")
def test_build_verified_offline():
    lb = build_leaderboard_offline("verified", min_resolved=5)
    assert lb.n == 500                               # full Verified instance universe
    assert lb.M > 100                                # many agents
    assert set(np.unique(lb.Y)).issubset({0, 1})
    assert "repo" in lb.instance_meta.columns
    # repos parsed from ids should look like owner/name
    assert lb.instance_meta["repo"].str.contains("/").mean() > 0.9


@pytest.mark.skipif(not available_offline("lite"),
                    reason="cached lite outcomes not present")
def test_build_lite_offline():
    lb = build_leaderboard_offline("lite", min_resolved=5)
    assert lb.n == 300
    assert lb.M > 40
