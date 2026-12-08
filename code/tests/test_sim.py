"""Tests for the semi-simulation validity engine."""

from __future__ import annotations

from ranksentry.sim.semisim import SemiSimConfig, run_semisim, run_trial, summarize


def test_single_trial_runs():
    cfg = SemiSimConfig(M=8, n=300, audit_budget=120)
    m = run_trial(cfg, seed=0)
    assert set(m) >= {"simultaneous_coverage", "false_dominance", "power", "mean_width"}
    assert 0.0 <= m["mean_width"] <= 1.0
    assert 0.0 <= m["false_dominance"] <= 1.0


def test_validity_coverage_and_false_dominance():
    """Validity: with both corrections on, simultaneous coverage must be
    >= 1 - alpha and false-dominance <= alpha. The bounds are conservative, so in
    practice coverage ~1.0 and false-dominance ~0. Use a scaled regime (pooled
    size) where the method also retains non-trivial certification power."""
    cfg = SemiSimConfig(M=10, n=1500, theta_lo=0.15, theta_hi=0.85,
                        c_true=0.08, fp_true=0.15, audit_budget=400, alpha=0.05)
    df = run_semisim(cfg, n_trials=48, n_jobs=8, base_seed=100)
    s = summarize(df)
    assert s["simultaneous_coverage"] >= 1 - cfg.alpha - 0.05, s.to_dict()
    assert s["false_dominance"] <= cfg.alpha + 0.02, s.to_dict()
    assert s["marginal_coverage"] >= 1 - cfg.alpha - 0.02, s.to_dict()
    # at pooled scale the method certifies a non-trivial fraction of true orderings
    assert s["power"] > 0.1, s.to_dict()


def test_no_correction_undercovers():
    """Dropping BOTH corrections (treat raw pass as truth) should hurt coverage of
    theta_clean when contamination + FP are present."""
    base = SemiSimConfig(M=10, n=400, c_true=0.10, fp_true=0.25, audit_budget=150)
    naive = SemiSimConfig(M=10, n=400, c_true=0.10, fp_true=0.25,
                          audit_method="none", contam_method="none")
    s_base = summarize(run_semisim(base, n_trials=40, n_jobs=4, base_seed=7))
    s_naive = summarize(run_semisim(naive, n_trials=40, n_jobs=4, base_seed=7))
    # corrected coverage should exceed naive coverage of the *clean* estimand
    assert s_base["marginal_coverage"] >= s_naive["marginal_coverage"]
