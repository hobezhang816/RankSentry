"""Synthetic semi-simulation + validity metrics for RankCert.

Audited labels are treated as ground truth; artificial contamination and
weak-oracle false-positive perturbations are injected with known parameters, which
makes measurable: simultaneous coverage, false-dominance rate, interval width,
power, Kendall-tau stability, certified-edge density and sample efficiency.
"""

from rankcert.sim.metrics import TrialMetrics, evaluate_trial
from rankcert.sim.semisim import SemiSimConfig, run_semisim, run_trial

__all__ = ["TrialMetrics", "evaluate_trial", "SemiSimConfig", "run_semisim", "run_trial"]
