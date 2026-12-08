"""Contamination module: estimate inflation bounds c_{m,s} >= theta_public - theta_clean
and the stale-vs-fresh strata used to identify contaminated instances."""

from ranksentry.contamination.bounds import (
    ContaminationBounds,
    compute_contamination_bounds,
    sensitivity_grid,
)
from ranksentry.contamination.strata_assign import assign_contamination_strata

__all__ = [
    "ContaminationBounds",
    "compute_contamination_bounds",
    "sensitivity_grid",
    "assign_contamination_strata",
]
