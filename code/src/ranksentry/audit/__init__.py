"""Weak-oracle audit: estimate distribution-free upper bounds u_{m,s} on the
probability that a passing patch is semantically incorrect (a false positive)."""

from ranksentry.audit.bounds import WeakOracleBounds, compute_weak_oracle_bounds

__all__ = [
    "WeakOracleBounds",
    "compute_weak_oracle_bounds",
]
