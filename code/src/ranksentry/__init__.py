"""RankSentry: distribution-free confidence sets over the true uncontaminated
coding-agent leaderboard ranking under bounded weak-oracle and contamination bias.

The package is organized as:

    ranksentry.data          schema + loaders for SWE-bench-family outcomes
    ranksentry.audit         weak-oracle false-positive upper bounds u_{m,s}
    ranksentry.contamination contamination inflation bounds c_{m,s}
    ranksentry.certify       concentration, multiple testing, clean intervals,
                           certified partial order / rank confidence sets
    ranksentry.sim           synthetic semi-simulation + validity metrics
    ranksentry.report        tables + figures
"""

__version__ = "0.1.0"
