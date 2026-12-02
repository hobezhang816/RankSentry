"""RankCert: distribution-free confidence sets over the true uncontaminated
coding-agent leaderboard ranking under bounded weak-oracle and contamination bias.

The package is organized as:

    rankcert.data          schema + loaders for SWE-bench-family outcomes
    rankcert.audit         weak-oracle false-positive upper bounds u_{m,s}
    rankcert.contamination contamination inflation bounds c_{m,s}
    rankcert.certify       concentration, multiple testing, clean intervals,
                           certified partial order / rank confidence sets
    rankcert.sim           synthetic semi-simulation + validity metrics
    rankcert.report        tables + figures
"""

__version__ = "0.1.0"
