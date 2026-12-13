"""clinical-its-did: quasi-experimental evaluation for clinical improvement work.

The package provides segmented-regression interrupted time series (ITS),
controlled ITS (CITS), two-way fixed effects difference-in-differences (DiD)
with cluster-robust inference, and event-study parallel-trend diagnostics.
It has no third-party runtime dependencies.
"""

from __future__ import annotations

from .engines import run_cits, run_did, run_its

__version__ = "1.0.0"

__all__ = ["run_its", "run_cits", "run_did", "__version__"]
