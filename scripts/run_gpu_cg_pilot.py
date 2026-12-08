"""Thin CLI wrapper around ``tau_fu.gpu_pilot.run_gpu_cg_pilot``.

The CLI does no orchestration: it parses arguments, builds a
``PilotConfig``, delegates to the orchestrator, and propagates the exit
code. Numerical logic lives in ``tau_fu.gpu_pilot`` and the actual GPU
solvers live in ``tau_fu.gpu_solvers``.
"""

from __future__ import annotations

import sys

from tau_fu.gpu_pilot import main

if __name__ == "__main__":
    sys.exit(main())
