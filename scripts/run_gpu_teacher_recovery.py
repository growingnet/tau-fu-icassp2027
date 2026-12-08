"""Thin CLI wrapper around ``tau_fu.gpu_teacher_recovery.run_gpu_teacher_recovery``.

Numerical logic lives in ``tau_fu.gpu_teacher_recovery``. The matrix-free
operator lives in ``tau_fu.gpu_solvers`` and is not copied here.
"""

from __future__ import annotations

import sys

from tau_fu.gpu_teacher_recovery import main

if __name__ == "__main__":
    sys.exit(main())
