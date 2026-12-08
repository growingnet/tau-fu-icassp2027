import subprocess
import sys


def test_tau_fu_package_import_does_not_import_torch() -> None:
    script = (
        "import tau_fu, sys; assert 'torch' not in sys.modules; "
        "assert 'tau_fu.vit' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", script], check=True)
