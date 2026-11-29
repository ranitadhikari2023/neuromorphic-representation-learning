"""Phase 0 environment diagnostic script.

Reports active Python interpreter, installed core/neuromorphic packages,
PyTorch CUDA availability, and hardware visibility without fabricating status.
"""

from __future__ import annotations

import importlib
import platform
import sys
from importlib import metadata


MODULES_TO_CHECK = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("sklearn", "scikit-learn"),
    ("jupyterlab", "jupyterlab"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("torchaudio", "torchaudio"),
    ("snntorch", "snntorch"),
    ("tonic", "tonic"),
    ("nir", "nir"),
    ("nirtorch", "nirtorch"),
    ("neurobench", "neurobench"),
    ("mlflow", "mlflow"),
    ("yaml", "PyYAML"),
    ("pydantic", "pydantic"),
    ("dotenv", "python-dotenv"),
]


def main() -> int:
    print(f"Python executable : {sys.executable}")
    print(f"Python version    : {platform.python_version()}")
    print(f"Platform          : {platform.platform()}")
    print("-" * 72)

    missing = []
    for import_name, dist_name in MODULES_TO_CHECK:
        try:
            importlib.import_module(import_name)
            try:
                ver = metadata.version(dist_name)
            except metadata.PackageNotFoundError:
                ver = "installed (version unknown)"
            print(f"[OK]      {dist_name:<18} {ver}")
        except ImportError as exc:
            missing.append(dist_name)
            print(f"[MISSING] {dist_name:<18} ({exc})")

    print("-" * 72)
    try:
        import torch

        cuda_avail = torch.cuda.is_available()
        print(f"torch.cuda.is_available(): {cuda_avail}")
        print(f"torch.version.cuda       : {torch.version.cuda}")
        if cuda_avail:
            print(f"GPU count                : {torch.cuda.device_count()}")
            print(f"GPU[0]                   : {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("PyTorch is not installed; CUDA verification skipped.")

    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
