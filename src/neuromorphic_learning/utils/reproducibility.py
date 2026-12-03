"""Reproducibility, determinism, hardware metadata, and run-ID utilities."""

from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(
    seed: int = 42,
    deterministic_cudnn: bool = True,
    warn_only: bool = True,
) -> None:
    """Set deterministic RNG states across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic_cudnn and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(deterministic_cudnn, warn_only=warn_only)


def seed_worker(worker_id: int) -> None:
    """Deterministic worker initialization hook for PyTorch DataLoader."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_torch_generator(seed: int) -> torch.Generator:
    """Create a seeded PyTorch generator for DataLoader shuffling/sampling."""
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return gen


def generate_run_id(
    phase: str,
    stream: str,
    dataset: str,
    backbone: str,
    seed: int,
    timestamp: str | None = None,
    tokenizer: str | None = None,
    learning_rule: str | None = None,
) -> str:
    """Format run identifier following Phase 1/2/3 reproducibility conventions."""
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    model_tag = f"{tokenizer}-{backbone}" if tokenizer else backbone
    if learning_rule:
        model_tag = f"{model_tag}-{learning_rule}"
    return f"{phase}_{stream}_{dataset}_{model_tag}_s{seed}_{ts}"


def get_git_metadata(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Capture current git commit SHA and working tree cleanliness."""
    cwd = str(repo_root) if repo_root is not None else None
    info: dict[str, Any] = {"git_commit": None, "git_dirty": None}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        info["git_commit"] = commit
        info["git_dirty"] = bool(status)
    except Exception:
        pass
    return info


def get_hardware_metadata() -> dict[str, Any]:
    """Capture host CPU, RAM, OS, and CUDA GPU metadata."""
    meta: dict[str, Any] = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "cpu_count_logical": os.cpu_count(),
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        meta["gpu_total_memory_bytes"] = int(props.total_memory)
    try:
        import psutil

        vm = psutil.virtual_memory()
        meta["ram_total_bytes"] = int(vm.total)
        meta["ram_available_bytes"] = int(vm.available)
    except ImportError:
        pass
    return meta


def get_package_versions(
    packages: tuple[str, ...] = (
        "torch",
        "torchvision",
        "torchaudio",
        "snntorch",
        "tonic",
        "nir",
        "nirtorch",
        "neurobench",
        "mlflow",
        "numpy",
        "scipy",
        "scikit-learn",
        "PyYAML",
    ),
) -> dict[str, str]:
    """Return installed versions for core scientific and neuromorphic dependencies."""
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def export_pip_freeze(output_path: str | Path) -> Path:
    """Write ``pip freeze`` environment snapshot to ``output_path``."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    freeze_text = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True
    )
    out.write_text(freeze_text, encoding="utf-8")
    return out
