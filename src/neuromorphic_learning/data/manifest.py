"""Dataset checksum computation and JSON manifest generation."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from neuromorphic_learning.data.base import DatasetMetadata


def compute_file_hashes(path: str | Path, chunk_size: int = 1024 * 1024) -> dict[str, str]:
    """Compute SHA-256 and MD5 checksums for a file on disk."""
    file_path = Path(path)
    sha256 = hashlib.sha256()
    md5 = hashlib.md5()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            sha256.update(chunk)
            md5.update(chunk)
    return {"sha256": sha256.hexdigest(), "md5": md5.hexdigest(), "bytes": str(file_path.stat().st_size)}


def collect_directory_checksums(
    directory: str | Path,
    patterns: tuple[str, ...] = ("*.h5", "*.zip", "*.gz", "*.tar.gz", "*-ubyte"),
    max_files: int = 32,
) -> tuple[dict[str, str], dict[str, str]]:
    """Compute SHA-256 and MD5 checksums for matching archive/data files under ``directory``."""
    root = Path(directory)
    sha256_map: dict[str, str] = {}
    md5_map: dict[str, str] = {}
    if not root.exists():
        return sha256_map, md5_map

    matched: list[Path] = []
    for pattern in patterns:
        matched.extend(sorted(root.rglob(pattern)))

    seen: set[Path] = set()
    for path in matched:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        rel = str(path.relative_to(root)).replace("\\", "/")
        hashes = compute_file_hashes(path)
        sha256_map[rel] = hashes["sha256"]
        md5_map[rel] = hashes["md5"]
        if len(seen) >= max_files:
            break
    return sha256_map, md5_map


def write_dataset_manifest(
    metadata: DatasetMetadata,
    output_path: str | Path,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Persist a structured JSON manifest describing dataset provenance and splits."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": metadata.to_dict(),
    }
    if extra:
        payload["extra"] = extra
    with out.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return out
