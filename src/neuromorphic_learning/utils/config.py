"""Declarative YAML configuration loader and environment variable resolver."""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def _resolve_env_vars(value: Any) -> Any:
    """Recursively expand ``${VAR:-default}`` expressions in loaded YAML structures."""
    if isinstance(value, str):
        def _replacer(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_val = match.group(2) if match.group(2) is not None else ""
            return os.environ.get(var_name, default_val)

        return _ENV_PATTERN.sub(_replacer, value)
    if isinstance(value, list):
        return [_resolve_env_vars(item) for item in value]
    if isinstance(value, dict):
        return {k: _resolve_env_vars(v) for k, v in value.items()}
    return value


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a deep merge of two dictionaries where ``override`` takes precedence."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_yaml_raw(path: str | Path) -> dict[str, Any]:
    """Load a YAML file as a dictionary without resolving base inheritance."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of YAML config: {cfg_path}")
    return data


def load_config(
    config_path: str | Path,
    base_config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a YAML configuration with optional ``base_config`` inheritance and overrides.

    Supports ``defaults.base_config`` inside the target YAML or an explicit
    ``base_config_path``. Expands ``${VAR:-default}`` environment placeholders.
    """
    cfg_path = Path(config_path)
    raw = load_yaml_raw(cfg_path)

    merged: dict[str, Any] = {}
    is_resolved_file = cfg_path.name.endswith(".resolved.yaml")
    if base_config_path is not None:
        merged = deep_merge(merged, load_yaml_raw(base_config_path))
    elif "base_config" in raw:
        rel_base = Path(str(raw["base_config"]))
        resolved_base = rel_base if rel_base.is_absolute() else (cfg_path.parent / rel_base).resolve()
        if not resolved_base.exists():
            resolved_base = (Path.cwd() / rel_base).resolve()
        if resolved_base.exists() or not is_resolved_file:
            merged = deep_merge(merged, load_config(resolved_base))

    # Support list of additional component configs (e.g., dataset_config, model_config)
    for include_key in ("dataset_config", "model_config", "benchmark_config"):
        if include_key in raw and raw[include_key]:
            inc_path = Path(str(raw[include_key]))
            resolved_inc = inc_path if inc_path.is_absolute() else (cfg_path.parent / inc_path).resolve()
            if not resolved_inc.exists():
                resolved_inc = (Path.cwd() / inc_path).resolve()
            if resolved_inc.exists() or not is_resolved_file:
                merged = deep_merge(merged, load_config(resolved_inc))

    merged = deep_merge(merged, raw)
    if overrides:
        merged = deep_merge(merged, overrides)

    resolved = _resolve_env_vars(merged)
    assert isinstance(resolved, dict)
    return resolved


_INCLUDE_KEYS = ("base_config", "dataset_config", "model_config", "benchmark_config")


def save_resolved_config(config: dict[str, Any], output_path: str | Path) -> Path:
    """Persist a self-contained resolved YAML configuration for run-level reproducibility."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean_cfg = copy.deepcopy(config)
    for key in _INCLUDE_KEYS:
        clean_cfg.pop(key, None)
    with out.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(clean_cfg, handle, sort_keys=False, allow_unicode=True)
    return out
