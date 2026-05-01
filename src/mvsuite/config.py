"""Layered config loader.

Order of precedence (highest first):
  1. CLI overrides (dict passed to `load_config(overrides=...)`).
  2. Project-local config file, if present.
  3. User-supplied --config file.
  4. Bundled package default (loaded via `importlib.resources` so it works
     regardless of whether the package is editable-installed, wheel-installed,
     or zipped — the old `Path(__file__).parent.parent.parent / "configs" / ...`
     trick breaks the moment someone installs the wheel into site-packages).

The result is a plain dict — kept un-typed deliberately so backends can extend
the schema without us having to update a Pydantic model in lockstep.
"""

from __future__ import annotations

from copy import deepcopy
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

_DEFAULT_RESOURCE = ("mvsuite._resources", "default.yaml")


def _read_yaml_text(text: str, *, source: str) -> dict[str, Any]:
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config from {source} must contain a YAML mapping at the top level.")
    return data


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return _read_yaml_text(f.read(), source=str(path))


def _load_default() -> dict[str, Any]:
    pkg, name = _DEFAULT_RESOURCE
    text = resources.files(pkg).joinpath(name).read_text(encoding="utf-8")
    return _read_yaml_text(text, source=f"{pkg}/{name}")


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, val in overlay.items():
        if key in out and isinstance(out[key], dict) and isinstance(val, dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = deepcopy(val)
    return out


def load_config(
    *,
    user_config: Path | None = None,
    project_config: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = _load_default()
    if user_config is not None:
        cfg = _deep_merge(cfg, _read_yaml(user_config))
    if project_config is not None and project_config.exists():
        cfg = _deep_merge(cfg, _read_yaml(project_config))
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return cfg


def default_config_text() -> str:
    """Expose the bundled YAML so `mvsuite show-config` etc. can dump it."""
    pkg, name = _DEFAULT_RESOURCE
    return resources.files(pkg).joinpath(name).read_text(encoding="utf-8")
