"""Typed, YAML-backed settings. Override with ILLIQ_CONFIG=<path> or `--set a.b=value` on the CLI."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

SRC_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SRC_DIR.parent
DEFAULT_CONFIG = SRC_DIR / "config" / "default.yaml"


class Config(dict):  # type: ignore[type-arg]
    """Nested dict with attribute access; values are plain YAML types."""

    def __getattr__(self, k: str) -> Any:
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Config(v) if isinstance(v, dict) else v


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    p = Path(str(path or os.environ.get("ILLIQ_CONFIG") or DEFAULT_CONFIG))
    with open(p, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = raw
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(val)
    return Config(raw)


def with_overrides(cfg: Config, updates: dict[str, Any]) -> Config:
    """Return a deep copy of cfg with dotted-key updates applied (cfg is never mutated)."""
    raw = copy.deepcopy(dict(cfg))
    for key, val in updates.items():
        node = raw
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = val
    return Config(raw)


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_DIR / p
