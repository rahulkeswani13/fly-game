"""Configuration loading for flypong.

Loads the five frozen YAML configuration files (graph, brain, vision,
decoder, pong) from ``config/`` at the repository root (PLAN §6). This module
must work without any data files present: it only reads the config YAMLs and
never touches ``data/``.

Usage:
    from flypong import config

    pong = config.load_yaml("pong")          # plain dict
    brain = config.load_config("brain")      # dict with attribute access

Config values are frozen defaults (PLAN §10.1, §18, §23, §26–27, §39). They
must never be tuned against Pong outcomes (PLAN §54).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "CONFIG_NAMES",
    "DotConfig",
    "config_dir",
    "load_config",
    "load_yaml",
    "repo_root",
]

#: The five configuration files defined by PLAN §6.
CONFIG_NAMES = ("graph", "brain", "vision", "decoder", "pong")

_CONFIG_DIR_ENV_VAR = "FLYPONG_CONFIG_DIR"


def repo_root() -> Path:
    """Return the repository root (the directory containing pyproject.toml)."""
    probe = Path(__file__).resolve()
    for candidate in probe.parents:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    # Fallback for non-source layouts: parent of the package directory.
    return probe.parent.parent


def config_dir() -> Path:
    """Return the directory holding the YAML config files.

    Honors the ``FLYPONG_CONFIG_DIR`` environment variable for tests and
    alternative layouts; defaults to ``<repo root>/config``.
    """
    override = os.environ.get(_CONFIG_DIR_ENV_VAR)
    if override:
        return Path(override).expanduser().resolve()
    return repo_root() / "config"


def load_yaml(name: str) -> dict[str, Any]:
    """Load ``config/<name>.yaml`` relative to the repository root.

    Parameters
    ----------
    name:
        Config stem, e.g. ``"pong"`` — one of :data:`CONFIG_NAMES`.

    Returns
    -------
    dict
        The parsed YAML mapping (empty dict for an empty file).

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    ValueError
        If the top-level YAML document is not a mapping.
    """
    path = config_dir() / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(
            f"config file not found: {path} (expected one of {', '.join(CONFIG_NAMES)})"
        )
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(
            f"config file {path} must contain a YAML mapping at the top level, "
            f"got {type(data).__name__}"
        )
    return data


class DotConfig(Mapping):
    """Read-only view over a config mapping with attribute access.

    Nested mappings are wrapped lazily, so ``cfg.brain.transmitter_signs``
    style access works while the underlying values stay immutable-ish plain
    Python objects. Unknown keys raise :class:`KeyError` (``[...]``) or
    :class:`AttributeError` (attribute access), never return ``None``
    silently.
    """

    def __init__(self, data: Mapping[str, Any] | None = None):
        self._data: dict[str, Any] = dict(data or {})

    def __getitem__(self, key: str) -> Any:
        return self._wrap(self._data[key])

    def __getattr__(self, key: str) -> Any:
        # Only called when normal attribute lookup fails.
        try:
            return self._wrap(self._data[key])
        except KeyError:
            raise AttributeError(f"config has no key {key!r}") from None

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __repr__(self) -> str:
        return f"DotConfig({self._data!r})"

    def get(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        if key in self._data:
            return self._wrap(self._data[key])
        return default

    def to_dict(self) -> dict[str, Any]:
        """Return a shallow plain-dict copy of the underlying mapping."""
        return dict(self._data)

    @staticmethod
    def _wrap(value: Any) -> Any:
        if isinstance(value, Mapping) and not isinstance(value, DotConfig):
            return DotConfig(value)
        return value


def load_config(name: str) -> DotConfig:
    """Load ``config/<name>.yaml`` and return an attribute-access view."""
    return DotConfig(load_yaml(name))
