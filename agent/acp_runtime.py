"""Profile-scoped runtime overrides for ACP session options.

The ACP client reads ``mode`` and ``thought_level`` on every turn.  This module is the
small persistent store behind ``/acp mode <id>`` and ``/acp thought <level>`` so a
session can switch without editing the gateway environment or restarting it.  An
override wins over the provider's environment variable; ``/acp reset`` falls back to
the environment/default.  Clients opt in with
:meth:`agent.acp_client.ACPClient.enable_runtime_overrides`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from hermes_constants import get_hermes_home
from utils import atomic_json_write, read_json_or_empty

OVERRIDE_KEYS = ("mode", "thought_level")
_RUNTIME_FILE = "acp_runtime.json"
_VALUE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_USAGE = "Usage: /acp [status | mode <id> | thought <level> | reset [mode|thought]]"


def runtime_file() -> Path:
    """Path of the profile-scoped ACP runtime override store."""
    return get_hermes_home() / _RUNTIME_FILE


def _normalize_key(key: str) -> str | None:
    normalized = key.strip().lower().replace("-", "_")
    if normalized == "thought":
        normalized = "thought_level"
    return normalized if normalized in OVERRIDE_KEYS else None


def _valid_value(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if _VALUE_RE.fullmatch(value) else None


def read_overrides() -> dict[str, str]:
    """Return valid runtime overrides; a corrupt or missing file means no overrides."""
    raw = read_json_or_empty(runtime_file())
    overrides: dict[str, str] = {}
    for key in OVERRIDE_KEYS:
        value = _valid_value(raw.get(key))
        if value is not None:
            overrides[key] = value
    return overrides


def get_override(key: str) -> str | None:
    normalized = _normalize_key(key)
    return read_overrides().get(normalized) if normalized else None


def set_override(key: str, value: str) -> str:
    """Persist one override atomically and return its normalized value."""
    normalized = _normalize_key(key)
    if normalized is None:
        raise ValueError(f"unknown ACP override key: {key!r}")
    clean = _valid_value(value)
    if clean is None:
        raise ValueError(f"invalid ACP {normalized.replace('_', ' ')} value: {value!r}")
    overrides = read_overrides()
    overrides[normalized] = clean
    atomic_json_write(runtime_file(), overrides, mode=0o600)
    return clean


def clear_override(key: str | None = None) -> dict[str, str]:
    """Remove one override, or every override when *key* is None."""
    overrides = read_overrides()
    if key is None:
        overrides.clear()
    else:
        normalized = _normalize_key(key)
        if normalized is None:
            raise ValueError(f"unknown ACP override key: {key!r}")
        overrides.pop(normalized, None)
    path = runtime_file()
    if overrides:
        atomic_json_write(path, overrides, mode=0o600)
    else:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
    return overrides


def _status_text(overrides: dict[str, str]) -> str:
    if not overrides:
        return "ACP runtime overrides: none (provider environment/default in effect)."
    lines = ["ACP runtime overrides (next turn; no restart):"]
    lines.extend(f"- {key}: `{value}`" for key, value in overrides.items())
    lines.append("Use `/acp reset [mode|thought]` to fall back to the provider environment/default.")
    return "\n".join(lines)


def handle_command(args: str) -> str:
    """Execute one ``/acp`` command and return the user-facing response."""
    tokens = str(args or "").strip().split()
    if not tokens or tokens[0].lower() in {"status", "show"}:
        return _status_text(read_overrides())
    verb = tokens[0].lower()
    if verb in {"mode", "thought", "thought-level", "thought_level"}:
        if len(tokens) != 2:
            return _USAGE
        key = "mode" if verb == "mode" else "thought_level"
        try:
            value = set_override(key, tokens[1])
        except ValueError:
            label = "mode" if key == "mode" else "thought level"
            return f"Invalid ACP {label}: `{tokens[1]}`.\n{_USAGE}"
        label = "mode" if key == "mode" else "thought level"
        return f"ACP {label} override set to `{value}` (applies to the next turn; no restart)."
    if verb == "reset":
        if len(tokens) > 2:
            return _USAGE
        key = _normalize_key(tokens[1]) if len(tokens) == 2 else None
        if len(tokens) == 2 and key is None:
            return _USAGE
        try:
            overrides = clear_override(key)
        except ValueError:
            return _USAGE
        if not overrides:
            return "ACP runtime overrides cleared (provider environment/default in effect)."
        return _status_text(overrides)
    return _USAGE
