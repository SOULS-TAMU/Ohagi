"""Shared opt-in semantics for frontend training calls."""

from collections.abc import Mapping
from typing import Any

VIOption = bool | Mapping[str, Any] | None


def resolve_options(
    configured: VIOption = None, override: VIOption = None
) -> dict[str, Any] | None:
    """Resolve optional VI keyword arguments, with explicit False disabling VI."""
    selected = configured if override is None else override
    if selected is None or selected is False:
        return None
    if selected is not True and not isinstance(selected, Mapping):
        raise TypeError("vi must be a Boolean or a mapping of VI options")
    options = dict(configured) if isinstance(configured, Mapping) else {}
    if isinstance(selected, Mapping):
        options.update(selected)
    return options
