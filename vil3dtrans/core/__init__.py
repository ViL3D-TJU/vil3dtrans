"""Core layer: data structures, registry and dispatch.

Nothing here may import an optional backend at module scope.
"""

from __future__ import annotations

from . import convert, errors, registry, types

__all__ = ["convert", "errors", "registry", "types"]
