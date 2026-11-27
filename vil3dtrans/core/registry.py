"""The conversion registry.

One edge of the graph = one :class:`Converter`.  The only metadata that earns
its place is what ``convert()`` actually needs at call time:

* ``lossy`` — whether to warn the user;
* ``default`` — which method to use when ``method=`` is omitted.

Anything fancier (GPU cost, expected quality, paper references) belongs in the
docstring of the converter, not in a schema.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable

from .errors import MissingBackend, UnsupportedConversion

__all__ = ["Converter", "REGISTRY", "register", "get", "list_conversions", "require"]


@dataclass(frozen=True)
class Converter:
    """One directed conversion ``src -> dst``.

    Attributes
    ----------
    src, dst : str
        ``"pointcloud"`` / ``"voxelgrid"`` / ``"mesh"``.
    name : str
        Method name, what the user passes as ``method=``.
    func : callable
        ``func(obj, **kwargs) -> Representation``.
    lossy : bool
        True if information is irreversibly discarded.
    default : bool
        Use this method when ``method=`` is omitted.  At most one per edge.
    """

    src: str
    dst: str
    name: str
    func: Callable
    lossy: bool = True
    default: bool = False

    def __str__(self) -> str:
        tag = "lossy" if self.lossy else "exact"
        return f"{self.src:>11} -> {self.dst:<11} {self.name:<14} ({tag})"


#: ``(src, dst) -> {name: Converter}``
REGISTRY: dict[tuple[str, str], dict[str, Converter]] = {}


def register(src: str, dst: str, name: str, *, lossy: bool = True,
             default: bool = False) -> Callable[[Callable], Callable]:
    """Decorator that adds a function to the registry.

    >>> @register("mesh", "voxelgrid", "surface", lossy=True, default=True)
    ... def mesh_to_voxel_surface(mesh, pitch):
    ...     ...
    """
    def deco(func: Callable) -> Callable:
        bucket = REGISTRY.setdefault((src, dst), {})
        if name in bucket:
            raise ValueError(f"duplicate converter {src}->{dst}:{name}")
        if default and any(c.default for c in bucket.values()):
            raise ValueError(f"{src}->{dst} already has a default method")
        bucket[name] = Converter(src, dst, name, func, lossy, default)
        return func

    return deco


def get(src: str, dst: str, name: str | None = None) -> Converter:
    """Look up a converter, with error messages that list what does exist."""
    bucket = REGISTRY.get((src, dst), {})
    if not bucket:
        raise UnsupportedConversion(
            src, dst, available=targets_from(src),
            hint=f"available targets from {src!r}: {', '.join(targets_from(src)) or 'none'}",
        )
    if name is not None:
        if name not in bucket:
            raise UnsupportedConversion(
                src, dst, available=list(bucket),
                hint=f"method {name!r} does not exist for this edge",
            )
        return bucket[name]
    for conv in bucket.values():
        if conv.default:
            return conv
    return next(iter(bucket.values()))


def targets_from(src: str) -> list[str]:
    return sorted({d for (s, d) in REGISTRY if s == src})


def edges() -> list[Converter]:
    return sorted((c for bucket in REGISTRY.values() for c in bucket.values()),
                  key=lambda c: (c.src, c.dst, c.name))


def list_conversions() -> str:
    """Printable table of every registered edge."""
    rows = [f"{'from':>11} -> {'to':<11} {'method':<14} fidelity"]
    rows += [str(c) for c in edges()]
    return "\n".join(rows)


def require(module: str, hint: str):
    """Import an optional backend, or fail with an install hint."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise MissingBackend(f"this converter needs {module!r}", hint=hint) from exc
