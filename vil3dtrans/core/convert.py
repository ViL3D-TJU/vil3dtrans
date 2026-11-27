"""Public entry point: ``convert()``.

    vox = convert(mesh, "voxelgrid", pitch=0.02)
    mesh2 = convert(vox, "mesh", method="blocky")

That is the whole API.  ``src`` is inferred from the object's type, ``method``
picks a registered converter, everything else is passed to the converter.
"""

from __future__ import annotations

import warnings
from typing import Any

from .errors import InvalidData, LossyConversionWarning
from .registry import get, list_conversions
from .types import Mesh, PointCloud, Representation, VoxelGrid

__all__ = ["convert", "list_conversions", "CONVERTERS"]

#: Public name -> class, so ``convert(x, "mesh")`` can be resolved and checked.
CONVERTERS: dict[str, type[Representation]] = {
    "pointcloud": PointCloud,
    "voxelgrid": VoxelGrid,
    "mesh": Mesh,
}


def convert(obj: Representation, dst: str, *, method: str | None = None,
            strict: bool = False, **kwargs: Any) -> Representation:
    """Convert ``obj`` to representation ``dst``.

    Parameters
    ----------
    obj
        A :class:`PointCloud`, :class:`VoxelGrid` or :class:`Mesh`.
    dst
        Target name: ``"pointcloud"``, ``"voxelgrid"`` or ``"mesh"``.
    method
        Converter name.  Omitted -> the registered default for this edge.
        See :func:`list_conversions` for what exists.
    strict
        Raise :class:`~.errors.LossyConversionWarning` instead of warning.
        Useful in tests and in pipelines that must stay lossless.
    **kwargs
        Forwarded to the converter, e.g. ``pitch=0.01`` for voxelisation.

    Returns
    -------
    Representation
        A new object; ``obj`` is never modified.
    """
    src = getattr(obj, "kind", None)
    if src not in CONVERTERS:
        raise InvalidData(
            f"cannot convert an object of type {type(obj).__name__}",
            hint=f"expected one of: {', '.join(CONVERTERS)}",
        )
    if dst not in CONVERTERS:
        raise InvalidData(
            f"unknown target representation {dst!r}",
            hint=f"expected one of: {', '.join(CONVERTERS)}",
        )

    conv = get(src, dst, method)
    if conv.lossy:
        msg = f"{src} -> {dst} ({conv.name}) is lossy: information is discarded"
        if strict:
            raise LossyConversionWarning(msg)
        warnings.warn(msg, LossyConversionWarning, stacklevel=2)

    out = conv.func(obj, **kwargs)
    if not isinstance(out, CONVERTERS[dst]):
        raise InvalidData(
            f"converter {src}->{dst}:{conv.name} returned {type(out).__name__}, "
            f"expected {CONVERTERS[dst].__name__}"
        )
    return out
