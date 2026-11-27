"""Exceptions and warnings.

Every error carries a ``hint``, because "shape mismatch" without "expected
(N, 3)" costs people ten minutes.
"""

from __future__ import annotations

__all__ = [
    "Vil3DError",
    "InvalidData",
    "UnsupportedConversion",
    "MissingBackend",
    "LossyConversionWarning",
    "ManifoldWarning",
]


class Vil3DError(Exception):
    """Base class for everything this library raises."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        self.hint = hint
        super().__init__(f"{message}\n  hint: {hint}" if hint else message)


class InvalidData(Vil3DError):
    """An object violates the data model: bad shape, dtype, range or topology."""


class UnsupportedConversion(Vil3DError):
    """No converter for ``src -> dst``, or the requested method does not exist."""

    def __init__(self, src: str, dst: str, *, available=(), hint: str | None = None) -> None:
        msg = f"cannot convert {src!r} -> {dst!r}"
        if available:
            msg += "\n  known methods: " + ", ".join(sorted(available))
        super().__init__(msg, hint=hint)


class MissingBackend(Vil3DError):
    """The converter exists but an optional dependency is not installed."""


class LossyConversionWarning(UserWarning):
    """The conversion irreversibly discards information (sampling, voxelising,
    throwing away a solid interior, estimating normals, ...).

    Silence it on purpose if you must::

        warnings.filterwarnings("ignore", category=LossyConversionWarning)
    """


class ManifoldWarning(UserWarning):
    """Checked dual extraction returned a mesh that is not a closed 2-manifold.

    Emitted by voxelgrid_to_mesh_manifold / method="manifold". The output is
    returned unchanged; this warning does not indicate that repair occurred.
    """
