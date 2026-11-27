"""Grid bookkeeping shared by the voxel converters.

Every voxelising conversion has to answer the same question: *which* lattice
does a given ``pitch`` / ``resolution`` / ``bounds`` triple produce?  Both
directions must answer it identically, otherwise ``voxelgrid -> pointcloud ->
voxelgrid`` is not the identity -- and that identity is the cheapest
correctness oracle this package has.  Keeping the arithmetic in one place is
cheaper than keeping two copies in sync.

The index convention itself lives in :class:`vil3dtrans.core.types.VoxelGrid`::

    ijk    = floor((p - origin) / pitch)
    centre = origin + (ijk + 0.5) * pitch
"""

from __future__ import annotations

import numpy as np

from ..core.errors import InvalidData

__all__ = [
    "TOL",
    "snap",
    "unit",
    "resolve_grid",
    "group_mean",
    "linear_index",
    "decode_index",
    "in_bounds",
]

#: Absolute tolerance in *index* units: 1e-9 of a cell is far below any voxel
#: resolution a user would ask for, and far above float64 noise.
TOL = 1e-9


def snap(x):
    """Snap values that are within float noise of an integer.

    ``(1.2 - (-0.2)) / 0.2`` is ``5.999999999999999``, not ``6``, so a face that
    lies exactly on a cell boundary would land one voxel short.  Snapping makes
    the result independent of how the pitch happens to round.

    The tolerance is relative, because index coordinates can be large (a 1e6 m
    model at a 1e-3 m pitch reaches 1e9 voxels).
    """
    r = np.round(x)
    tol = np.maximum(TOL, 4 * np.abs(np.spacing(r)))
    return np.where(np.abs(x - r) <= tol, r, x)


def unit(v: np.ndarray) -> np.ndarray:
    """Row-wise normalisation that maps zero vectors to zero (not NaN)."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v, dtype=np.float64), where=n > 0)


def resolve_grid(obj, pitch: float | None = None, resolution: int = 256,
                 bounds: tuple | None = None, pad: int = 0):
    """Turn ``(pitch | resolution, bounds, pad)`` into ``(origin, pitch, shape)``.

    Parameters
    ----------
    obj
        Anything with ``bounds()`` -- the fallback extent when ``bounds`` is
        not given.
    pitch
        Voxel edge length.  Mutually exclusive with ``resolution``.
    resolution
        Voxels along the longest axis; the pitch is derived from it.
    bounds
        ``(lo, hi)`` world box to use instead of the object's bounds.  Pin it
        when you need the same lattice for two different objects.
    pad
        Empty voxels added on the low side and, through the closed upper end,
        on the high side too.

    Notes
    -----
    The grid is **closed at the upper end**: the cell that contains ``hi`` is
    part of ``shape``.  That is why a zero-extent axis still gets one cell, and
    why ``shape`` is ``ceil(extent / pitch) + 2*pad + 1`` rather than plain
    ``ceil(extent / pitch)``.
    """
    if not isinstance(pad, (int, np.integer)) or isinstance(pad, (bool, np.bool_)) or pad < 0:
        raise InvalidData(f"pad must be >= 0, got {pad}")
    lo, hi = obj.bounds()
    if bounds is not None:
        lo, hi = (np.asarray(bounds[0], np.float64).reshape(3),
                  np.asarray(bounds[1], np.float64).reshape(3))
        if (hi < lo).any():
            raise InvalidData("bounds must satisfy hi >= lo on every axis")
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise InvalidData("bounds must be finite")
    extent = hi - lo

    if pitch is None:
        if not isinstance(resolution, (int, np.integer)) or isinstance(resolution, (bool, np.bool_)) or resolution < 1:
            raise InvalidData(f"resolution must be >= 1, got {resolution}")
        longest = float(extent.max())
        if longest <= 0:
            raise InvalidData(
                "the object has no extent, so a pitch cannot be derived",
                hint="pass pitch= explicitly, or resolution to a bigger extent",
            )
        pitch = longest / float(resolution)
    pitch = float(pitch)
    if not np.isfinite(pitch) or pitch <= 0:
        raise InvalidData(f"the derived pitch is {pitch}; use a larger resolution")

    origin = lo - pad * pitch
    shape = tuple(int(s) for s in np.ceil(extent / pitch).astype(np.int64) + 2 * pad + 1)
    return origin, pitch, shape


def linear_index(ijk: np.ndarray, shape) -> np.ndarray:
    """Flatten ``(N, 3)`` integer indices into ``i + X*(j + Y*k)``.

    Any bijection works here; this one is chosen because the inverse
    (:func:`decode_index`) is two divisions and a subtraction.

    The caller must guarantee ``0 <= ijk < shape``: an out-of-range index still
    produces a *valid-looking* linear index and would silently collide.
    """
    x_size, y_size, _ = shape
    return ijk[:, 0] + x_size * (ijk[:, 1] + y_size * ijk[:, 2])


def decode_index(lin: np.ndarray, shape) -> np.ndarray:
    """Inverse of :func:`linear_index`, as an ``(N, 3)`` int32 array."""
    x_size, y_size, _ = shape
    plane = x_size * y_size
    z_index = lin // plane
    rem = lin - z_index * plane
    y_index = rem // x_size
    x_index = rem - y_index * x_size
    return np.stack([x_index, y_index, z_index], axis=1).astype(np.int32)


def group_mean(values: np.ndarray, inverse: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Per-group mean of ``values`` (N, C), given the group of every row.

    ``inverse`` and ``counts`` come straight from
    ``np.unique(keys, return_inverse=True, return_counts=True)`` so the caller
    pays for one sort and nothing else.  Dividing by ``counts`` does not change
    the *direction* of a mean vector, only its length, which is why the same
    helper serves colours and normals.
    """
    total = np.stack(
        [np.bincount(inverse, weights=values[:, c]) for c in range(values.shape[1])],
        axis=1,
    )
    return total / counts[:, None]


def in_bounds(lin: np.ndarray, shape) -> np.ndarray:
    """Mask of the linear indices that decode to a cell inside ``shape``."""
    x_size, y_size, z_size = shape
    plane = x_size * y_size
    z_index = lin // plane
    rem = lin - z_index * plane
    y_index = rem // x_size
    x_index = rem - y_index * x_size
    return ((x_index >= 0) & (x_index < x_size)
            & (y_index >= 0) & (y_index < y_size)
            & (z_index >= 0) & (z_index < z_size))
