"""pointcloud -> voxelgrid: occupancy binning.

Algorithm
---------
Nothing subtle, and that is the point: every point is dropped into a cell and
the cells are then deduplicated::

    ijk = floor((p - origin) / pitch)
    lin = i + X*(j + Y*k)          # bijective, so np.unique does the grouping

Sorting the flat indices costs O(N log N) and replaces a hash table; the
inverse ``lin -> ijk`` is two divisions and a subtraction.  Attributes of the
points that share a cell are **averaged** (normals renormalised afterwards),
which makes the result behave like a resampling of the input rather than a
subsample.

Two choices are worth stating because they are not canonical:

**Where the lattice goes.**  By default the grid hugs the point cloud: the
origin is ``xyz.min()`` and no margin is added.  Pass ``bounds=(lo, hi)`` to pin
it instead -- and note what that buys: with the same ``bounds`` and ``pitch``,
``voxelgrid -> pointcloud -> voxelgrid`` is the **identity**, because a cell
centre falls back into its own cell (``floor(ijk + 0.5) == ijk``).  That
round trip is the cheapest correctness oracle in the package.

**What a cell keeps.**  Colours become ``float32`` in ``[0, 1]`` (a mean is
fractional by nature; ``uint8`` input is divided by 255 first, matching
``mesh -> voxelgrid``).  Averaging normals across a thin wall cancels them: the
two sides of a sheet can share a cell, which is a property of the grid, not a
bug of the converter.

Complexity: O(N log N) time (sorting), O(N) extra memory.

References
----------
* Rusu, R. B., Cousins, S. (2011). "3D is here: Point Cloud Library (PCL)."
  *ICRA* -- the voxel-grid downsampling this reproduces.
* Cohen-Or, D., Kaufman, A. (1995). "Fundamentals of Surface Voxelization."
  *CVGIP: GMIP* 57(6).
"""

from __future__ import annotations

import warnings

import numpy as np

from ..core.errors import InvalidData
from ..core.registry import register
from ..core.types import PointCloud, VoxelGrid
from ._common import decode_index, group_mean, linear_index, resolve_grid, snap, unit

__all__ = ["pointcloud_to_voxelgrid"]


@register("pointcloud", "voxelgrid", "binning", lossy=True, default=True)
def pointcloud_to_voxelgrid(
    pcd: PointCloud,
    pitch: float | None = None,
    resolution: int = 256,
    *,
    bounds: tuple | None = None,
    pad: int = 0,
) -> VoxelGrid:
    """Bin the points into a sparse voxel grid.

    Parameters
    ----------
    pcd
        Input point cloud.  All coordinates must be finite.
    pitch
        Voxel edge length.  Mutually exclusive with ``resolution``.
    resolution
        Voxels along the cloud's longest axis; the pitch is derived from it.
        Ignored when ``pitch`` is given.
    bounds
        ``(lo, hi)`` world box to use instead of the cloud's bounds.  Pin it to
        reproduce the lattice of another object, or to make the round trip with
        :func:`voxelgrid_to_pointcloud` exact.
    pad
        Empty voxels added around the cloud.

    Returns
    -------
    VoxelGrid
        One voxel per occupied cell, in sorted ``lin`` order.  ``colors`` are
        ``float32`` in ``[0, 1]`` (per-cell mean) and ``normals`` are unit
        vectors (per-cell mean, renormalised) when the input has them.

    Examples
    --------
    >>> vox = convert(pcd, "voxelgrid", pitch=0.02)                 # doctest: +SKIP
    >>> vox = convert(pcd, "voxelgrid", resolution=128, pad=1)      # doctest: +SKIP
    """
    xyz = pcd.xyz
    if not np.isfinite(xyz).all():
        raise InvalidData(
            "the point cloud contains NaN or infinity",
            hint="drop those points first; they have no voxel",
        )

    origin, pitch, shape = resolve_grid(pcd, pitch, resolution, bounds, pad)
    shape_arr = np.asarray(shape, dtype=np.int64)

    # -- bin -----------------------------------------------------------------
    # snap() so that a point sitting exactly on a cell boundary lands where the
    # geometry says it should, not where floating point rounded.
    ijk = np.floor(snap((xyz - origin) / pitch)).astype(np.int64)
    inside = ((ijk >= 0).all(1) & (ijk < shape_arr).all(1))
    dropped = int((~inside).sum())
    if not inside.any():
        raise InvalidData(
            f"all {dropped} point(s) fell outside `bounds`",
            hint="widen `bounds`, or drop it to use the point cloud bounds",
        )
    if dropped:
        where_text = "`bounds`" if bounds is not None else "the grid"
        warnings.warn(
            f"{dropped} of {len(xyz)} point(s) fell outside {where_text} and "
            f"were dropped",
            UserWarning,
            stacklevel=2,
        )

    # Out-of-range indices must be removed *before* flattening: the linear index
    # of an off-grid cell can collide with a valid one.
    lin = linear_index(ijk[inside], shape)
    uniq, inverse, counts = np.unique(lin, return_inverse=True, return_counts=True)
    coords = decode_index(uniq, shape)

    colors = None
    if pcd.colors is not None:
        src = pcd.colors[inside].astype(np.float64)
        if np.issubdtype(pcd.colors.dtype, np.integer):
            src /= float(np.iinfo(pcd.colors.dtype).max)
        mean = group_mean(src, inverse, counts)
        colors = np.clip(mean, 0.0, 1.0).astype(np.float32)

    normals = None
    if pcd.normals is not None:
        normals = unit(group_mean(pcd.normals[inside], inverse, counts))

    return VoxelGrid(coords, origin, pitch, shape, colors=colors, normals=normals)
