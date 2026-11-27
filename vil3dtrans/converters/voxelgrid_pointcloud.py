"""voxelgrid -> pointcloud: one point per occupied cell.

Algorithm
---------
A voxel grid already *is* a point set with an implicit lattice, and the index
convention of :class:`~vil3dtrans.core.types.VoxelGrid` fixes the mapping::

    centre = origin + (ijk + 0.5) * pitch

so the conversion is a read-off -- O(M) time, no search, and no parameter that
can move the geometry.  What the options decide is *which* cells and *where
inside* the cell:

``where="surface"``
    Only the cells with at least one empty face-neighbour.  A solid grid then
    yields its shell, which is what reconstruction wants: interior points sit
    inside the isosurface, change nothing, and still cost time and memory.
    The test is the same as :meth:`VoxelGrid.is_surface`.

``position="random"``
    Jitter every point uniformly inside its own cell.  A lattice is a
    *structured* noise pattern, and Poisson reconstruction happily reproduces
    the structure as ripples; independent jitter inside the same cell averages
    out while keeping the guarantee that each point stays within half a cell of
    where the grid put it.  Seeded, never the global RNG.

``normals=``
    ``"stored"`` passes :attr:`VoxelGrid.normals` through (what a voxelised
    point cloud kept); ``"exposed"`` derives the normal of the blocky surface;
    ``"none"`` drops them.

    The exposed-face normal is not an estimate.  The blocky surface of a voxel
    set is a union of axis-aligned unit squares, so for each cell the outward
    normal is the *sum* of the outward normals of its empty faces, normalised:
    a face-centre cell gets ``+-e_k``, a corner cell gets
    ``(+-1, +-1, +-1)/sqrt(3)``.

    The caveat that matters in practice: a **one-voxel-thick shell has two
    sides**, so its exposed-face normals cancel and come out zero.  That is not
    a limitation of the code but of the geometry -- a thin wall has no
    "outside".  It is why ``mesh -> voxelgrid`` stores per-voxel normals from
    the mesh, and why ``normals="stored"`` is the default here.

References
----------
* Cohen-Or, D., Kaufman, A. (1995). "Fundamentals of Surface Voxelization."
  *CVGIP: GMIP* 57(6), 453-461. -- exposed faces and surface voxels.
* Kazhdan, M., Bolitho, M., Hoppe, H. (2006). "Poisson Surface Reconstruction."
  *SGP* -- why the jitter and the normals matter for the next step.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..core.errors import InvalidData
from ..core.registry import register
from ..core.types import PointCloud, VoxelGrid
from ._common import unit

__all__ = ["voxelgrid_to_pointcloud"]


@register("voxelgrid", "pointcloud", "cells", lossy=True, default=True)
def voxelgrid_to_pointcloud(
    grid: VoxelGrid,
    *,
    where: str = "all",
    position: str = "center",
    normals: str = "stored",
    seed: int = 0,
) -> PointCloud:
    """Turn every occupied cell into one point.

    Parameters
    ----------
    grid
        Sparse voxel grid.
    where
        ``"all"`` (default) -- one point per occupied cell.

        ``"surface"`` -- only cells with an empty face-neighbour, i.e. the shell
        of a solid grid.
    position
        ``"center"`` (default) -- exactly at the cell centre.

        ``"random"`` -- uniformly inside the cell, ``centre + U(-0.5, 0.5) *
        pitch``.  Use it before Poisson reconstruction; the point set stops
        being a lattice.
    normals
        ``"stored"`` (default) -- pass ``grid.normals`` through, if present.

        ``"exposed"`` -- derive the blocky-surface normal from the occupied
        neighbourhood.  Exact for a *solid* grid; a one-voxel-thick shell has
        two sides that cancel, so it yields zero normals and a warning.

        ``"none"`` -- no normals.
    seed
        Seed for ``np.random.default_rng``; only used by ``position="random"``.

    Returns
    -------
    PointCloud
        ``colors`` are copied from the grid (same dtype); ``normals`` are
        float64 unit vectors when requested.

    Examples
    --------
    >>> pcd = convert(grid, "pointcloud")                        # doctest: +SKIP
    >>> pcd = convert(grid, "pointcloud", where="surface",
    ...               normals="exposed")                         # doctest: +SKIP
    """
    if where not in ("all", "surface"):
        raise InvalidData(
            f"unknown where={where!r}", hint="expected 'all' or 'surface'"
        )
    if position not in ("center", "random"):
        raise InvalidData(
            f"unknown position={position!r}", hint="expected 'center' or 'random'"
        )
    if normals not in ("stored", "exposed", "none"):
        raise InvalidData(
            f"unknown normals={normals!r}",
            hint="expected 'stored', 'exposed' or 'none'",
        )
    if len(grid) == 0:
        raise InvalidData("cannot convert an empty voxel grid")

    mask = grid.is_surface() if where == "surface" else np.ones(len(grid), dtype=bool)
    if not mask.any():                                   # only for where="surface"
        raise InvalidData(
            "the grid has no surface voxel",
            hint="every cell is surrounded by occupied cells; use where='all'",
        )

    xyz = grid.centers[mask]
    if position == "random":
        rng = np.random.default_rng(seed)
        xyz = xyz + (rng.random(xyz.shape) - 0.5) * grid.pitch

    colors = None if grid.colors is None else grid.colors[mask]

    out_normals = None
    if normals == "stored" and grid.normals is not None:
        out_normals = unit(grid.normals[mask])
    elif normals == "exposed":
        out_normals = _exposed_normals(grid, mask)
        zero = ~np.any(out_normals, axis=1)
        if zero.any():
            warnings.warn(
                f"{int(zero.sum())} of {len(out_normals)} selected cell(s) get "
                f"the zero normal: their exposed faces cancel, which is what a "
                f"one-voxel-thick wall does (it has two sides). Use "
                f"normals='stored' -- mesh -> voxelgrid stores them -- or a "
                f"solid grid.",
                UserWarning,
                stacklevel=2,
            )

    return PointCloud(xyz, colors=colors, normals=out_normals)


def _exposed_normals(grid: VoxelGrid, mask: np.ndarray) -> np.ndarray:
    """Sum of the outward normals of each cell's empty faces, normalised.

    The neighbourhood is read from the *whole* grid, not from the selected
    cells: restricting it first would make every selected cell look exposed.
    The border of the grid counts as empty, so a shell that touches the grid
    boundary is still a surface -- which is correct, and why ``pad >= 1``
    matters when the grid was produced by a voxeliser.
    """
    exposed = grid.exposed_faces()[mask]
    return unit(exposed[:, :, 1].astype(float) - exposed[:, :, 0])
