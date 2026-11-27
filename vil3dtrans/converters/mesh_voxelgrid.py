"""mesh -> voxelgrid: surface voxelisation.

Following Schwarz & Seidel (2010): project each triangle onto its **dominant
axis plane**, rasterise it in 2D, then fill the depth interval of the plane
column by column::

    n   = (b - a) x (c - a)
    w   = argmax |n|             # dominant axis, |n_w| is never small
    u,v = the other two axes

    for each cell (i, j) of the projected bounding box:
        if the cell square intersects the projected triangle:
            zmin, zmax = depth extremes of triangle ∩ square   # exact
            emit k in [floor(zmin), floor(zmax)]

The depth extremes are taken over the *intersection polygon*, not over the four
corners of the cell: a triangle that only grazes a corner would otherwise fill a
column two voxels taller than the surface really is.  The intersection of two
convex polygons is convex, so its extremes are attained at its vertices -- the
triangle vertices inside the square, the square corners inside the triangle, and
the triangle-edge/square-edge crossings.

Cost is ``O(A / h^2)`` -- proportional to the output, which is optimal.  Doing
this per triangle leaves the interpreter in charge of thousands of tiny NumPy
calls, so the implementation below flattens all (triangle, cell) and
(triangle, cell, k) pairs into two ragged arrays and rasterises them in a
handful of vectorised operations, the same way the GPU version does.

Two fill modes
--------------
``conservative`` (default, 26-separating)
    Every voxel whose box touches the triangle is emitted.  No gaps, small
    triangles are never lost, the shell can be one voxel thicker.
``thin`` (6-separating)
    One voxel per projected column, at the depth of the cell centre.  Thinner,
    but can leak diagonally and **can drop triangles smaller than one voxel**.

Anything that reconstructs a mesh from the voxels (blocky meshing, marching
cubes) must use ``conservative``: a hole in the shell becomes a hole in the
output mesh.

Conventions
-----------
* All geometry is evaluated in **index space** ``(p - origin) / pitch``;
  doing it in world coordinates loses precision when the model is far from the
  origin or the pitch is small.
* Voxel ``(i, j, k)`` covers ``[i, i+1) x [j, j+1) x [k, k+1)`` in index space,
  so a surface lying exactly on a cell boundary belongs to the upper cell.

References
----------
* Schwarz, M., Seidel, H.-P. (2010). "Fast Parallel Surface and Solid
  Voxelization on GPUs." *ACM TOG* 29(6) (SIGGRAPH Asia).
* Cohen-Or, D., Kaufman, A. (1995). "Fundamentals of Surface Voxelization."
  *CVGIP: GMIP* 57(6), 453-461. -- 6/26-separating definitions.
* Kaufman, A. (1987). "Efficient Algorithms for 3D Scan-Conversion of
  Parametric Curves, Surfaces, and Volumes." *SIGGRAPH '87*.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..core.errors import InvalidData
from ..core.registry import register
from ..core.types import Mesh, VoxelGrid
from ._common import (
    TOL,
    decode_index,
    linear_index,
    resolve_grid,
    snap,
    unit,
)

__all__ = ["mesh_to_voxelgrid_surface"]

_EPS = 1e-12


@register("mesh", "voxelgrid", "surface", lossy=True, default=True)
def mesh_to_voxelgrid_surface(
    mesh: Mesh,
    pitch: float | None = None,
    resolution: int = 256,
    *,
    mode: str = "conservative",
    bounds: tuple | None = None,
    pad: int = 1,
    colors: bool = True,
    normals: bool = True,
    batch_size: int = 262_144,
) -> VoxelGrid:
    """Voxelise the *surface* of ``mesh``.

    Parameters
    ----------
    mesh
        Triangle mesh.  Does not need to be watertight.
    pitch
        Voxel edge length.  Mutually exclusive with ``resolution``.
    resolution
        Number of voxels along the longest axis; ``pitch`` is derived from it.
        Ignored when ``pitch`` is given.
    mode
        ``"conservative"`` -- 26-separating, no gaps, 0-1 voxel thicker.
        ``"thin"`` -- 6-separating, thinner, may leak or drop tiny triangles.
        ``"solid"`` -- not implemented yet (needs a watertight mesh).
    bounds
        ``(lo, hi)`` world-space box to voxelise instead of the mesh bounds.
        Use it to make the grid reproducible across models: with automatic
        bounds a 1e-6 shift of the mesh shifts every voxel index.
    pad
        Empty voxels added around the object.  Keep >= 1: blocky meshing and
        marching cubes both need a closed neighbourhood.
    colors
        Barycentric interpolation of ``mesh.vertex_colors`` at the cell centre
        of each projected column.  When several triangles hit the same voxel the
        first hit wins, which keeps the result deterministic and independent of
        ``batch_size``.
    normals
        Accumulate an area-weighted mean normal per voxel.  Worth keeping on:
        the mesh already knows the orientation, and it is the only thing that
        makes ``voxelgrid -> pointcloud`` able to emit correctly oriented
        normals instead of guessing them back from the occupancy.

    batch_size
        Maximum projected triangle/cell candidates processed per batch. Even
        a single large triangle is split across batches. Final occupied cells
        and per-triangle metadata remain in memory. Results are combined by a
        binary merge tree; geometry batches never exceed this limit.

    Returns
    -------
    VoxelGrid
        Sparse, with ``colors`` in float32 ``[0, 1]`` when the mesh has them and
        unit ``normals`` in float64.

    Examples
    --------
    >>> vox = convert(mesh, "voxelgrid", pitch=0.01)                     # doctest: +SKIP
    >>> vox = convert(mesh, "voxelgrid", resolution=256, mode="thin")    # doctest: +SKIP
    """
    if (not isinstance(batch_size, (int, np.integer))
            or isinstance(batch_size, (bool, np.bool_)) or batch_size < 1):
        raise InvalidData("batch_size must be a positive integer")
    if mode not in ("conservative", "thin", "solid"):
        raise InvalidData(
            f"unknown mode={mode!r}",
            hint="expected 'conservative' (default), 'thin' or 'solid'",
        )
    if mode == "solid":
        raise NotImplementedError(
            "solid voxelisation is not implemented yet: it needs a watertight "
            "mesh and a different algorithm (scanline parity or flood fill)"
        )
    if mesh.n_faces == 0:
        raise InvalidData("cannot voxelise an empty mesh (no faces)")
    if pitch is not None and pitch <= 0:
        raise InvalidData(f"pitch must be positive, got {pitch}")

    origin, pitch, shape = resolve_grid(mesh, pitch, resolution, bounds, pad)
    if min(shape) < 3:
        raise InvalidData(
            f"the grid is only {shape}; increase pad or resolution",
            hint="at least 3 voxels per axis are needed so the shell has an empty border",
        )

    # -- move to index space once ------------------------------------------
    q = (mesh.vertices - origin) / pitch
    tri_all = q[mesh.faces]                                # (F, 3, 3)
    cross_all = np.cross(tri_all[:, 1] - tri_all[:, 0],
                         tri_all[:, 2] - tri_all[:, 0])     # |cross| = 2 * area
    keep = np.linalg.norm(cross_all, axis=1) > _EPS
    if not keep.any():
        raise InvalidData(
            "every triangle is degenerate (zero area)",
            hint="check the vertices; coincident or collinear points produce no voxel",
        )
    tri = tri_all[keep]
    cross = cross_all[keep]
    n_tris = len(tri)

    # -- dominant axis per triangle, and the two remaining axes ------------
    w = np.argmax(np.abs(cross), axis=1)                   # (F,)
    uv_axes = np.empty((n_tris, 2), dtype=np.int64)
    for axis, others in ((0, (1, 2)), (1, (0, 2)), (2, (0, 1))):
        sel = w == axis
        uv_axes[sel] = others
    uv = np.take_along_axis(tri, uv_axes[:, None, :], axis=2)   # (F, 3, 2)

    # -- projected bounding boxes, clipped to the grid ---------------------
    lo = np.floor(snap(uv.min(1))).astype(np.int64)
    hi = np.floor(snap(uv.max(1))).astype(np.int64)
    extent = np.asarray(shape, dtype=np.int64)[uv_axes]        # (F, 2)
    hi = np.minimum(hi, extent)                                # drop off-grid cells
    lo = np.maximum(lo, -1)
    box = hi - lo + 1
    counts = np.where((box > 0).all(1), box[:, 0] * box[:, 1], 0)

    ends = np.cumsum(counts, dtype=np.int64)
    starts = ends - counts
    levels = []
    vcol = None
    kept_faces = mesh.faces[keep]
    if colors and mesh.vertex_colors is not None:
        vcol = mesh.vertex_colors.astype(np.float64)
        if np.issubdtype(mesh.vertex_colors.dtype, np.integer):
            vcol /= 255.0
    dropped_total = 0
    area2 = np.linalg.norm(cross_all, axis=1)[keep]
    triangle_normals = area2[:, None] * unit(cross) if normals else None
    total = int(ends[-1])
    offset = 0
    while offset < total:
        step = batch_size
        candidate = np.arange(offset, min(offset + step, total))
        offset = min(offset + step, total)
        row_id = np.searchsorted(ends, candidate, side="right")
        local = candidate - starts[row_id]
        width = (hi[:, 0] - lo[:, 0] + 1)[row_id]
        gu = lo[row_id, 0] + local % width
        gv = lo[row_id, 1] + local // width

        # -- keep the cells whose square intersects the projected triangle -----
        p_cells = uv[row_id]                                   # (N, 3, 2)
        if mode == "conservative":
            mask = _overlap_mask(p_cells, gu, gv)
        else:
            bary = _barycentric(p_cells, gu + 0.5, gv + 0.5)
            mask = (bary >= -TOL).all(1)
        row_id, gu, gv = row_id[mask], gu[mask], gv[mask]
        p_cells = p_cells[mask]
        if len(row_id) == 0:
            continue

        # -- depth interval of the triangle inside each cell ---------------------
        a_cells = tri[row_id, 0]                               # (N, 3)
        n_cells = cross[row_id]
        u_cells = uv_axes[row_id, 0]
        v_cells = uv_axes[row_id, 1]
        w_cells = w[row_id]
        c0, c1, c2 = _plane_coeffs(a_cells, n_cells, u_cells, v_cells)
        if mode == "conservative":
            k0, k1 = _depth_interval(p_cells, gu, gv, c0, c1, c2)
        else:
            zc = c0 + c1 * (gu + 0.5) + c2 * (gv + 0.5)
            k0 = np.floor(snap(zc)).astype(np.int64)
            k1 = k0.copy()

        # -- flatten (cell, k) pairs -------------------------------------------
        nk = k1 - k0 + 1
        cell_id = np.repeat(np.arange(len(gu)), nk)
        kk = k0[cell_id] + np.arange(int(nk.sum())) - np.repeat(np.cumsum(nk) - nk, nk)

        index = np.empty((len(kk), 3), dtype=np.int64)
        rows = np.arange(len(kk))
        index[rows, u_cells[cell_id]] = gu[cell_id]
        index[rows, v_cells[cell_id]] = gv[cell_id]
        index[rows, w_cells[cell_id]] = kk
        lin = linear_index(index, shape)

        # -- clip, de-duplicate -------------------------------------------------
        inside = ((index >= 0) & (index < np.asarray(shape))).all(axis=1)
        dropped = int((~inside).sum())
        dropped_total += dropped
        if not inside.any():
            continue
        lin = lin[inside]

        out_colors = None
        if vcol is not None:
            tri_col = vcol[kept_faces[row_id]]
            bc = _barycentric(p_cells, gu + 0.5, gv + 0.5)
            bc = np.clip(bc, 0.0, 1.0)
            bc /= np.maximum(bc.sum(1, keepdims=True), _EPS)
            col = np.einsum("nk,nkc->nc", bc, tri_col)[cell_id][inside]
            out_colors = col.astype(np.float32)

        uniq, first, inverse = np.unique(lin, return_index=True, return_inverse=True)
        batch_colors = out_colors[first] if out_colors is not None else None
        batch_normals = None
        if normals:
            weighted = triangle_normals[row_id[cell_id][inside]]
            batch_normals = np.stack([
                np.bincount(inverse, weights=weighted[:, axis], minlength=len(uniq))
                for axis in range(3)
            ], axis=1)

        run = (uniq, batch_colors, batch_normals)
        level = 0
        while level < len(levels) and levels[level] is not None:
            run = _merge_runs(levels[level], run)
            levels[level] = None
            level += 1
        if level == len(levels):
            levels.append(run)
        else:
            levels[level] = run
    result = None
    # Higher levels are older, preserving first-hit colour order.
    for run in reversed(levels):
        if run is not None:
            result = run if result is None else _merge_runs(result, run)
    if result is None:
        raise InvalidData("all geometry fell outside `bounds` or produced no voxel")
    keys, result_colors, normal_sums = result
    if not len(keys):
        raise InvalidData("all geometry fell outside `bounds` or produced no voxel",
                          hint="widen bounds or increase resolution")
    if dropped_total:
        warnings.warn(f"{dropped_total} candidate voxel(s) fell outside the grid and were dropped",
                      UserWarning, stacklevel=2)
    return VoxelGrid(decode_index(keys, shape), origin, pitch, shape,
                     colors=result_colors,
                     normals=unit(normal_sums) if normals else None)



# ---------------------------------------------------------------------------
# geometry kernels (all vectorised over cells)
# ---------------------------------------------------------------------------
def _merge_runs(left, right):
    """Merge two chronological occupied-cell runs, retaining first colours."""
    keys, first, inverse = np.unique(np.concatenate((left[0], right[0])),
                                    return_index=True, return_inverse=True)
    colors = None
    normals = None
    if left[1] is not None:
        colors = np.concatenate((left[1], right[1]))[first]
    if left[2] is not None:
        values = np.concatenate((left[2], right[2]))
        normals = np.stack([
            np.bincount(inverse, weights=values[:, axis], minlength=len(keys))
            for axis in range(3)
        ], axis=1)
    return keys, colors, normals


def _plane_coeffs(a, normal, u, v):
    """Affine depth of the triangle plane: ``z(U, V) = c0 + c1*U + c2*V``.

    Solving ``n . (x - a) = 0`` for the dominant axis once per cell keeps the
    per-sample work to two multiply-adds.
    """
    w = 3 - u - v

    def at(arr, idx):
        return np.take_along_axis(arr, idx[:, None], 1)[:, 0]

    aw, au, av = at(a, w), at(a, u), at(a, v)
    nw, nu, nv = at(normal, w), at(normal, u), at(normal, v)
    return aw + (nu * au + nv * av) / nw, -nu / nw, -nv / nw


def _depth_interval(p, gu, gv, c0, c1, c2):
    """Voxel range covered by the triangle/cell intersection, exactly.

    Evaluating the plane at the four corners of the whole cell square
    over-estimates the depth whenever the triangle only grazes a corner of the
    cell: a steep triangle then fills a column two voxels taller than the
    surface really is.  The intersection of a triangle and a square is a convex
    polygon, so its depth extremes are attained at its own vertices -- which are
    only (a) triangle vertices inside the square, (b) square corners inside the
    triangle, and (c) triangle-edge/square-edge crossings.
    """
    n = len(gu)
    zlo = np.full(n, np.inf)
    zhi = np.full(n, -np.inf)

    def add(lo, hi, z, ok):
        np.minimum(lo, np.where(ok, z, np.inf), out=lo)
        np.maximum(hi, np.where(ok, z, -np.inf), out=hi)

    # (b) square corners inside the triangle
    corner_z = np.empty((n, 4))
    corner_ok = np.empty((n, 4), dtype=bool)
    for k, (du, dv) in enumerate(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))):
        U, V = gu + du, gv + dv
        corner_ok[:, k] = (_barycentric(p, U, V) >= -TOL).all(1)
        corner_z[:, k] = c0 + c1 * U + c2 * V
        add(zlo, zhi, corner_z[:, k], corner_ok[:, k])

    # all four corners inside the triangle -> the square is inside the triangle,
    # so the corner depths already are the exact extremes
    todo = np.flatnonzero(~corner_ok.all(1))
    if len(todo) == 0:
        return _voxel_range(zlo, zhi, c0 + c1 * (gu + 0.5) + c2 * (gv + 0.5))

    ps, gus, gvs = p[todo], gu[todo], gv[todo]
    s0, s1, s2 = c0[todo], c1[todo], c2[todo]
    lo = np.full(len(todo), np.inf)
    hi = np.full(len(todo), -np.inf)
    eps = 1e-9

    for k in range(4):                                   # (b) again, for the subset
        add(lo, hi, corner_z[todo, k], corner_ok[todo, k])

    # (a) triangle vertices inside the square
    for i in range(3):
        x, y = ps[:, i, 0], ps[:, i, 1]
        ok = ((x >= gus - eps) & (x <= gus + 1 + eps)
              & (y >= gvs - eps) & (y <= gvs + 1 + eps))
        add(lo, hi, s0 + s1 * x + s2 * y, ok)

    # (c) triangle edges crossing a square edge
    for i in range(3):
        ax, ay = ps[:, i, 0], ps[:, i, 1]
        dx = ps[:, (i + 1) % 3, 0] - ax
        dy = ps[:, (i + 1) % 3, 1] - ay
        for c, horizontal in ((gus, False), (gus + 1, False),
                              (gvs, True), (gvs + 1, True)):
            if horizontal:                     # square edge V = c, free coordinate x
                num, start, step, lim = c - ay, ax, dx, gus
            else:                              # square edge U = c, free coordinate y
                num, start, step, lim = c - ax, ay, dy, gvs
            denom = dy if horizontal else dx
            t = num / np.where(denom == 0, 1.0, denom)
            free = start + t * step
            ok = ((denom != 0) & (t >= -eps) & (t <= 1 + eps)
                  & (free >= lim - eps) & (free <= lim + 1 + eps))
            U = free if horizontal else c
            V = c if horizontal else free
            add(lo, hi, s0 + s1 * U + s2 * V, ok)

    zlo[todo] = lo
    zhi[todo] = hi
    return _voxel_range(zlo, zhi, c0 + c1 * (gu + 0.5) + c2 * (gv + 0.5))


def _voxel_range(zlo, zhi, fallback):
    """``floor`` of the depth extremes; ``fallback`` for numerically empty cells."""
    empty = ~np.isfinite(zlo)
    if empty.any():
        zlo = np.where(empty, fallback, zlo)
        zhi = np.where(empty, fallback, zhi)
    return (np.floor(snap(zlo)).astype(np.int64),
            np.floor(snap(zhi)).astype(np.int64))


def _overlap_mask(p, gu, gv) -> np.ndarray:
    """2D separating-axis test between each cell square and its triangle.

    Two convex polygons are disjoint iff some axis separates them.  The
    candidates are the box axes and the three edge normals; the triangle's
    projection on each axis is a per-cell constant because ``p`` is already
    gathered per cell.
    """
    overlap = np.ones(len(gu), dtype=bool)
    e = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 0] - p[:, 2]], axis=1)

    for j in range(5):
        if j == 0:
            ax, ay = np.ones(len(gu), dtype=np.float64), np.zeros(len(gu), dtype=np.float64)
        elif j == 1:
            ax, ay = np.zeros(len(gu), dtype=np.float64), np.ones(len(gu), dtype=np.float64)
        else:
            edge = e[:, j - 2]
            ax, ay = edge[:, 1], -edge[:, 0]

        proj = p[:, :, 0] * ax[:, None] + p[:, :, 1] * ay[:, None]   # (N, 3)
        t_min = proj.min(1)
        t_max = proj.max(1)

        base = gu * ax + gv * ay
        box_min = base + np.minimum(0.0, ax) + np.minimum(0.0, ay)
        box_max = base + np.maximum(0.0, ax) + np.maximum(0.0, ay)

        overlap &= ~((box_max < t_min - TOL) | (box_min > t_max + TOL))
        if not overlap.any():
            break
    return overlap


def _barycentric(p: np.ndarray, U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Barycentric coordinates of ``(U, V)`` w.r.t. each projected triangle."""
    x0, y0 = p[:, 0, 0], p[:, 0, 1]
    x1, y1 = p[:, 1, 0], p[:, 1, 1]
    x2, y2 = p[:, 2, 0], p[:, 2, 1]
    det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    det = np.where(np.abs(det) < _EPS, _EPS, det)
    w0 = ((y1 - y2) * (U - x2) + (x2 - x1) * (V - y2)) / det
    w1 = ((y2 - y0) * (U - x2) + (x0 - x2) * (V - y2)) / det
    return np.stack([w0, w1, 1.0 - w0 - w1], axis=1)
