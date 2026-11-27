"""voxelgrid -> mesh: five ways to turn occupancy into triangles.

Common setup
------------
The three isosurface modes sample a scalar field on the lattice of **voxel
centres**, padded by one layer of zeros::

    field[i, j, k] = 1 if voxel (i-1, j-1, k-1) is occupied else 0

A sample sits at ``origin + (i - 0.5) * pitch``, so a crossing between two
samples at ``level = 0.5`` lands exactly half way, i.e. **on the boundary plane
between two voxels**.  That is the whole trick behind the coordinate
arithmetic: the extracted surface sits where the voxel boundary is, not half a
cell inside it, and the padding is what closes it at the border of the grid.

Which mode, and what "manifold" costs
-------------------------------------
====================  ===========  =============================================
mode                  manifold?    what it is
====================  ===========  =============================================
``blocky``            no           the *exact* boundary of the voxel set
``surface_nets``      no           dual, one vertex per cell
``dual``              yes*         dual, one vertex per surface patch (MDC)
``manifold``          checked      ``dual`` + ``is_manifold()``, warns on failure
``marching_cubes``    no           Lewiner MC on the binary field
====================  ===========  =============================================

\* with one exception, and it is a property of the *input*, not of the code.

The dual construction
.....................
A **cell** (eight samples) owns one vertex per connected surface patch inside
it; a **sample-lattice edge** owns exactly one quad, joining the four cells
around it.  Two facts then follow from the combinatorics alone.

* Every crossing edge of a cell lies in exactly two of the cell's faces, and a
  face that has a crossing has exactly two of them, so the "same vertex, shared
  face" links put **exactly two links on every crossing edge**.  That link
  graph is 2-regular, so its components are cycles and every vertex fan is a
  closed cycle: **vertices are always manifold**, for any occupancy pattern.
* A quad edge inside a sample face joins the two cells of that face.  A face
  with two crossings owns one such quad edge and both of its quads use it --
  exactly two triangles, fine.  A face with **four** crossings owns two arcs,
  i.e. *two* quad edges between the same pair of cells; if both arcs belong to
  one patch in both cells, the two collapse onto the same mesh edge and four
  triangles share it.

So the only way the result fails is a face crossed twice.  Four crossings mean
the face's four samples alternate, so the surface has to pass through that face
twice: a tunnel through a wall one sample thick.  A *dual* mesh cannot express
that, because its edges are in one-to-one correspondence with the pairs of cells
sharing a face -- a face crossed twice would need two edges between the same two
vertices, and an indexed mesh has no way to tell them apart.  It also cannot be
repaired afterwards: the triangle soup has already lost which triangles belong
together.  The situation needs a particular arrangement of the nine-ish voxels
around one face, so it does not come up for the voxel sets this package
produces (the surface of a closed mesh), and on noisy occupancy -- random
occupancy, not a solid -- it appears on roughly one face in three hundred.  That
is why ``voxelgrid_to_mesh_manifold()`` verifies rather than assumes.

How the ambiguity is resolved
.............................
The patch enumeration is a 256-entry table over the sign pattern of the eight
corners.  A face with four crossings is resolved by pairing the crossings
**around each positive corner**, i.e. keeping the two occupied corners apart
rather than tunnelling between them.  For a binary field the trilinear saddle
value equals the level exactly -- every ambiguous face is degenerate -- so both
resolutions are defensible; what matters is that the choice depends only on the
four corner signs of the face, hence two cells sharing a face agree.  That is
the consistency argument of Dual Marching Cubes (Nielson 2004) and Manifold
Dual Contouring (Schaefer & Ju 2007).  Exhaustive search over *all* 64 rules of
this form shows that no rule is manifold for every one of the 254 sign
patterns, which is the input-side obstruction above, restated.

``surface_nets`` is the same machine with the splitting turned off: one vertex
per cell.  A cell whose isosurface holds two sheets then welds them into a
single vertex, and an ambiguous face's two arcs collapse onto one edge, so the
sheets pinch together.  Two voxels touching at a *corner* give a bowtie vertex
(watertight, not manifold); two touching along an *edge* give an edge with four
triangles (neither).  On the random field mentioned above it leaves 179 doubled
edges where ``dual`` leaves four.  It exists because it is the classic,
easy-to-read formulation.

``blocky`` is not an isosurface at all: it emits the exposed voxel faces and,
with ``merge=True``, merges coplanar rectangles.  It is the only mode that is
*exact*, and the only one that can represent a voxel set whose boundary is
genuinely non-manifold (two voxels touching along an edge, or at a corner).
Prefer it when you need the voxel set itself; prefer ``dual`` when a downstream
algorithm needs a 2-manifold.


References
----------
* Lorensen, H. E., Cline, W. E. (1987). "Marching Cubes: A High Resolution 3D
  Surface Construction Algorithm." *SIGGRAPH*.
* Lewiner, T., Lopes, H., Vieira, A. W., Tavares, G. (2003). "Efficient
  Implementation of Marching Cubes' Cases with Topological Guarantees."
  *Journal of Graphics Tools* 8(2) -- the variant scikit-image implements.
* Gibson, S. F. F. (1998). "Constrained Elastic Surface Nets: Generating Smooth
  Surfaces from Binary Segmented Data." *MICCAI* -- surface nets, and the
  offset/sharpness argument for binary volumes.
* Nielson, G. M. (2004). "Dual Marching Cubes." *IEEE Visualization* --
  manifold dual extraction from an octree.
* Ju, T., Losasso, F., Schaefer, S., Warren, J. (2002). "Dual Contouring of
  Hermite Data." *SIGGRAPH* -- the dual construction and QEF vertex placement.
* Schaefer, S., Ju, T. (2007). "Manifold Dual Contouring." *IEEE TVCG* 13(3) --
  one vertex per surface component, which is what guarantees the manifold.
* Lysenko, M. (2012). "Meshing in a Minecraft Game" -- greedy rectangle merging
  for the blocky mode (folklore, no paper).
"""

from __future__ import annotations

import warnings

import numpy as np

from ..core.errors import InvalidData, ManifoldWarning
from ..core.registry import register, require
from ..core.types import Mesh, VoxelGrid
from ._common import decode_index, group_mean, linear_index

__all__ = [
    "voxelgrid_to_mesh_blocky",
    "voxelgrid_to_mesh_surface_nets",
    "voxelgrid_to_mesh_dual",
    "voxelgrid_to_mesh_marching_cubes",
    "voxelgrid_to_mesh_manifold",
]

#: The isolevel.  A binary field crosses 0.5 exactly half way between two
#: samples, i.e. on the voxel boundary plane -- see the module docstring.
_LEVEL = 0.5


# ---------------------------------------------------------------------------
# cube combinatorics (shared by the dual modes)
# ---------------------------------------------------------------------------
#: Corner ``c`` sits at (i, j, k) with ``c = 4*i + 2*j + k``.
_CORNER_OFFSETS = np.array(
    [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.int64
)


def _corner_id(i: int, j: int, k: int) -> int:
    return 4 * i + 2 * j + k


#: ``(axis, b_axis, c_axis, pb, pc)`` for each edge; ``edge_id = 4*axis+2*pb+pc``.
_EDGES = []
for _axis in range(3):
    _b, _c = (_axis + 1) % 3, (_axis + 2) % 3
    for _pb in (0, 1):
        for _pc in (0, 1):
            _EDGES.append((_axis, _b, _c, _pb, _pc))


def _edge_corners(axis: int, pb: int, pc: int) -> tuple[int, int]:
    b, c = (axis + 1) % 3, (axis + 2) % 3
    lo = [0, 0, 0]
    hi = [0, 0, 0]
    hi[axis] = 1
    lo[b] = hi[b] = pb
    lo[c] = hi[c] = pc
    return _corner_id(*lo), _corner_id(*hi)


#: The 6 faces: ``(axis, side, corner_ids_in_cyclic_order)``.
_FACES = []
for _axis in range(3):
    _b, _c = (_axis + 1) % 3, (_axis + 2) % 3
    for _side in (0, 1):
        corners = []
        for _u, _v in ((0, 0), (1, 0), (1, 1), (0, 1)):
            p = [0, 0, 0]
            p[_axis] = _side
            p[_b] = _u
            p[_c] = _v
            corners.append(_corner_id(*p))
        _FACES.append((_axis, _side, corners))

_EDGE_OF_PAIR = {
    tuple(sorted(_edge_corners(axis, pb, pc))): 4 * axis + 2 * pb + pc
    for axis in range(3)
    for pb in (0, 1)
    for pc in (0, 1)
}
_EDGE_CORNERS = [
    _edge_corners(axis, pb, pc)
    for axis in range(3)
    for pb in (0, 1)
    for pc in (0, 1)
]


def _component_tables():
    """Component count and edge labels for every 8-bit corner sign pattern.

    ``ncomp[sign]`` is how many separate surface patches a cell with that sign
    pattern contains; ``label[sign, edge]`` is the patch that owns ``edge``.

    Faces with four crossings (the alternating / "saddle" face) are resolved by
    pairing the crossings **around each positive corner**, i.e. the two
    occupied corners are kept apart instead of being tunnelled together.  That
    is a choice -- for a binary field sampled at 0.5 the trilinear saddle value
    equals the level exactly, so both resolutions are defensible -- but it is a
    *consistent* choice, because it only depends on the four corner signs of
    the face and therefore agrees in both cells sharing that face.
    """
    ncomp = np.zeros(256, dtype=np.uint8)
    label = np.zeros((256, 12), dtype=np.uint8)

    for sign in range(256):
        on = np.array([(sign >> c) & 1 for c in range(8)], dtype=bool)
        crossing = [e for e in range(12)
                    if on[_EDGE_CORNERS[e][0]] != on[_EDGE_CORNERS[e][1]]]
        if not crossing:
            continue

        parent = {e: e for e in crossing}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for _axis, _side, corners in _FACES:
            edges = [_EDGE_OF_PAIR[tuple(sorted((corners[i], corners[(i + 1) % 4])))]
                     for i in range(4)]
            here = [e for e in edges if e in parent]
            if len(here) == 2:
                union(here[0], here[1])
            elif len(here) == 4:
                for i in range(4):
                    if on[corners[i]]:
                        union(edges[(i - 1) % 4], edges[i])

        roots = sorted({find(e) for e in crossing})
        for e in crossing:
            label[sign, e] = roots.index(find(e))
        ncomp[sign] = len(roots)

    return ncomp, label


_NCOMP, _LABEL = _component_tables()


# ---------------------------------------------------------------------------
# shared field helpers
# ---------------------------------------------------------------------------
def _padded_field(grid: VoxelGrid) -> np.ndarray:
    """``(shape + 2)`` float32 occupancy: 1 at voxel centres, 0 everywhere else.

    The extra zero layer is not cosmetic.  Without it the surface would be open
    wherever an occupied voxel touches the border of the grid, and (for the
    dual modes) a crossing edge at the border would not have four cells around
    it to close its quad.
    """
    field = np.zeros(tuple(np.asarray(grid.shape, dtype=np.int64) + 2), dtype=np.float32)
    field[tuple((grid.coords.astype(np.int64) + 1).T)] = 1.0
    return field


def _crossings(signs: np.ndarray, axis: int) -> np.ndarray:
    """``(E, 3)`` indices of the sample edges along ``axis`` with a sign change."""
    lo = [slice(None)] * 3
    hi = [slice(None)] * 3
    lo[axis] = slice(0, -1)
    hi[axis] = slice(1, None)
    return np.argwhere(signs[tuple(lo)] != signs[tuple(hi)])


def _color_lookup(grid: VoxelGrid):
    """``(sorted keys, colour ids in key order, palette, ids in input order)``.

    Returns ``None`` when the grid carries no colours.  Two orderings are
    needed: the sorted one for probing a cell's neighbourhood, and the input
    one so the blocky mode can attach a colour to the faces it emits.
    """
    if grid.colors is None:
        return None
    flat = np.asarray(grid.colors).reshape(len(grid), -1)
    palette, ids = np.unique(flat, axis=0, return_inverse=True)
    palette = palette.astype(np.float64)
    if np.issubdtype(np.asarray(grid.colors).dtype, np.integer):
        palette /= float(np.iinfo(np.asarray(grid.colors).dtype).max)
    ids = ids.reshape(-1).astype(np.int64)
    keys = linear_index(grid.coords.astype(np.int64), grid.shape)
    order = np.argsort(keys, kind="stable")
    return keys[order], ids[order], palette, ids


def _cell_colors(cells: np.ndarray, grid: VoxelGrid, lookup) -> np.ndarray | None:
    """Mean colour of the occupied voxels around each cell.

    A cell spans samples ``p .. p+1`` along each axis, i.e. voxels
    ``p-1 .. p``; averaging the occupied ones is local, needs no dense colour
    volume, and gives a smooth result because neighbouring cells share seven of
    their eight candidates.
    """
    if lookup is None:
        return None
    keys, ids, palette, _ = lookup
    shape = np.asarray(grid.shape, dtype=np.int64)
    total = np.zeros((len(cells), 3), dtype=np.float64)
    count = np.zeros(len(cells), dtype=np.float64)
    for offset in _CORNER_OFFSETS:
        vox = cells + offset - 1
        valid = np.all((vox >= 0) & (vox < shape), axis=1)
        safe = np.where(valid[:, None], vox, 0)
        q = linear_index(safe, grid.shape)
        pos = np.clip(np.searchsorted(keys, q), 0, max(len(keys) - 1, 0))
        hit = valid & (keys[pos] == q) if len(keys) else np.zeros(len(cells), bool)
        total[hit] += palette[ids[pos[hit]]]
        count[hit] += 1
    if not np.all(count > 0):                       # empty cells cannot be surface
        raise InvalidData("internal error: a surface cell has no occupied voxel")
    return total / count[:, None]


# ---------------------------------------------------------------------------
# 1. blocky: the exact boundary of the voxel set
# ---------------------------------------------------------------------------
@register("voxelgrid", "mesh", "blocky", lossy=True, default=True)
def voxelgrid_to_mesh_blocky(
    grid: VoxelGrid,
    *,
    merge: bool = False,
    weld: bool = True,
    colors: bool = True,
) -> Mesh:
    """Emit the exposed voxel faces, optionally merged into rectangles.

    This is the *exact* boundary of the union of voxel boxes: every vertex lies
    on an integer lattice plane, the enclosed volume is exactly
    ``len(grid) * pitch**3``, and the surface area is exactly the exposed face
    count times ``pitch**2``.

    Parameters
    ----------
    grid
        Sparse voxel grid.
    merge
        Merge coplanar faces into maximal rectangles.  A 256x256 wall costs one
        quad instead of 65536.  Faces are only merged when they share a normal
        *and* a colour.

        This is a geometric simplification, not a topology-preserving one: a
        rectangle spanning several cells meets the neighbouring strips along
        part of its edge only, which leaves **T-junctions**.  Area and volume
        stay exact, but meshes with T-junctions are not watertight by index.
        Keep ``merge=False`` (the default) when the result must be a closed
        2-manifold.
    weld
        Share vertices between adjacent faces.  Required for a mesh that is
        watertight *by index*; with ``weld=False`` each quad gets its own four
        vertices, which keeps every face a single flat colour (MagicaVoxel
        style) at the cost of ``is_watertight()`` returning False.
    colors
        Carry ``grid.colors`` over.  With ``weld=True`` a vertex takes the mean
        of the faces around it, so two colours meeting at a corner blend.

    Notes
    -----
    A voxel set whose cells touch only along an edge or a corner has a genuinely
    non-manifold boundary (four faces meet at one edge).  No triangle mesh can
    represent that as a 2-manifold, so this mode does not try: use ``dual`` if
    you need one, and accept that it resolves the contact instead of showing it.
    """
    if len(grid) == 0:
        raise InvalidData("cannot convert an empty voxel grid")

    coords = grid.coords.astype(np.int64)
    shape = np.asarray(grid.shape, dtype=np.int64)
    keys = np.sort(linear_index(coords, grid.shape))

    lookup = _color_lookup(grid) if colors else None
    if lookup is None:
        color_id = np.zeros(len(coords), dtype=np.int64)
        palette = np.zeros((1, 3), dtype=np.float64)
    else:
        palette = lookup[2]
        color_id = lookup[3]

    quads, quad_colors = [], []
    for axis in range(3):
        b, c = (axis + 1) % 3, (axis + 2) % 3
        for step in (-1, 1):
            neighbour = coords.copy()
            neighbour[:, axis] += step
            valid = (neighbour[:, axis] >= 0) & (neighbour[:, axis] < shape[axis])
            occupied = np.zeros(len(coords), dtype=bool)
            if valid.any():
                occupied[valid] = _member(
                    keys, linear_index(neighbour[valid], grid.shape)
                )
            exposed = ~occupied
            if not exposed.any():
                continue

            plane = coords[exposed, axis] + (1 if step > 0 else 0)
            u = coords[exposed, b]
            v = coords[exposed, c]
            cid = color_id[exposed]

            if merge:
                corners, cid = _merge_quads(plane, u, v, cid, shape, axis, b, c)
            else:
                corners = _face_corners(plane, u, v, axis, b, c)

            if step < 0:                       # flip the winding to stay outward
                corners = corners[:, ::-1]
            quads.append(corners)
            quad_colors.append(cid)

    corners = np.concatenate(quads, axis=0)             # (Q, 4, 3) lattice points
    cid = np.concatenate(quad_colors)
    face_colors = palette[cid]

    if weld:
        flat = linear_index(corners.reshape(-1, 3), tuple(shape + 1))
        uniq, inverse = np.unique(flat, return_inverse=True)
        vertices = grid.origin + decode_index(uniq, tuple(shape + 1)) * grid.pitch
        faces = inverse.reshape(-1, 4)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
        counts = np.bincount(inverse, minlength=len(uniq))
        vertex_colors = group_mean(np.repeat(face_colors, 4, axis=0), inverse, counts)
    else:
        vertices = (grid.origin
                    + corners.reshape(-1, 3) * grid.pitch)
        faces = np.arange(4 * len(corners)).reshape(-1, 4)[
            :, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
        vertex_colors = np.repeat(face_colors, 4, axis=0)

    return Mesh(vertices, faces,
                vertex_colors=vertex_colors if lookup is not None else None)


def _member(sorted_keys: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Membership test against an ascending key array."""
    if not len(sorted_keys):
        return np.zeros(len(query), dtype=bool)
    pos = np.clip(np.searchsorted(sorted_keys, query), 0, len(sorted_keys) - 1)
    return sorted_keys[pos] == query


def _face_corners(plane, u, v, axis, b, c) -> np.ndarray:
    """Four lattice corners of the face at ``plane``, counter-clockwise about +axis."""
    q = np.zeros((len(plane), 4, 3), dtype=np.int64)
    q[:, :, axis] = plane[:, None]
    q[:, 0, b], q[:, 0, c] = u, v
    q[:, 1, b], q[:, 1, c] = u + 1, v
    q[:, 2, b], q[:, 2, c] = u + 1, v + 1
    q[:, 3, b], q[:, 3, c] = u, v + 1
    return q


def _merge_quads(plane, u, v, cid, shape, axis, b, c):
    """Greedy 2D rectangle merge of the faces on every plane of one direction.

    1. split each row into maximal runs of equal (occupied, colour);
    2. sort the runs by ``(u0, u1, colour)`` and merge those that also sit on
       consecutive rows.

    Both steps are array operations: no per-voxel Python loop.  Merging by
    colour is what keeps a two-tone voxel model from averaging into mud, but it
    also means a per-voxel noise texture cannot merge anything -- that is a
    property of the data, not a bug.
    """
    width = int(shape[b])
    height = int(shape[c])
    rectangles, colors = [], []

    order = np.argsort(plane, kind="stable")
    plane, u, v, cid = plane[order], u[order], v[order], cid[order]
    cuts = np.flatnonzero(np.diff(plane)) + 1
    for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(plane)]):
        grid = np.zeros((height, width + 2), dtype=np.int64)
        grid[v[lo:hi], u[lo:hi] + 1] = cid[lo:hi] + 1

        change = grid[:, 1:] != grid[:, :-1]
        rows, starts = np.nonzero(change & (grid[:, 1:] != 0))
        _, ends = np.nonzero(change & (grid[:, :-1] != 0))
        u0 = starts
        u1 = ends - 1
        run_color = grid[rows, starts + 1] - 1

        key = u0 + width * u1 + width * width * run_color
        order = np.lexsort((rows, key))
        key, rows = key[order], rows[order]
        fresh = np.empty(len(order), dtype=bool)
        fresh[0] = True
        fresh[1:] = (key[1:] != key[:-1]) | (rows[1:] != rows[:-1] + 1)
        v0 = rows[fresh]
        v1 = rows[np.r_[fresh[1:], True]]
        ku = key[fresh]
        ru0 = ku % width
        ru1 = (ku // width) % width
        rcid = ku // (width * width)

        q = np.zeros((len(v0), 4, 3), dtype=np.int64)
        q[:, :, axis] = plane[lo]
        q[:, 0, b], q[:, 0, c] = ru0, v0
        q[:, 1, b], q[:, 1, c] = ru1 + 1, v0
        q[:, 2, b], q[:, 2, c] = ru1 + 1, v1 + 1
        q[:, 3, b], q[:, 3, c] = ru0, v1 + 1
        rectangles.append(q)
        colors.append(rcid)

    return np.concatenate(rectangles, axis=0), np.concatenate(colors)


# ---------------------------------------------------------------------------
# 2. dual extraction: surface_nets and dual share everything but the splitting
# ---------------------------------------------------------------------------
@register("voxelgrid", "mesh", "surface_nets", lossy=True)
def voxelgrid_to_mesh_surface_nets(
    grid: VoxelGrid, *, colors: bool = True,
    iterations: int = 0, energy_tol: float | None = 1e-5,
) -> Mesh:
    """Surface nets with cell-constrained elastic relaxation.

    iterations is the maximum number of full relaxation sweeps; zero preserves
    the original edge-crossing-centroid extraction. energy_tol stops when
    abs(E_previous - E_new) / E_previous <= energy_tol (or E_previous is zero).
    None disables early stopping. E sums squared lengths of unique quad edges,
    in grid units. Each vertex stays in its original sample-lattice cell.
    Red/black coordinate minimisation updates independent cells in parallel.
    This smooths geometry but does not repair topology or preserve volume.
    Small structures can collapse; smoothing is opt-in (iterations=0 default).
    """
    if (not isinstance(iterations, (int, np.integer))
            or isinstance(iterations, (bool, np.bool_)) or iterations < 0):
        raise InvalidData("iterations must be a nonnegative integer")
    if energy_tol is not None:
        if (not np.isscalar(energy_tol) or isinstance(energy_tol, (bool, np.bool_))
                or not isinstance(energy_tol, (int, float, np.integer, np.floating))
                or not np.isfinite(energy_tol) or energy_tol < 0):
            raise InvalidData("energy_tol must be finite and nonnegative, or None")
    return _dual(grid, split=False, colors=colors,
                 iterations=iterations, energy_tol=energy_tol)


@register("voxelgrid", "mesh", "dual", lossy=True)
def voxelgrid_to_mesh_dual(grid: VoxelGrid, *, colors: bool = True) -> Mesh:
    """Dual extraction with one vertex per **surface patch** per cell.

    This is Manifold Dual Contouring's rule (Schaefer & Ju 2007) without the
    QEF step: a cell that contains two sheets gets two vertices, and a face with
    four crossings keeps the two occupied corners apart.

    The result is a closed 2-manifold unless a face is crossed twice, i.e. the
    surface has to tunnel through a wall one cell thick -- see the module
    docstring for why that is the only failure mode and why a dual mesh cannot
    resolve it.  Voxel sets produced by :mod:`mesh_voxelgrid`, and smooth solid
    shapes in general, never contain such a face, so for them this mode *is*
    guaranteed manifold.  Noisy occupancy can, on roughly one face in three
    hundred; ``voxelgrid_to_mesh_manifold()`` is the checking wrapper.

    The price is the shape: like every isosurface method it chamfers convex
    corners by about half a cell, and unlike ``blocky`` it cannot represent a
    boundary that is itself pinched.  If you need the voxel set exactly, use
    ``blocky``.
    """
    return _dual(grid, split=True, colors=colors)


def _relax_surface_net(vertices, cells, quads, iterations, energy_tol):
    """Minimise edge energy with box constraints; no triangulation diagonals."""
    edges = np.stack((quads, np.roll(quads, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    src = np.concatenate((edges[:, 0], edges[:, 1]))
    dst = np.concatenate((edges[:, 1], edges[:, 0]))
    degree = np.bincount(src, minlength=len(vertices))
    low = cells.astype(float) - 0.5
    high = low + 1.0
    vertices = vertices.copy()
    parity = cells.sum(axis=1) % 2
    def energy():
        delta = vertices[edges[:, 0]] - vertices[edges[:, 1]]
        return float(np.sum(delta * delta))
    previous = energy()
    for _ in range(iterations):
        for side in (0, 1):
            selected = (parity == side) & (degree > 0)
            total = np.stack([
                np.bincount(src, weights=vertices[dst, axis], minlength=len(vertices))
                for axis in range(3)
            ], axis=1)
            mean = total[selected] / degree[selected, None]
            vertices[selected] = np.clip(mean, low[selected], high[selected])
        if energy_tol is not None:
            current = energy()
            if previous == 0 or abs(previous - current) <= energy_tol * previous:
                break
            previous = current
    return vertices


def _dual(grid: VoxelGrid, *, split: bool, colors: bool,
          iterations: int = 0, energy_tol: float | None = None) -> Mesh:
    """Shared body of ``surface_nets`` (``split=False``) and ``dual``.

    One quad per *sample-lattice edge* that changes sign, spanning the one
    vertex of each of the four cells around it.  With ``split=True`` a cell that
    holds several surface patches gives each patch its own vertex (``_NCOMP`` /
    ``_LABEL``), which is the only difference between the two modes.

    Vertices sit at the centroid of the crossings that belong to their patch,
    i.e. on the cell's faces -- the placement is Gibson's, and no QEF is solved
    because a binary field only carries axis-aligned normals.
    """
    if len(grid) == 0:
        raise InvalidData("cannot convert an empty voxel grid")

    field = _padded_field(grid)
    signs = field > _LEVEL
    ncell = np.asarray(signs.shape, dtype=np.int64) - 1

    # -- one 8-bit sign mask per cell --------------------------------------
    mask = np.zeros(ncell, dtype=np.uint8)
    for bit, (di, dj, dk) in enumerate(_CORNER_OFFSETS):
        mask |= signs[di:di + ncell[0], dj:dj + ncell[1], dk:dk + ncell[2]] \
            .astype(np.uint8) << np.uint8(bit)
    surface = (mask != 0) & (mask != 0xFF)

    cells = np.argwhere(surface)                    # row-major (i fastest-last)
    cell_key = linear_index(cells, tuple(ncell))
    order = np.argsort(cell_key, kind="stable")      # so searchsorted can probe it
    cells, cell_key = cells[order], cell_key[order]
    signs_here = mask[surface][order]
    if split:
        ncomp = _NCOMP[signs_here]
        label = _LABEL[signs_here]
    else:
        ncomp = np.ones(len(signs_here), dtype=np.uint8)
        label = np.zeros((len(signs_here), 12), dtype=np.uint8)

    base = np.cumsum(ncomp, dtype=np.int64) - ncomp
    n_vertices = int(ncomp.sum())

    quad_chunks, vid_chunks, point_chunks = [], [], []
    for axis in range(3):
        b, c = (axis + 1) % 3, (axis + 2) % 3
        sample = _crossings(signs, axis)
        if not len(sample):
            continue

        step = np.zeros((1, 3), dtype=np.int64)
        step[0, axis] = 1
        f0 = field[tuple(sample.T)]
        f1 = field[tuple((sample + step).T)]
        t = (_LEVEL - f0) / (f1 - f0)
        start = grid.origin + (sample - 0.5) * grid.pitch
        points = start + (t * grid.pitch)[:, None] * step

        # the four cells around the edge, in counter-clockwise order about +axis
        vids = []
        for pb, pc in ((0, 0), (1, 0), (1, 1), (0, 1)):
            corner = sample.copy()
            corner[:, b] -= pb
            corner[:, c] -= pc
            query = linear_index(corner, tuple(ncell))
            pos = np.clip(np.searchsorted(cell_key, query), 0, len(cell_key) - 1)
            if not np.array_equal(cell_key[pos], query):
                raise InvalidData("internal error: a crossing edge has no four cells")
            vids.append(base[pos] + label[pos, 4 * axis + 2 * pb + pc])

        quad = np.stack(vids, axis=1)
        # The corners are in counter-clockwise order about +axis.  If the low
        # sample is outside, "outside" is on the -axis side and the winding has
        # to be reversed so the normal still points away from the solid.
        flip = ~signs[tuple(sample.T)]
        quad[flip] = quad[flip][:, ::-1]

        quad_chunks.append(quad)
        point_chunks.append(np.repeat(points, 4, axis=0))
        vid_chunks.append(quad.reshape(-1))

    if not quad_chunks:
        raise InvalidData(
            "the grid has no surface to extract",
            hint="an occupancy grid always has one; this is a bug",
        )

    quad = np.concatenate(quad_chunks)
    vid = np.concatenate(vid_chunks)
    counts = np.bincount(vid, minlength=n_vertices)
    vertices = group_mean(np.concatenate(point_chunks), vid, counts)

    if iterations:
        local = (vertices - grid.origin) / grid.pitch
        local = _relax_surface_net(local, cells, quad, iterations, energy_tol)
        vertices = grid.origin + local * grid.pitch

    # split each quad along the shorter diagonal
    p0, p1, p2, p3 = (vertices[quad[:, i]] for i in range(4))
    use_02 = np.sum((p2 - p0) ** 2, axis=1) <= np.sum((p3 - p1) ** 2, axis=1)
    triangles = np.empty((len(quad), 2, 3), dtype=np.int32)
    triangles[use_02, 0] = quad[use_02][:, [0, 1, 2]]
    triangles[use_02, 1] = quad[use_02][:, [0, 2, 3]]
    triangles[~use_02, 0] = quad[~use_02][:, [1, 2, 3]]
    triangles[~use_02, 1] = quad[~use_02][:, [1, 3, 0]]

    vertex_colors = None
    if colors:
        # components are laid out cell-major, so each vertex knows its cell
        cell_of_vertex = np.repeat(np.arange(len(cells)), ncomp)
        palette = _cell_colors(cells, grid, _color_lookup(grid))
        if palette is not None:
            vertex_colors = palette[cell_of_vertex]

    return Mesh(vertices, triangles.reshape(-1, 3), vertex_colors=vertex_colors)


# ---------------------------------------------------------------------------
# 3. checked dual extraction and marching cubes
# ---------------------------------------------------------------------------
@register("voxelgrid", "mesh", "manifold", lossy=True)
def voxelgrid_to_mesh_manifold(grid: VoxelGrid, *, colors: bool = True) -> Mesh:
    """Extract with the dual construction, then *check* the result.

    Identical output to ``dual`` plus a verification pass, in NumPy only.  The
    check is the feature: the dual construction is manifold except when one
    face of the sample lattice is crossed twice -- a one-voxel-wide tunnel --
    and no indexed mesh can represent that, because it would need two edges
    between the same pair of vertices.  See the module docstring for the
    argument and for the exhaustive search behind it.

    On failure a :class:`~vil3dtrans.core.errors.ManifoldWarning` is emitted
    and the mesh is returned **unchanged**.  That is deliberate: dropping
    triangles or filling the offending voxels would silently change the
    geometry (and filling the diagonals of a noisy field cascades to a nearly
    solid volume).  If the warning appears, the input is what needs attention:
    the voxel set has a pinch the dual construction cannot express.

    Parameters
    ----------
    grid
        Sparse voxel grid; must be non-empty.
    colors
        Carry ``grid.colors`` over, with the same rules as ``dual``.

    Examples
    --------
    >>> mesh = convert(grid, "mesh", method="manifold")    # doctest: +SKIP
    """
    mesh = _dual(grid, split=True, colors=colors)
    if not mesh.is_manifold():
        warnings.warn(
            "dual extraction produced a mesh that is not a closed 2-manifold; "
            "the mesh is returned unchanged",
            ManifoldWarning,
            stacklevel=2,
        )
    return mesh


@register("voxelgrid", "mesh", "marching_cubes", lossy=True)
def voxelgrid_to_mesh_marching_cubes(
    grid: VoxelGrid,
    *,
    colors: bool = True,
) -> Mesh:
    """Extract with scikit-image's Lewiner marching cubes.

    Requires the ``mc`` extra.  On a *binary* field every ambiguous case of the
    256-entry table is degenerate (the saddle value equals the level), so
    Lewiner's topologically consistent resolution is the sensible default --
    but it is still not a manifold guarantee for binary data; measured on a
    random field it left an order of magnitude more doubled edges than
    ``dual``.  Use ``manifold`` when a closed 2-manifold must be certified.

    Colours are the mean of the occupied voxels around each output vertex.
    """
    if len(grid) == 0:
        raise InvalidData("cannot convert an empty voxel grid")

    measure = require("skimage.measure", hint='pip install "vil3dtrans[mc]"')
    field = _padded_field(grid)

    vertices, faces, _, _ = measure.marching_cubes(
        field,
        level=_LEVEL,
        spacing=(grid.pitch,) * 3,
        gradient_direction="descent",
        allow_degenerate=False,
        method="lewiner",
    )
    # padded index i sits at origin + (i - 0.5) * pitch
    vertices = vertices + (grid.origin - 0.5 * grid.pitch)
    # scikit-image's "descent" normals point into the solid for a 1-inside
    # field; flip once so the winding is outward like everywhere else here.
    faces = faces[:, ::-1]

    vertex_colors = None
    if colors:
        lookup = _color_lookup(grid)
        if lookup is not None:
            index = (vertices - grid.origin) / grid.pitch + 0.5
            cells = np.clip(np.floor(index).astype(np.int64), 0,
                            np.asarray(grid.shape, dtype=np.int64))
            vertex_colors = _cell_colors(cells, grid, lookup)

    return Mesh(vertices, faces.astype(np.int32), vertex_colors=vertex_colors)
