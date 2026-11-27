# vil3dtrans

Conversion between 3D representations.

```python
from vil3dtrans import convert

vox   = convert(mesh, "voxelgrid", pitch=0.02)   # mesh -> voxel
mesh2 = convert(vox,  "mesh", method="blocky")   # voxel -> mesh
pcd   = convert(mesh2, "pointcloud", n=100_000)  # mesh -> points
```

## Scope

Right now: **point cloud, voxel grid, mesh** and the six conversions between
them. Multi-view images, NeRF and 3D Gaussian splatting come later; they need a
renderer, so they will be added as separate optional layers rather than layered
on top of the core.

## Data model

Three small dataclasses holding plain NumPy arrays:

| type | fields |
|---|---|
| `PointCloud` | `xyz (N,3)`, `colors (N,3)?`, `normals (N,3)?` |
| `VoxelGrid` | `coords (M,3)`, `origin (3,)`, `pitch`, `shape (3,)`, `colors (M,3)?`, `normals (M,3)?` |
| `Mesh` | `vertices (V,3)`, `faces (F,3)`, `vertex_colors (V,3)?` |

Conventions, and only these:

* right-handed, **Z-up** world axes (the usual OBJ / CAD convention);
* units are whatever your data uses — the library never assumes metres;
* colours are `(N,3)`, `uint8` in `[0,255]` or `float` in `[0,1]`;
* mesh winding is counter-clockwise = outward normal.

Voxel indexing:

```
ijk    = floor((p - origin) / pitch)
center = origin + (ijk + 0.5) * pitch
```

## Conversion registry

Each edge is a plain function plus three facts: its name, whether it is lossy,
and whether it is the default for that edge. `convert()` warns on every lossy
step, so you always know what you gave up.

```python
from vil3dtrans import register

@register("mesh", "voxelgrid", "surface", lossy=True, default=True)
def mesh_to_voxel_surface(mesh, pitch):
    ...
```

## Install

```bash
pip install -e .               # core: numpy only
pip install -e ".[recon,mc]"   # + Poisson reconstruction and marching cubes
```

## Converters

| from | to | method | notes |
|---|---|---|---|
| `mesh` | `pointcloud` | `area` | area-weighted surface sampling |
| `mesh` | `voxelgrid` | `surface` | conservative shell voxelisation |
| `voxelgrid` | `pointcloud` | `cells` | one point per occupied cell |
| `pointcloud` | `voxelgrid` | `binning` | occupancy binning |
| `voxelgrid` | `mesh` | `blocky` | exact voxel boundary, per-cell faces (default) |
| `voxelgrid` | `mesh` | `surface_nets` | classic one-vertex-per-cell dual |
| `voxelgrid` | `mesh` | `dual` | one vertex per surface patch — the manifold one |
| `voxelgrid` | `mesh` | `manifold` | `dual` + explicit `is_manifold()` check |
| `voxelgrid` | `mesh` | `marching_cubes` | Lewiner MC (`mc` extra) |

**mesh → pointcloud.** Build the area CDF over the faces, draw `n` face
indices, then a square-root barycentric point inside each face (the square root
is what makes the samples uniform over the triangle instead of piling up at one
corner). `n` defaults to 100_000; pass `density=` to get
`round(density * area)` points instead. This is the same estimator as Open3D's
`sample_points_uniformly`.

**mesh → voxelgrid.** Each triangle is projected onto its dominant axis plane,
rasterised in 2D, and the exact depth interval of the triangle inside each cell
is filled (Schwarz & Seidel, *Fast Parallel Surface and Solid Voxelization on
GPUs*, SIGGRAPH Asia 2010). `mode="conservative"` (default) emits every voxel
whose box touches the mesh: no gaps, a closed shell, at most one voxel thicker.
`mode="thin"` keeps a single voxel per column and can lose triangles smaller
than a voxel. `mode="solid"` is not implemented yet.

What the guarantees mean in numbers: every emitted voxel centre is within
`sqrt(3)/2 * pitch` of the mesh, and every point of the mesh falls in an emitted
voxel. Both are checked in the tests (`tests/test_mesh_to_voxelgrid.py`).
Ballpark speed: 82k triangles at `resolution=256` takes ~2 s.

**voxelgrid → pointcloud.** One point per occupied cell, at
`origin + (ijk + 0.5) * pitch` — a read-off, not a sampling. `where="surface"`
keeps only cells with an empty face-neighbour, i.e. the shell of a solid grid.
`position="random"` jitters each point uniformly inside its own cell (seeded):
a lattice is structured noise that Poisson reconstruction reproduces as ripples,
jitter of at most half a cell is not. `normals=` is `"stored"` (pass through what
the grid carries — `mesh → voxelgrid` stores the mesh normals, which is the only
way to get correctly oriented normals for a thin shell), `"exposed"` (the exact
blocky-surface normal: the normalised sum of the cell's empty faces — exact for a
solid, zero in the middle of a one-voxel wall because its two sides cancel), or
`"none"`.

**pointcloud → voxelgrid.** `ijk = floor((p - origin) / pitch)`, flattened and
passed through `np.unique`: O(N log N), one voxel per occupied cell, colours and
normals averaged over the points that share it. The grid hugs the cloud unless
you pass `bounds=(lo, hi)`. That option is what makes the pair exact — with the
same `bounds` and `pitch`, `voxelgrid → pointcloud → voxelgrid` is the identity,
because a cell centre always falls back into its own cell
(`floor(ijk + 0.5) == ijk`). Checked in
`tests/test_pointcloud_to_voxelgrid.py`. 1M points at `resolution=256` takes
~0.35 s.

**voxelgrid → mesh.** Five modes, and the choice between them is about
faithfulness versus smoothness:

| method | geometry | closed | 2-manifold | needs |
|---|---|---|---|---|
| `blocky` (default) | *exact* voxel boundary, one quad per cell face | unless cells touch at an edge | no | — |
| `surface_nets` | smoothed, one vertex per cell | yes | no | — |
| `dual` | smoothed, one vertex per surface patch | yes | yes\* | — |
| `manifold` | same as `dual`, topology checked | yes | verified | — |
| `marching_cubes` | smoothed, Lewiner MC | yes | no | `mc` |

`blocky` is the only exact mode: it walks the six face-neighbours of every cell,
emits the exposed quads, and, when `merge=True`, merges coplanar ones into maximal rectangles with a
2D greedy sweep (longest run first, then the widest rectangle — Lysenko's
"Minecraft meshing"). `merge=False` gives one quad per cell face (30 quads for a
3×3 slab instead of 6), and `weld=False` gives every quad its own four vertices,
which keeps each face a single flat colour (MagicaVoxel style) at the price of
`is_watertight()` returning False. The merge is a simplification, not a
topology-preserving operation: a merged rectangle meets the neighbouring strips
along part of its edge only, so `merge=True` leaves T-junctions and the result
is not watertight by index (area and volume stay exact). Wound
counter-clockwise, so
`volume() == cells × pitch³` and `face_areas().sum()` is the exposed area,
exactly. It also cannot be manifold: two cells sharing only an edge put four
faces on one mesh edge, two sharing only a corner put two fans on one vertex —
the boundary point set is not a 2-manifold, so no triangle mesh can be.

The other modes sample the occupancy at **voxel centres**, padded with one layer
of zeros, and extract the level set at 0.5:

```
field[i, j, k] = 1 if cell (i-1, j-1, k-1) is occupied, else 0
sample position = origin + (i - 0.5) * pitch          # a crossing is at 0.5,
                                                      # i.e. on the cell boundary
```

So the isosurface sits exactly where the voxel boundary is, not half a cell
inside it. `surface_nets` is Gibson's constrained elastic surface net: one
vertex per surface cell at the centroid of its edge crossings, one quad per
lattice edge. `dual` is the same machine with Manifold Dual Contouring's rule
(Schaefer & Ju 2007) — a cell whose isosurface holds two sheets gets **two**
vertices, and a face with four crossings is resolved by pairing around the
*occupied* corners — which is what makes it the manifold one. `marching_cubes`
is `skimage.measure.marching_cubes(..., method="lewiner")`, i.e. the variant with
the topologically consistent case table.

\* **Where the manifold promise ends.** The dual construction has one edge per
(pair of cells, shared face), so its combinatorics give: every crossing edge
carries exactly two "same vertex, same face" links, that link graph is
2-regular, hence every vertex fan is a cycle and *vertices are always
manifold*; a face with two crossings is used by both of its quads, so every
*edge* is manifold too. The single exception is a face with **four** crossings
whose two arcs belong to the same patch on both sides: the surface has to
tunnel through a wall one voxel thick, and a dual mesh cannot put two edges
between the same two vertices. On one random 9×10×8 field at density 0.35 the
counts were `dual` 4, Lewiner MC 39, `surface_nets` 179: the absolute numbers
belong to the field, the ordering does not. Voxel sets from
`mesh → voxelgrid`, and smooth solid shapes in general (sphere, torus, box,
cylinder up to `resolution=48` in the tests), contain no such face, so there
`dual` *is* a closed 2-manifold. Exhaustive search over all 64 pairing rules
that are consistent across a shared face — the only freedom the construction
leaves — finds none that is manifold for every one of the 254 corner patterns,
so this residue cannot be designed away. `convert(grid, "mesh", method="manifold")` is
therefore the honest version of "I need a manifold": it runs `dual`, then
verifies with `Mesh.is_manifold()`, and emits `ManifoldWarning` if the input
defeated it instead of quietly returning a pinch.

`Mesh.is_watertight()` (every edge has two faces) and `Mesh.is_manifold()`
(every edge has two faces *and* every vertex fan is one cycle) are the two
checks; both are O(F log F) and about 1.6 s on a 750k-face mesh. Note that
`blocky` meshes of real voxelisations are often watertight-but-not-manifold or
neither: conservative voxelisation emits cells that touch only along an edge,
and the exact boundary of those really is pinched. That is the reason `dual`
exists, not a bug in `blocky`.

## Status

Five of the six conversions between point clouds, voxel grids and meshes are
implemented and tested (184 tests); `pointcloud → mesh` is the last one. The
plan there is an `occupancy` default — stamp a ball around every point, then run
`dual` on the grid, which needs nothing beyond NumPy — with Poisson
reconstruction as an explicit `method="poisson"` when `open3d` is installed.
After that: multi-view images, NeRF and Gaussian splatting, as separate optional
layers with a renderer.

## Reliability notes

`blocky` defaults to `merge=False`: adjacent cell faces share matching edges.
Explicit `merge=True` is a geometric simplification that can introduce T-junctions;
it preserves area and volume, but does not guarantee watertight indexed topology.
Integer RGB inputs in [0,255] are normalised to uint8 on construction.
Coordinates and normals must be finite, voxel coordinates unique, and indices
nonnegative integers fitting int32. Voxel transforms require positive uniform scale.
Surface-cell and exposed-normal queries use sparse neighbour lookup. Isosurface
extraction still requires a dense field proportional to the full grid shape.

### Checked manifold extraction

```python
mc = convert(grid, "mesh", method="marching_cubes")  # always Lewiner MC
checked = convert(grid, "mesh", method="manifold")  # dual + topology check

from vil3dtrans.converters.voxelgrid_mesh import voxelgrid_to_mesh_manifold
checked = voxelgrid_to_mesh_manifold(grid, colors=True)
```

The separate `manifold` method needs NumPy only. It emits `ManifoldWarning`
if the extracted mesh fails the closed 2-manifold check and returns that mesh
unchanged. It does not guarantee or repair manifold topology. The former
`manifold` boolean argument to `marching_cubes` has been removed.

### Mesh voxelisation memory

```python
vox = convert(mesh, "voxelgrid", resolution=320, batch_size=262_144)
```

`batch_size` is a hard limit on projected triangle/cell candidates processed
by each geometry batch, including when a single triangle spans several batches.
Batch outputs are reduced through a binary merge tree instead of repeatedly
merging into the entire accumulated result. Older runs are merged first to
preserve first-hit colour semantics; normal sums may differ by floating-point
roundoff. Vertex colours are normalised once per conversion.

This is not a total-memory cap: per-triangle metadata, pending merge runs and
the final occupied cells still require memory. Very small batches also incur
Python and NumPy call overhead. Previous memory/timing measurements predate
this merge-tree implementation and are not performance guarantees for it.

`Mesh.is_manifold()` checks closed topological manifold connectivity independent
of face winding. It does not check consistent orientation or self-intersections.
