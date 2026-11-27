"""voxelgrid -> mesh, all four modes side by side.

Run it with the source tree on PYTHONPATH:

    set PYTHONPATH=D:\\Projects\\vil3dtrans
    python examples\\03_voxel_to_mesh.py
"""
import time
import warnings

import numpy as np
import trimesh                          # only to build a shape; not a package dep

import vil3dtrans as v3d
from vil3dtrans import Mesh, VoxelGrid, convert

# this script is about geometry, not about the loss bookkeeping
warnings.simplefilter("ignore", v3d.LossyConversionWarning)

METHODS = ("blocky", "surface_nets", "dual", "marching_cubes")


def report(tag, grid, **kwargs):
    print(f"\n{tag}: {len(grid):,} voxels, pitch {grid.pitch:g}, "
          f"shape {tuple(int(n) for n in grid.shape)}")
    print(f"  {'method':15s} {'verts':>7s} {'tris':>7s} {'volume':>10s} "
          f"{'watertight':>11s} {'manifold':>9s} {'ms':>6s}")
    for name in METHODS:
        t0 = time.perf_counter()
        mesh = convert(grid, "mesh", method=name, **kwargs)
        ms = 1e3 * (time.perf_counter() - t0)
        print(f"  {name:15s} {mesh.n_vertices:7d} {mesh.n_faces:7d} "
              f"{mesh.volume():10.4f} {str(mesh.is_watertight()):>11s} "
              f"{str(mesh.is_manifold()):>9s} {ms:6.1f}")
    return mesh


# --- a solid box: the only case where blocky is exact --------------------
solid = VoxelGrid.from_dense(np.ones((6, 6, 6), dtype=bool), pitch=0.5)
report("solid 6x6x6 box (true volume 27)", solid)

# --- a voxelised sphere --------------------------------------------------
sphere = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
surface = convert(Mesh(np.asarray(sphere.vertices), np.asarray(sphere.faces)),
                  "voxelgrid", resolution=40)
report("voxelised sphere (a one-voxel-thick shell)", surface)

# --- a case that no dual mesh can resolve --------------------------------
# random occupancy, not a solid: the surface has to tunnel through a face
noisy = VoxelGrid.from_dense(np.random.default_rng(7).random((6, 6, 6)) < 0.3)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    checked = convert(noisy, "mesh", method="manifold")
print("\nnoisy occupancy, method=manifold:")
print("   is_manifold:", checked.is_manifold())
print("   warnings   :", [type(w.message).__name__ for w in caught])

# --- what the options cost / buy ----------------------------------------
slab = VoxelGrid.from_dense(np.ones((3, 3, 1), dtype=bool), pitch=0.5)
print("\nblocky options on a 3x3x1 slab:")
for merge, weld in ((True, True), (False, True), (True, False)):
    mesh = convert(slab, "mesh", method="blocky", merge=merge, weld=weld)
    print(f"   merge={str(merge):5s} weld={str(weld):5s} -> "
          f"{mesh.n_faces:3d} triangles, watertight {mesh.is_watertight()}")

# --- pitch is the resolution knob, and volume is the invariant -----------
for resolution in (16, 32, 64):
    grid = convert(Mesh(np.asarray(sphere.vertices), np.asarray(sphere.faces)),
                   "voxelgrid", resolution=resolution)
    dual = convert(grid, "mesh", method="dual")
    print(f"sphere res={resolution:3d}: {len(grid):7,} cells, pitch "
          f"{grid.pitch:.5f}, dual {dual.n_faces:7,} triangles, "
          f"volume {dual.volume():.4f}, manifold {dual.is_manifold()}")
