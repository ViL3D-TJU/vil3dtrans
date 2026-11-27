"""voxelgrid <-> pointcloud, both directions.

Run it with the source tree on PYTHONPATH:

    set PYTHONPATH=D:\\Projects\\vil3dtrans
    python examples\\02_pointcloud_voxelgrid.py
"""
import time
import warnings

import numpy as np

import vil3dtrans as v3d
from vil3dtrans import PointCloud, VoxelGrid, convert

# this script is about geometry, not about the loss bookkeeping
warnings.simplefilter("ignore", v3d.LossyConversionWarning)


# --- a point cloud with normals: a Fibonacci sphere ----------------------
def fibonacci_sphere(n=200_000, radius=1.0, seed=0):
    """Nearly uniform points on a sphere -- no mesh needed."""
    k = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * k / n)          # uniform in cos(theta)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * k      # golden angle
    dirs = np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)
    rng = np.random.default_rng(seed)
    r = radius * (1.0 + 0.01 * rng.standard_normal(n))   # a little thickness
    return PointCloud(r[:, None] * dirs, colors=(dirs + 1.0) / 2.0, normals=dirs)


pcd = fibonacci_sphere()
print("pointcloud   ", pcd)

# --- pointcloud -> voxelgrid ---------------------------------------------
t0 = time.perf_counter()
vox = convert(pcd, "voxelgrid", resolution=128)
print(f"-> voxelgrid {vox.shape} at pitch {vox.pitch:.5f}, {len(vox)} voxels "
      f"({time.perf_counter() - t0:.2f} s)")
print("   cells       ", len(vox), "of", int(np.prod(vox.shape)), "in the box")
print("   colours kept", vox.colors is not None, "| normals averaged",
      np.allclose(np.linalg.norm(vox.normals, axis=1), 1.0))

# --- voxelgrid -> pointcloud ---------------------------------------------
back = convert(vox, "pointcloud")               # normals="stored" by default
print("\n-> pointcloud", back)
print("   at cell centres:",
      np.allclose(back.xyz, vox.origin + (vox.coords + 0.5) * vox.pitch))
print("   normals match  :", np.allclose(back.normals, vox.normals))
# every stored normal still points away from the sphere: the mesh-less
# round trip keeps the orientation
radial = back.xyz / np.linalg.norm(back.xyz, axis=1, keepdims=True)
print("   dot(n, radial)  min", round(float(np.einsum("ij,ij->i", back.normals,
                                                      radial).min()), 3))

# --- the grid is the invariant of the pair -------------------------------
lo = vox.origin
hi = vox.origin + np.array(vox.shape) * vox.pitch
again = convert(back, "voxelgrid", pitch=vox.pitch, bounds=(lo, hi))
print("\nsame bounds + pitch -> identity:",
      set(map(tuple, again.coords)) == set(map(tuple, vox.coords)))

# --- options -------------------------------------------------------------
shell = convert(vox, "pointcloud", where="surface")
print("\nwhere='surface' keeps", len(shell), "of", len(vox), "cells")

jittered = convert(vox, "pointcloud", position="random", seed=1)
offset = np.abs(jittered.xyz - back.xyz).max()
print(f"position='random' moves points by at most {offset:.4f} "
      f"(half a cell is {vox.pitch / 2:.4f})")

# an occupied grid can hide its own orientation: a one-voxel wall has two
# sides, so 'exposed' normals cancel.  A solid does not have that problem.
solid = VoxelGrid.from_dense(np.ones((6, 6, 6), dtype=bool))
for kind, grid in (("solid", solid), ("shell", vox)):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)   # expected, and counted here
        pts = convert(grid, "pointcloud", where="surface", normals="exposed")
    zero = int((~np.any(pts.normals, axis=1)).sum())
    print(f"normals='exposed' on a {kind:5s}: {zero:6d} of {len(pts):6d} "
          f"cells have no defined normal")
