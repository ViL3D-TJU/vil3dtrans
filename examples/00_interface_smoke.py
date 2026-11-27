"""Smoke test for the data model and the dispatch.

Run it with the source tree on PYTHONPATH:

    set PYTHONPATH=D:\\Projects\\vil3dtrans
    python examples\\00_interface_smoke.py
"""
import numpy as np

import vil3dtrans as v3d
from vil3dtrans import Mesh, PointCloud, VoxelGrid, register


# --- mesh ---------------------------------------------------------------
v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
tet = Mesh(v, f)
print("mesh      ", tet)
print("watertight", tet.is_watertight(), "| faces", tet.n_faces,
      "| diagonal", round(tet.diagonal(), 3))
print("area      ", np.round(tet.face_areas(), 3))

# mirroring a mesh must flip the winding, otherwise every normal points inward
mirrored = tet.transform(np.diag([-1.0, 1.0, 1.0, 1.0]))
print("mirror ok ", np.allclose(mirrored.vertices[:, 0], -v[:, 0]),
      "| winding flipped", not np.array_equal(mirrored.faces, tet.faces))

# --- point cloud --------------------------------------------------------
pc = PointCloud(v, colors=np.random.rand(4, 3))
print("\npointcloud", pc)

# --- voxel grid ---------------------------------------------------------
vg = VoxelGrid(
    coords=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.int32),
    origin=(-0.5, -0.5, -0.5),
    pitch=0.1,
    shape=(8, 8, 8),
)
print("\nvoxelgrid ", vg)
print("centers   ", vg.centers[0])
print("surface   ", vg.is_surface(), "| dense", vg.to_dense().sum())

# --- registry + convert -------------------------------------------------
# A toy converter on an edge that already has a real one.  `default=False`
# keeps `convert(..., "voxelgrid")` on the real surface voxeliser, and
# `method="vertices"` selects this one.
@register("mesh", "voxelgrid", "vertices", lossy=True, default=False)
def mesh_to_voxel_vertices(mesh, pitch=1.0):
    """Toy converter: one voxel per vertex."""
    ijk = np.floor((mesh.vertices - mesh.vertices.min(0)) / pitch).astype(np.int32)
    coords = np.unique(ijk, axis=0)
    return VoxelGrid(coords, mesh.vertices.min(0), pitch, tuple(coords.max(0) + 1))


print("\n" + v3d.list_conversions())

import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    out = v3d.convert(tet, "voxelgrid", pitch=0.25)
print("\nconverted ", out)
print("vertices  ", v3d.convert(tet, "voxelgrid", pitch=0.25, method="vertices"))
print("warning   ", [type(w.message).__name__ for w in caught])
print("input untouched:", tet.kind == "mesh" and tet.n_vertices == 4)

try:
    v3d.convert(tet, "voxelgrid", pitch=0.25, strict=True)
except v3d.LossyConversionWarning as exc:
    print("strict    ", str(exc).splitlines()[0])

try:
    v3d.convert(tet, "mesh")
except v3d.UnsupportedConversion as exc:
    print("missing   ", str(exc).splitlines()[0])
