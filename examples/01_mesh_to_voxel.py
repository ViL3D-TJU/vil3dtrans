"""mesh -> voxelgrid, with numerical checks instead of eyeballing.

Run it with the source tree on PYTHONPATH:

    set PYTHONPATH=D:\\Projects\\vil3dtrans
    python examples\\01_mesh_to_voxel.py

The mesh is built here (octahedron + subdivision), so the example needs nothing
but NumPy; in real code you would load an OBJ/PLY instead.
"""
import numpy as np

import vil3dtrans as v3d
from vil3dtrans import Mesh


def octasphere(radius=1.0, subdiv=3, center=(0.0, 0.0, 0.0)) -> Mesh:
    """A sphere mesh: subdivide an octahedron and push midpoints to the sphere."""
    v = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0],
                  [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    f = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
                  [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], dtype=np.int32)

    for _ in range(subdiv):
        edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        mid = v[edges[:, 0]] + v[edges[:, 1]]
        mid /= np.linalg.norm(mid, axis=1, keepdims=True)
        first_mid = len(v)
        v = np.vstack([v, mid])
        lookup = {tuple(e): first_mid + i for i, e in enumerate(edges)}

        ab = np.array([lookup[tuple(sorted((a, b)))] for a, b in f[:, [0, 1]]])
        bc = np.array([lookup[tuple(sorted((b, c)))] for b, c in f[:, [1, 2]]])
        ca = np.array([lookup[tuple(sorted((c, a)))] for c, a in f[:, [2, 0]]])
        f = np.vstack([np.column_stack([f[:, 0], ab, ca]),
                       np.column_stack([ab, f[:, 1], bc]),
                       np.column_stack([ca, bc, f[:, 2]]),
                       np.column_stack([ab, bc, ca])]).astype(np.int32)

    v = v * radius + np.asarray(center, dtype=np.float64)
    # colour by height, so the interpolation can be checked afterwards
    height = (v[:, 2] - v[:, 2].min()) / np.ptp(v[:, 2])
    colors = np.column_stack([height, 1.0 - height, np.full_like(height, 0.2)])
    return Mesh(v, f, vertex_colors=colors)


print("=== build ===")
radius = 0.5
sphere = octasphere(radius=radius, subdiv=4)
print(f"mesh      {sphere.n_faces} faces, {sphere.n_vertices} vertices, "
      f"watertight={sphere.is_watertight()}")

print("\n=== voxelise ===")
vox = v3d.convert(sphere, "voxelgrid", resolution=64)      # warns: lossy
h = vox.pitch
print(f"grid      shape={vox.shape} pitch={h:.5f} origin={np.round(vox.origin, 3)}")
print(f"voxels    {len(vox)}  ({100 * len(vox) / np.prod(vox.shape):.1f}% of the grid)")

# A voxel is emitted only if its box touches the mesh, so its centre is at most
# half a cell diagonal (sqrt(3)/2 * h = 0.87 h) away from the mesh.  Measure
# against the mesh, not the ideal sphere: a tessellated sphere sits a little
# inside it, by the sagitta of its largest face.
tri = sphere.vertices[sphere.faces]
normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
r_in = (np.abs(np.einsum("ij,ij->i", normal, tri[:, 0]))
        / np.linalg.norm(normal, axis=1)).min()
radial_error = np.abs(np.linalg.norm(vox.centers, axis=1) - radius)
bound = np.sqrt(3) / 2 * h + (radius - r_in)
print(f"accuracy  max radial error {radial_error.max():.4f} = "
      f"{radial_error.max() / h:.2f} voxel")
print(f"          bound {bound / h:.2f} voxel = 0.87 half-diagonal "
      f"+ {(radius - r_in) / h:.2f} tessellation")

# The shell must be closed: flood-fill the empty cells from the border and
# check that the fill never reaches the inside.
free = ~vox.to_dense().astype(bool)
reach = np.zeros_like(free)
reach[0, 0, 0] = True
while True:
    grown = reach.copy()
    grown[1:] |= reach[:-1]
    grown[:-1] |= reach[1:]
    grown[:, 1:] |= reach[:, :-1]
    grown[:, :-1] |= reach[:, 1:]
    grown[:, :, 1:] |= reach[:, :, :-1]
    grown[:, :, :-1] |= reach[:, :, 1:]
    grown &= free
    if np.array_equal(grown, reach):
        break
    reach = grown
cavity = free & ~reach
print(f"closed    {cavity.sum()} sealed interior cells "
      f"-> volume {cavity.sum() * h ** 3:.4f} "
      f"(ideal sphere {4 / 3 * np.pi * radius ** 3:.4f}, minus one shell layer)")
print(f"buried    {(~vox.is_surface()).sum()} of {len(vox)} voxels "
      f"(the shell is 1-2 cells thick, so a few cells sit inside it)")

print("\n=== modes ===")
for mode in ("conservative", "thin"):
    n = len(v3d.convert(sphere, "voxelgrid", resolution=64, mode=mode))
    print(f"{mode:<13} {n:6d} voxels")

print("\n=== colours ===")
height = (vox.centers[:, 2] - vox.centers[:, 2].min()) / np.ptp(vox.centers[:, 2])
r = np.corrcoef(vox.colors[:, 0], height)[0, 1]
print(f"red vs height: r={r:.3f}  (interpolated from the vertex colours)")
print(f"range         {vox.colors.min(0).round(2)} .. {vox.colors.max(0).round(2)}")

print("\n=== determinism ===")
again = v3d.convert(sphere, "voxelgrid", resolution=64)
print(f"same voxels   {np.array_equal(vox.coords, again.coords)}")
