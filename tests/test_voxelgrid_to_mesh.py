"""Tests for voxelgrid -> mesh: blocky, surface_nets, dual, marching_cubes.

The recurring theme is that the three isosurface modes put their crossings on
the *voxel boundary planes* (see the module docstring of
``vil3dtrans.converters.voxelgrid_mesh``), which is what the coordinate
assertions below exploit.
"""

import warnings

import numpy as np
import pytest

from vil3dtrans import ManifoldWarning, Mesh, VoxelGrid, convert
from vil3dtrans.converters.voxelgrid_mesh import voxelgrid_to_mesh_blocky

ISOSURFACES = ("surface_nets", "dual", "marching_cubes")
METHODS = ("blocky",) + ISOSURFACES


def box_grid(n=3, pitch=1.0, origin=(0.0, 0.0, 0.0), **kwargs):
    """A completely filled ``n``-cube: a solid box with no surface ambiguity."""
    coords = np.argwhere(np.ones((n, n, n), dtype=bool)).astype(np.int32)
    return VoxelGrid(coords, origin, pitch, (n, n, n), **kwargs)


def occupancy_grid(occupied, shape, pitch=1.0, origin=(0.0, 0.0, 0.0), **kwargs):
    """Voxel grid from a list of indices, asserting they fit."""
    coords = np.asarray(occupied, dtype=np.int32).reshape(-1, 3)
    return VoxelGrid(coords, origin, pitch, shape, **kwargs)


def checkerboard_grid(pitch=1.0):
    """The 2x2x2 parity pattern: two sheets crossing one cell in both ways."""
    volume = np.zeros((2, 2, 2), dtype=bool)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                volume[i, j, k] = (i + j + k) % 2 == 0
    return VoxelGrid.from_dense(volume, pitch=pitch)


def sphere_pair(radius=1.0, resolution=32):
    """An icosphere and its conservative voxelisation."""
    trimesh = pytest.importorskip("trimesh")
    source = trimesh.creation.icosphere(subdivisions=4, radius=radius)
    mesh = Mesh(np.asarray(source.vertices), np.asarray(source.faces))
    return mesh, convert(mesh, "voxelgrid", resolution=resolution)


# --------------------------------------------------------------------------
# blocky: the exact voxel boundary
# --------------------------------------------------------------------------
def test_blocky_single_voxel_is_the_unit_cube():
    grid = box_grid(1, pitch=0.5, origin=(2.0, -1.0, 3.0))
    mesh = convert(grid, "mesh", method="blocky")

    assert mesh.n_vertices == 8 and mesh.n_faces == 12
    # the eight lattice corners of the one cell
    corners = np.argwhere(np.ones((2, 2, 2), dtype=bool)) * 0.5 \
        + np.array([2.0, -1.0, 3.0])
    assert np.allclose(np.unique(np.round(mesh.vertices, 9), axis=0),
                       np.unique(np.round(corners, 9), axis=0))
    assert mesh.volume() == pytest.approx(0.125)
    assert mesh.signed_volume() > 0
    assert mesh.face_areas().sum() == pytest.approx(6 * 0.25)
    assert mesh.is_watertight() and mesh.is_manifold()


def test_blocky_volume_and_area_are_exact():
    grid = box_grid(4, pitch=0.25, origin=(-1.0, 0.0, 0.5))
    mesh = convert(grid, "mesh", method="blocky")
    assert mesh.volume() == pytest.approx((4 * 0.25) ** 3)
    assert mesh.face_areas().sum() == pytest.approx(6 * (4 * 0.25) ** 2)


def test_blocky_merges_coplanar_faces():
    # a 3x3x1 slab: six rectangles, i.e. 12 triangles, when merging
    coords = [(i, j, 0) for i in range(3) for j in range(3)]
    grid = occupancy_grid(coords, (3, 3, 1), pitch=0.5)
    merged = convert(grid, "mesh", method="blocky", merge=True)
    assert merged.n_vertices == 8 and merged.n_faces == 12
    assert merged.face_areas().sum() == pytest.approx(7.5)   # 2*1.5^2 + 4*0.75
    assert merged.volume() == pytest.approx(1.125)


def test_blocky_merge_false_emits_one_quad_per_face():
    coords = [(i, j, 0) for i in range(3) for j in range(3)]
    grid = occupancy_grid(coords, (3, 3, 1), pitch=0.5)
    mesh = convert(grid, "mesh", method="blocky", merge=False)
    # 9 top + 9 bottom + 4 sides of 3 = 30 quads
    assert mesh.n_faces == 60
    assert mesh.face_areas().sum() == pytest.approx(7.5)
    assert mesh.volume() == pytest.approx(1.125)
    assert mesh.is_watertight() and mesh.is_manifold()


def test_blocky_merge_trades_watertightness_for_size():
    """Merging is a geometric simplification: an L-shaped patch needs two
    rectangles, and their shared edge is split on one side only (a T-junction),
    so the merged mesh is no longer watertight by index."""
    occupied = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    grid = occupancy_grid(occupied, (2, 2, 1), pitch=1.0)
    merged = convert(grid, "mesh", method="blocky", merge=True)
    single = convert(grid, "mesh", method="blocky", merge=False)
    assert merged.n_faces < single.n_faces
    assert single.is_watertight() and single.is_manifold()
    assert not merged.is_watertight()
    # the geometry stays exact even though the indexing does not
    assert merged.volume() == pytest.approx(3.0)
    assert merged.face_areas().sum() == pytest.approx(single.face_areas().sum())


def test_blocky_weld_false_keeps_faces_independent():
    grid = box_grid(1)
    mesh = convert(grid, "mesh", method="blocky", weld=False)
    assert mesh.n_vertices == 24 and mesh.n_faces == 12
    assert mesh.volume() == pytest.approx(1.0)
    assert mesh.face_areas().sum() == pytest.approx(6.0)
    # 4 unique vertices per (triangulated) quad, so nothing is shared
    assert not mesh.is_watertight()
    assert mesh.vertex_colors is None


def test_blocky_welded_is_watertight():
    for n in (1, 2, 5):
        mesh = convert(box_grid(n), "mesh", method="blocky")
        assert mesh.is_watertight() and mesh.is_manifold()
        assert mesh.volume() == pytest.approx(n ** 3)


@pytest.mark.parametrize("contact, shape, watertight", [
    ("edge", (2, 2, 1), False),      # four faces on the shared edge
    ("corner", (2, 2, 2), True),     # one bowtie vertex
])
def test_blocky_cannot_be_manifold_for_a_pinched_voxel_set(contact, shape, watertight):
    coords = [(0, 0, 0), (1, 1, 0)] if contact == "edge" else [(0, 0, 0), (1, 1, 1)]
    mesh = convert(occupancy_grid(coords, shape), "mesh", method="blocky")
    assert mesh.is_watertight() is watertight
    assert not mesh.is_manifold()     # the boundary itself is not a 2-manifold


# --------------------------------------------------------------------------
# isosurfaces: closure, orientation, coordinate frame
# --------------------------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_every_method_closes_a_solid_box_with_outward_winding(method):
    grid = box_grid(3, pitch=0.5, origin=(1.0, 2.0, -1.0))
    mesh = convert(grid, "mesh", method=method)
    assert mesh.is_watertight()
    assert mesh.is_manifold()
    assert mesh.signed_volume() > 0
    assert mesh.volume() == pytest.approx(mesh.signed_volume())
    # inside the box and strictly inside the padded field
    assert np.all(mesh.vertices >= np.array([1.0, 2.0, -1.0]) - 1e-9)
    assert np.all(mesh.vertices <= np.array([2.5, 3.5, 0.5]) + 1e-9)


@pytest.mark.parametrize("method", ISOSURFACES)
def test_isosurfaces_inset_the_single_voxel(method):
    grid = box_grid(1)
    mesh = convert(grid, "mesh", method=method)
    assert mesh.volume() < 1.0                  # chamfered, never inflated
    assert np.all(mesh.vertices >= 0.0) and np.all(mesh.vertices <= 1.0)
    assert mesh.face_areas().sum() < 6.0


def test_single_voxel_volumes_are_the_known_insets():
    grid = box_grid(1)
    assert convert(grid, "mesh", method="dual").volume() == pytest.approx(1 / 27)
    assert convert(grid, "mesh", method="surface_nets").volume() == pytest.approx(1 / 27)
    assert convert(grid, "mesh", method="marching_cubes").volume() == pytest.approx(1 / 6)


@pytest.mark.parametrize("n", [2, 3, 4, 6])
def test_dual_volume_of_a_solid_cube_is_exact(n):
    """(n-1)^2 (n+2): the cube with every edge chamfered, exactly."""
    mesh = convert(box_grid(n), "mesh", method="dual")
    assert mesh.volume() == pytest.approx((n - 1) ** 2 * (n + 2))
    assert mesh.is_watertight() and mesh.is_manifold()


def test_dual_equals_surface_nets_when_no_cell_splits():
    grid = box_grid(4)
    for a, b in (("dual", "surface_nets"),):
        left = convert(grid, "mesh", method=a)
        right = convert(grid, "mesh", method=b)
        assert np.array_equal(left.vertices, right.vertices)
        assert np.array_equal(left.faces, right.faces)


@pytest.mark.parametrize("method", METHODS)
def test_pitch_scales_the_mesh(method):
    small = convert(box_grid(3, pitch=0.5), "mesh", method=method)
    large = convert(box_grid(3, pitch=1.0), "mesh", method=method)
    assert large.volume() == pytest.approx(8 * small.volume())
    assert large.face_areas().sum() == pytest.approx(4 * small.face_areas().sum())
    assert np.allclose(large.vertices, 2 * small.vertices)


@pytest.mark.parametrize("method", METHODS)
def test_empty_grid_raises(method):
    empty = VoxelGrid(np.zeros((0, 3), np.int32), (0.0, 0.0, 0.0), 1.0, (3, 3, 3))
    with pytest.raises(Exception) as excinfo:
        convert(empty, "mesh", method=method)
    assert type(excinfo.value).__name__ == "InvalidData"


@pytest.mark.parametrize("method", METHODS)
def test_input_is_not_modified(method):
    grid = box_grid(3, pitch=0.5, colors=np.full((27, 3), 128, np.uint8))
    coords = grid.coords.copy()
    colors = grid.colors.copy()
    convert(grid, "mesh", method=method)
    assert np.array_equal(grid.coords, coords)
    assert np.array_equal(grid.colors, colors)


# --------------------------------------------------------------------------
# manifoldness: what each mode promises, and where the promise ends
# --------------------------------------------------------------------------
@pytest.mark.parametrize("method", ISOSURFACES)
def test_voxelised_sphere_is_closed(method):
    _, grid = sphere_pair(resolution=24)
    mesh = convert(grid, "mesh", method=method)
    assert mesh.is_watertight()
    assert mesh.is_manifold()
    assert mesh.signed_volume() > 0


def test_blocky_volume_is_the_voxel_count_even_when_pinched():
    """The *exact* boundary is often pinched, so it is not always watertight."""
    _, grid = sphere_pair(resolution=24)
    mesh = convert(grid, "mesh", method="blocky")
    assert mesh.volume() == pytest.approx(len(grid) * grid.pitch ** 3)
    # This sphere is manifold with conforming, unmerged cell faces.
    assert mesh.is_manifold()
    assert convert(grid, "mesh", method="dual").is_watertight()


def test_checkerboard_cell_splits_in_dual_but_not_in_surface_nets():
    grid = checkerboard_grid()          # two sheets crossing one cell both ways
    dual = convert(grid, "mesh", method="dual")
    nets = convert(grid, "mesh", method="surface_nets")

    assert dual.n_faces == 48
    assert dual.is_watertight() and dual.is_manifold()

    assert nets.n_faces == 48
    assert not nets.is_watertight()     # welded sheets: some edge has 4 triangles
    assert not nets.is_manifold()


def test_corner_contact_is_manifold_after_splitting():
    grid = occupancy_grid([(0, 0, 0), (1, 1, 1)], (2, 2, 2))
    for method in ("dual", "surface_nets", "marching_cubes"):
        mesh = convert(grid, "mesh", method=method)
        assert mesh.is_watertight(), method
    assert convert(grid, "mesh", method="dual").is_manifold()


def test_manifold_method_uses_the_dual_construction():
    grid = box_grid(3, pitch=0.5)
    checked = convert(grid, "mesh", method="manifold")
    plain = convert(grid, "mesh", method="dual")
    assert np.array_equal(checked.vertices, plain.vertices)
    assert np.array_equal(checked.faces, plain.faces)
    assert checked.is_manifold()


def test_manifold_method_warns_when_a_face_is_crossed_twice():
    # a small noisy occupancy whose isosurface must tunnel through one face
    rng = np.random.default_rng(7)
    noisy = VoxelGrid.from_dense(rng.random((6, 6, 6)) < 0.3, pitch=1.0)
    with pytest.warns(ManifoldWarning):
        mesh = convert(noisy, "mesh", method="manifold")
    # the warning is accurate: the returned mesh really is not a 2-manifold
    assert not mesh.is_manifold()
    assert not mesh.is_watertight()


def test_manifold_method_is_quiet_on_realistic_input():
    _, grid = sphere_pair(resolution=24)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ManifoldWarning)
        mesh = convert(grid, "mesh", method="manifold")
    assert mesh.is_manifold()


# --------------------------------------------------------------------------
# accuracy against the source surface (optional backend)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_surface_hugs_the_voxel_boundary(method):
    """Extracted vertices stay within about one cell of the source sphere."""
    open3d = pytest.importorskip("open3d")
    source, grid = sphere_pair(resolution=32)
    mesh = convert(grid, "mesh", method=method)

    scene = open3d.t.geometry.RaycastingScene()
    scene.add_triangles(open3d.t.geometry.TriangleMesh(
        open3d.core.Tensor(np.asarray(source.vertices, np.float32)),
        open3d.core.Tensor(np.asarray(source.faces, np.int32)),
    ))
    distance = scene.compute_distance(
        open3d.core.Tensor(np.asarray(mesh.vertices, np.float32))).numpy()
    assert distance.max() < 2.0 * grid.pitch


# --------------------------------------------------------------------------
# colours
# --------------------------------------------------------------------------
def colored_grid():
    return occupancy_grid([(0, 0, 0), (1, 0, 0)], (2, 1, 1),
                          colors=np.array([[255, 0, 0], [0, 0, 255]], np.uint8))


@pytest.mark.parametrize("method", METHODS)
def test_colours_are_transferred_and_normalised(method):
    mesh = convert(colored_grid(), "mesh", method=method)
    assert mesh.vertex_colors is not None
    assert mesh.vertex_colors.shape == (mesh.n_vertices, 3)
    assert mesh.vertex_colors.min() >= 0.0 and mesh.vertex_colors.max() <= 1.0
    # both source colours appear (the seam may be a blend of them)
    red, blue = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    assert any(np.allclose(c, red) for c in mesh.vertex_colors)
    assert any(np.allclose(c, blue) for c in mesh.vertex_colors)


def test_blocky_vertex_colours_blend_at_the_seam():
    welded = convert(colored_grid(), "mesh", method="blocky")
    split = convert(colored_grid(), "mesh", method="blocky", weld=False)
    blend = [0.5, 0.0, 0.5]
    assert np.isclose(welded.vertex_colors, blend).all(axis=1).any()
    assert not np.isclose(split.vertex_colors, blend).all(axis=1).any()


@pytest.mark.parametrize("method", METHODS)
def test_colors_false_drops_them(method):
    mesh = convert(colored_grid(), "mesh", method=method, colors=False)
    assert mesh.vertex_colors is None


# --------------------------------------------------------------------------
# determinism and idempotence of the defaults
# --------------------------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_repeated_calls_are_identical(method):
    grid = occupancy_grid([(0, 0, 0), (1, 1, 0), (2, 0, 1), (0, 2, 2)],
                          (3, 3, 3), colors=np.full((4, 3), 200, np.uint8))
    first = convert(grid, "mesh", method=method)
    second = convert(grid, "mesh", method=method)
    assert np.array_equal(first.vertices, second.vertices)
    assert np.array_equal(first.faces, second.faces)
    assert np.array_equal(first.vertex_colors, second.vertex_colors)


def test_registry_names_all_four_methods():
    from vil3dtrans import list_conversions
    table = list_conversions()
    for name in ("blocky", "surface_nets", "dual", "marching_cubes"):
        assert name in table


def test_blocky_matches_the_voxel_count():
    """Blocks -> mesh -> occupied volume: exact, unlike every isosurface."""
    coords = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 2, 2)]
    grid = occupancy_grid(coords, (3, 3, 3), pitch=0.5)
    mesh = voxelgrid_to_mesh_blocky(grid)
    assert mesh.volume() == pytest.approx(len(coords) * 0.5 ** 3)


@pytest.mark.parametrize("flag", [True, False])
def test_marching_cubes_rejects_removed_manifold_argument(flag):
    with pytest.raises(TypeError, match="manifold"):
        convert(box_grid(1), "mesh", method="marching_cubes", manifold=flag)


def test_manifold_function_matches_registered_method():
    from vil3dtrans.converters.voxelgrid_mesh import voxelgrid_to_mesh_manifold
    grid = box_grid(2)
    direct = voxelgrid_to_mesh_manifold(grid, colors=False)
    registered = convert(grid, "mesh", method="manifold", colors=False)
    np.testing.assert_array_equal(direct.vertices, registered.vertices)
    np.testing.assert_array_equal(direct.faces, registered.faces)
    assert direct.vertex_colors is None
