"""Tests for voxelgrid -> pointcloud."""

import numpy as np
import pytest

from vil3dtrans import PointCloud, VoxelGrid, convert
from vil3dtrans.converters.voxelgrid_pointcloud import voxelgrid_to_pointcloud


def filled_grid(n=3, pitch=0.5, origin=(0.0, 0.0, 0.0), colors=None, normals=None):
    """A completely filled n^3 grid, so the centre cell is truly interior."""
    coords = np.argwhere(np.ones((n, n, n), dtype=bool)).astype(np.int32)
    return VoxelGrid(coords, origin, pitch, (n, n, n), colors=colors, normals=normals)


def shell_grid(n=4, pitch=1.0):
    """A one-voxel-thick closed shell."""
    coords = np.argwhere(np.ones((n, n, n), dtype=bool)).astype(np.int32)
    keep = ((coords == 0) | (coords == n - 1)).any(axis=1)
    return VoxelGrid(coords[keep], (0.0, 0.0, 0.0), pitch, (n, n, n))


def cell_at(grid, ijk) -> np.ndarray:
    """Mask of the (single) cell with index ``ijk``."""
    return (grid.coords == np.asarray(ijk)).all(axis=1)


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def test_centres_follow_the_index_convention():
    grid = VoxelGrid(np.array([[0, 0, 0], [1, 2, 3]], np.int32),
                     (-1.0, -1.0, -1.0), 0.25, (8, 8, 8))
    pcd = voxelgrid_to_pointcloud(grid)
    assert np.allclose(pcd.xyz, grid.origin + (grid.coords + 0.5) * grid.pitch)
    assert np.allclose(pcd.xyz[0], [-0.875, -0.875, -0.875])
    assert np.allclose(pcd.xyz[1], [-0.625, -0.375, -0.125])


def test_one_point_per_occupied_cell():
    grid = filled_grid()
    pcd = voxelgrid_to_pointcloud(grid)
    assert isinstance(pcd, PointCloud)
    assert len(pcd) == len(grid) == 27


def test_surface_drops_the_interior():
    grid = filled_grid(3)
    pcd = voxelgrid_to_pointcloud(grid, where="surface")
    assert len(pcd) == 26                                    # 27 - the centre cell
    # the centre cell's centre is (0.75, 0.75, 0.75) and must not be emitted
    assert not np.all(pcd.xyz == 0.75, axis=1).any()


def test_surface_of_a_shell_keeps_every_cell():
    grid = shell_grid(4)
    assert len(voxelgrid_to_pointcloud(grid, where="surface")) == len(grid)


# --------------------------------------------------------------------------
# random placement
# --------------------------------------------------------------------------
def test_random_jitter_stays_inside_its_cell():
    grid = filled_grid(4, pitch=0.5)
    pcd = voxelgrid_to_pointcloud(grid, position="random", seed=1)
    offset = np.abs(pcd.xyz - grid.centers)
    assert (offset <= 0.25 + 1e-12).all()
    assert offset.max() > 0.05, "points should actually move"


def test_jitter_is_seeded():
    grid = filled_grid(4)
    a = voxelgrid_to_pointcloud(grid, position="random", seed=7)
    b = voxelgrid_to_pointcloud(grid, position="random", seed=7)
    c = voxelgrid_to_pointcloud(grid, position="random", seed=8)
    assert np.array_equal(a.xyz, b.xyz)
    assert not np.array_equal(a.xyz, c.xyz)


def test_jitter_is_centred():
    grid = filled_grid(10, pitch=1.0)
    pcd = voxelgrid_to_pointcloud(grid, position="random", seed=0)
    assert np.abs(pcd.xyz.mean(0) - grid.centers.mean(0)).max() < 0.05


# --------------------------------------------------------------------------
# normals
# --------------------------------------------------------------------------
def test_exposed_normals_are_exact_for_a_cube():
    grid = filled_grid(3)
    pcd = voxelgrid_to_pointcloud(grid, normals="exposed")

    assert np.allclose(pcd.normals[cell_at(grid, (0, 0, 0))],
                       np.ones(3) / -np.sqrt(3))
    assert np.allclose(pcd.normals[cell_at(grid, (0, 1, 1))], [-1.0, 0.0, 0.0])
    assert np.allclose(pcd.normals[cell_at(grid, (2, 2, 2))],
                       np.ones(3) / np.sqrt(3))
    # no exposed face -> no surface -> zero normal
    assert np.allclose(pcd.normals[cell_at(grid, (1, 1, 1))], 0.0)


def test_exposed_normals_are_unit_length_for_a_solid():
    pcd = voxelgrid_to_pointcloud(filled_grid(4), normals="exposed")
    lengths = np.linalg.norm(pcd.normals, axis=1)
    # the 2x2x2 interior block of a 4^3 solid has no exposed face
    assert np.allclose(np.sort(lengths)[-56:], 1.0)


def test_exposed_normals_cancel_on_a_thin_shell():
    """A one-voxel wall has two sides, so the middle of each face cancels."""
    grid = shell_grid(4)
    with pytest.warns(UserWarning, match="zero normal"):
        pcd = voxelgrid_to_pointcloud(grid, where="surface", normals="exposed")
    zero = ~np.any(pcd.normals, axis=1)
    assert int(zero.sum()) == 24          # 6 faces x the 2x2 middle of each
    # the corners still get the mean of their three exposed faces
    assert np.allclose(pcd.normals[cell_at(grid, (0, 0, 0))],
                       -np.ones(3) / np.sqrt(3))
    assert np.allclose(pcd.normals[cell_at(grid, (3, 3, 3))],
                       np.ones(3) / np.sqrt(3))


def test_exposed_normals_warn_about_interior_cells():
    with pytest.warns(UserWarning, match="zero normal"):
        voxelgrid_to_pointcloud(filled_grid(3), normals="exposed")


def test_stored_normals_are_passed_through():
    stored = np.tile([0.0, 0.0, 1.0], (27, 1))
    grid = filled_grid(normals=stored)
    pcd = voxelgrid_to_pointcloud(grid)
    assert np.allclose(pcd.normals, stored)


def test_missing_stored_normals_give_none():
    assert voxelgrid_to_pointcloud(filled_grid()).normals is None


def test_normals_none_drops_them():
    grid = filled_grid(normals=np.tile([0.0, 0.0, 1.0], (27, 1)))
    assert voxelgrid_to_pointcloud(grid, normals="none").normals is None


# --------------------------------------------------------------------------
# colors
# --------------------------------------------------------------------------
def test_colors_are_copied_with_their_dtype():
    colors = np.arange(27 * 3, dtype=np.uint8).reshape(27, 3)
    pcd = voxelgrid_to_pointcloud(filled_grid(colors=colors))
    assert pcd.colors.dtype == np.uint8
    assert np.array_equal(pcd.colors, colors)


# --------------------------------------------------------------------------
# errors, warnings, dispatch
# --------------------------------------------------------------------------
def test_empty_grid_raises():
    empty = VoxelGrid(np.zeros((0, 3), np.int32), (0, 0, 0), 1.0, (2, 2, 2))
    with pytest.raises(Exception, match="empty voxel grid"):
        voxelgrid_to_pointcloud(empty)


@pytest.mark.parametrize("kwargs, match", [
    ({"where": "solid"}, "where="),
    ({"position": "grid"}, "position="),
    ({"normals": "pca"}, "normals="),
])
def test_bad_options_raise(kwargs, match):
    with pytest.raises(Exception, match=match):
        voxelgrid_to_pointcloud(filled_grid(), **kwargs)


def test_convert_dispatches_and_warns():
    with pytest.warns(Warning, match="lossy"):
        pcd = convert(filled_grid(), "pointcloud")
    assert isinstance(pcd, PointCloud)


def test_input_is_not_modified():
    grid = filled_grid(colors=np.zeros((27, 3), np.float32),
                       normals=np.zeros((27, 3)))
    before_coords = grid.coords.copy()
    before_colors = grid.colors.copy()
    before_normals = grid.normals.copy()
    voxelgrid_to_pointcloud(grid, position="random", normals="exposed")
    assert np.array_equal(grid.coords, before_coords)
    assert np.array_equal(grid.colors, before_colors)
    assert np.array_equal(grid.normals, before_normals)
