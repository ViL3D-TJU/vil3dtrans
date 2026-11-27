"""Tests for pointcloud -> voxelgrid."""

import numpy as np
import pytest

from vil3dtrans import PointCloud, VoxelGrid, convert
from vil3dtrans.converters.pointcloud_voxelgrid import pointcloud_to_voxelgrid
from vil3dtrans.converters.voxelgrid_pointcloud import voxelgrid_to_pointcloud


# --------------------------------------------------------------------------
# binning
# --------------------------------------------------------------------------
def test_single_point_lands_in_cell_zero():
    pcd = PointCloud(np.array([[1.0, 2.0, 3.0]]))
    vox = pointcloud_to_voxelgrid(pcd, pitch=0.5)
    assert np.array_equal(vox.coords, [[0, 0, 0]])
    assert vox.shape == (1, 1, 1)
    assert np.allclose(vox.origin, [1.0, 2.0, 3.0])


def test_grid_is_derived_from_the_cloud_bounds():
    pcd = PointCloud(np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]))
    vox = pointcloud_to_voxelgrid(pcd, pitch=0.5)
    assert np.allclose(vox.origin, [0.0, 0.0, 0.0])
    assert vox.shape == (3, 5, 7)                       # ceil(extent / pitch) + 1
    assert np.allclose(vox.coords[0], [0, 0, 0])
    assert np.allclose(vox.coords[1], [2, 4, 6])


def test_resolution_uses_the_longest_axis():
    pcd = PointCloud(np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]))
    vox = pointcloud_to_voxelgrid(pcd, resolution=4)
    assert vox.pitch == pytest.approx(0.5)
    assert vox.shape == (5, 1, 1)


def test_duplicate_points_collapse():
    pcd = PointCloud(np.tile([[0.2, 0.2, 0.2]], (5, 1)))
    assert len(pointcloud_to_voxelgrid(pcd, pitch=0.5)) == 1


def test_points_on_a_cell_boundary_go_to_the_upper_cell():
    """Half-open cells: a point exactly on a boundary belongs to the upper one."""
    pcd = PointCloud(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    vox = pointcloud_to_voxelgrid(pcd, pitch=1.0)
    assert len(vox) == 2
    assert vox.coords[:, 0].tolist() == [0, 1]


def test_output_is_sorted_and_unique():
    rng = np.random.default_rng(0)
    pcd = PointCloud(rng.random((500, 3)))
    vox = pointcloud_to_voxelgrid(pcd, pitch=0.1)
    lin = (vox.coords[:, 0]
           + vox.shape[0] * (vox.coords[:, 1] + vox.shape[1] * vox.coords[:, 2]))
    assert np.all(np.diff(lin) > 0)


# --------------------------------------------------------------------------
# attributes
# --------------------------------------------------------------------------
def test_colours_are_averaged():
    pcd = PointCloud(
        np.array([[0.1, 0.1, 0.1], [0.9, 0.9, 0.9]]),
        colors=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
    )
    vox = pointcloud_to_voxelgrid(pcd, pitch=1.0)
    assert len(vox) == 1
    assert vox.colors.dtype == np.float32
    assert np.allclose(vox.colors, [[0.5, 0.5, 0.5]])


def test_uint8_colours_are_normalised():
    pcd = PointCloud(
        np.array([[0.1, 0.1, 0.1], [0.9, 0.9, 0.9]]),
        colors=np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8),
    )
    vox = pointcloud_to_voxelgrid(pcd, pitch=1.0)
    assert np.allclose(vox.colors, [[0.5, 0.5, 0.5]], atol=1e-6)


def test_normals_are_averaged_and_renormalised():
    pcd = PointCloud(
        np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]]),
        normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 3.0]]),
    )
    vox = pointcloud_to_voxelgrid(pcd, pitch=1.0)
    assert np.allclose(vox.normals, [[0.0, 0.0, 1.0]])


def test_opposite_normals_cancel():
    pcd = PointCloud(
        np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]]),
        normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]),
    )
    assert np.allclose(pointcloud_to_voxelgrid(pcd, pitch=1.0).normals, 0.0)


def test_no_colours_no_normals():
    vox = pointcloud_to_voxelgrid(PointCloud(np.zeros((2, 3))), pitch=1.0)
    assert vox.colors is None and vox.normals is None


# --------------------------------------------------------------------------
# the round trip
# --------------------------------------------------------------------------
def test_voxel_to_points_to_voxel_is_the_identity():
    rng = np.random.default_rng(3)
    coords = np.unique(rng.integers(0, 8, size=(300, 3)), axis=0).astype(np.int32)
    grid = VoxelGrid(coords, (0.3, -1.0, 2.0), 0.25, (8, 8, 8))

    pcd = voxelgrid_to_pointcloud(grid)
    lo = grid.origin
    hi = grid.origin + np.array(grid.shape) * grid.pitch
    back = pointcloud_to_voxelgrid(pcd, pitch=grid.pitch, bounds=(lo, hi))

    assert back.pitch == grid.pitch
    assert np.allclose(back.origin, grid.origin)
    assert set(map(tuple, back.coords)) == set(map(tuple, grid.coords))


# --------------------------------------------------------------------------
# bounds, errors, dispatch
# --------------------------------------------------------------------------
def test_out_of_bounds_points_are_dropped_with_a_warning():
    pcd = PointCloud(np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]))
    with pytest.warns(UserWarning, match="dropped"):
        vox = pointcloud_to_voxelgrid(pcd, pitch=1.0, bounds=((0, 0, 0), (1, 1, 1)))
    assert len(vox) == 1


def test_all_points_outside_bounds_is_an_error():
    pcd = PointCloud(np.array([[0.0, 0.0, 0.0]]))
    with pytest.raises(Exception, match="outside `bounds`"):
        pointcloud_to_voxelgrid(pcd, pitch=1.0, bounds=((10, 10, 10), (11, 11, 11)))


def test_non_finite_points_are_rejected():
    with pytest.raises(Exception, match="finite"):
        PointCloud(np.array([[np.nan, 0.0, 0.0]]))


def test_pad_adds_empty_margins():
    pcd = PointCloud(np.array([[0.0, 0.0, 0.0]]))
    plain = pointcloud_to_voxelgrid(pcd, pitch=1.0)
    padded = pointcloud_to_voxelgrid(pcd, pitch=1.0, pad=2)
    assert padded.shape == (5, 5, 5)
    assert np.array_equal(padded.coords - 2, plain.coords)
    assert np.allclose(padded.origin, -2.0)


def test_convert_dispatches_and_warns():
    pcd = PointCloud(np.zeros((4, 3)))
    with pytest.warns(Warning, match="lossy"):
        vox = convert(pcd, "voxelgrid", pitch=1.0)
    assert isinstance(vox, VoxelGrid)


def test_input_is_not_modified():
    xyz = np.array([[0.1, 0.1, 0.1], [0.9, 0.9, 0.9]])
    pcd = PointCloud(xyz.copy(), colors=np.zeros((2, 3)))
    before = pcd.xyz.copy()
    pointcloud_to_voxelgrid(pcd, pitch=1.0)
    assert np.array_equal(pcd.xyz, before)
