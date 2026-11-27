import numpy as np
import pytest
from vil3dtrans import PointCloud, VoxelGrid, Mesh, convert
from vil3dtrans.core.errors import InvalidData
from vil3dtrans.converters._common import snap


def test_rotation_preserves_normal_direction():
    m = np.eye(4)
    m[:2, :2] = [[0, -1], [1, 0]]
    p = PointCloud([[1, 0, 0]], normals=[[1, 0, 0]]).transform(m)
    np.testing.assert_allclose(p.xyz, p.normals)


def test_default_blocky_l_shape_is_closed():
    g = VoxelGrid([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0]*3, 1, (2, 2, 1))
    m = convert(g, "mesh")
    assert m.is_watertight() and m.is_manifold()
    assert m.volume() == pytest.approx(3)


@pytest.mark.parametrize("scale", [0, -1])
def test_invalid_scale_does_not_mutate(scale):
    g = VoxelGrid([[0, 0, 0]], [0]*3, 1, (1, 1, 1))
    m = np.eye(4)
    m[:3, :3] *= scale
    with pytest.raises(InvalidData):
        g.transform(m, inplace=True)
    assert g.pitch == 1


def test_integer_list_colors():
    p = PointCloud([[0, 0, 0]], colors=[[255, 0, 0]])
    np.testing.assert_allclose(convert(p, "voxelgrid", pitch=1).colors, [[1, 0, 0]])


@pytest.mark.parametrize("coords", [[[0.9, 0, 0]], [[2**32, 0, 0]], [[0, 0, 0], [0, 0, 0]]])
def test_bad_indices(coords):
    with pytest.raises(InvalidData):
        VoxelGrid(coords, [0]*3, 1, (1, 1, 1))


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_nonfinite(value):
    with pytest.raises(InvalidData):
        PointCloud([[value, 0, 0]])
    with pytest.raises(InvalidData):
        VoxelGrid([[0, 0, 0]], [0]*3, value, (1, 1, 1))


def test_large_index_fraction_is_preserved():
    assert snap(np.array([1e9 + .4]))[0] == 1e9 + .4


def test_sparse_surface_large_domain():
    g = VoxelGrid([[0, 0, 0], [999999, 999999, 999999]], [0]*3, 1, (1000000,)*3)
    assert g.is_surface().all()
    assert g.exposed_faces().all()


def test_out_of_bounds_mesh_cannot_wrap_into_grid():
    m = Mesh([[10, 0, 0], [10, 1, 0], [10, 0, 1]], [[0, 1, 2]])
    with pytest.raises(InvalidData, match="outside"):
        convert(m, "voxelgrid", pitch=1, bounds=([0, 0, 0], [2, 2, 2]))


def test_dark_uint8_mesh_colors_are_not_white():
    m = Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]],
             vertex_colors=np.ones((3, 3), dtype=np.uint8))
    g = convert(m, "voxelgrid", pitch=.5)
    np.testing.assert_allclose(g.colors, 1 / 255)


def test_small_mesh_sampling_has_unit_normals():
    m = Mesh([[0, 0, 0], [1e-7, 0, 0], [0, 1e-7, 0]], [[0, 1, 2]])
    for mode in ("face", "vertex"):
        p = convert(m, "pointcloud", n=10, normals=mode)
        np.testing.assert_allclose(p.normals, np.tile([0, 0, 1], (10, 1)))
        assert (p.xyz >= 0).all()
        assert (p.xyz.sum(axis=1) <= 1e-7).all()


@pytest.mark.parametrize("kwargs", [{"n": 1.9}, {"density": np.nan}, {"density": np.inf}])
def test_invalid_sample_parameters(kwargs):
    m = Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    with pytest.raises(InvalidData):
        convert(m, "pointcloud", **kwargs)


@pytest.mark.parametrize("bits", range(16))
def test_manifold_independent_of_face_winding(bits):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    for i in range(4):
        if bits & (1 << i):
            faces[i] = faces[i, ::-1]
    assert Mesh(vertices, faces).is_manifold()
    # Two tetrahedra sharing only vertex 0 remain non-manifold at that vertex.
    second = faces.copy()
    second[second > 0] += 3
    joined = Mesh(np.concatenate((vertices, -vertices[1:])), np.concatenate((faces, second)))
    assert joined.is_watertight()
    assert not joined.is_manifold()
