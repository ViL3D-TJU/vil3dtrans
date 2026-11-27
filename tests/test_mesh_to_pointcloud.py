"""Tests for mesh -> pointcloud.

Two kinds of checks:

* exact checks -- every point is on the surface, attributes agree with the
  geometry, the same seed gives the same cloud;
* distribution checks -- the sampler really is uniform by area.  A sampler can
  be "obviously right" and still be subtly biased, so these matter more than
  the shape assertions.
"""

import numpy as np
import pytest

from vil3dtrans import Mesh, PointCloud, convert
from vil3dtrans.converters.mesh_pointcloud import mesh_to_pointcloud


def triangle(a=(0, 0, 0), b=(1, 0, 0), c=(0, 1, 0), colors=None) -> Mesh:
    verts = np.array([a, b, c], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    return Mesh(verts, faces, vertex_colors=colors)


# --------------------------------------------------------------------------
# shape / dtype
# --------------------------------------------------------------------------
def test_returns_requested_count():
    pcd = mesh_to_pointcloud(triangle(), n=1234)
    assert isinstance(pcd, PointCloud)
    assert len(pcd) == 1234
    assert pcd.xyz.shape == (1234, 3)
    assert pcd.xyz.dtype == np.float64


def test_density_sets_the_count():
    # triangle area = 0.5, so 1000 points per unit area == 500 points
    pcd = mesh_to_pointcloud(triangle(), density=1000.0)
    assert len(pcd) == 500


def test_default_count_when_nothing_is_given():
    assert len(mesh_to_pointcloud(triangle())) == 100_000


def test_n_and_density_are_mutually_exclusive():
    with pytest.raises(Exception, match="either n or density"):
        mesh_to_pointcloud(triangle(), n=10, density=1.0)


def test_unknown_sampling_name_rejected():
    with pytest.raises(Exception, match="sampling="):
        mesh_to_pointcloud(triangle(), n=10, sampling="poisson")


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def test_all_points_lie_on_the_surface():
    pcd = mesh_to_pointcloud(triangle(), n=5000)
    assert np.allclose(pcd.xyz[:, 2], 0.0, atol=1e-12)          # z == 0 plane
    assert (pcd.xyz[:, :2] >= 0).all()
    assert (pcd.xyz.sum(1) <= 1.0 + 1e-12).all()                # inside the hypotenuse


def test_points_are_inside_a_tilted_triangle():
    m = triangle((0.1, 0.2, 0.3), (1.1, 0.2, 0.3), (0.1, 1.2, 0.9))
    pcd = mesh_to_pointcloud(m, n=2000)
    n = np.cross(m.vertices[1] - m.vertices[0], m.vertices[2] - m.vertices[0])
    n /= np.linalg.norm(n)
    dist = (pcd.xyz - m.vertices[0]) @ n
    assert np.allclose(dist, 0.0, atol=1e-12)


# --------------------------------------------------------------------------
# distribution: uniform inside a triangle
# --------------------------------------------------------------------------
def test_uniform_inside_triangle():
    """For the unit right triangle: E=[1/3,1/3], Var=1/18, Cov=-1/36."""
    pcd = mesh_to_pointcloud(triangle(), n=200_000, seed=0)
    xy = pcd.xyz[:, :2]

    assert np.allclose(xy.mean(0), [1 / 3, 1 / 3], atol=4e-3)
    assert np.allclose(xy.var(0), [1 / 18, 1 / 18], atol=4e-3)
    cov = np.cov(xy[:, 0], xy[:, 1])[0, 1]
    assert abs(cov - (-1 / 36)) < 4e-3


def test_area_weighting_between_triangles():
    """A 3:1 area ratio must give a 3:1 point ratio."""
    verts = np.array([
        [0, 0, 0], [3, 0, 0], [0, 2, 0],        # triangle A, area 3, near x=0
        [10, 0, 0], [12, 0, 0], [10, 1, 0],     # triangle B, area 1, near x=10
    ], dtype=float)
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    pcd = mesh_to_pointcloud(Mesh(verts, faces), n=200_000, seed=0)

    fraction_a = (pcd.xyz[:, 0] < 5).mean()
    assert abs(fraction_a - 0.75) < 0.01


def test_degenerate_triangle_gets_no_points():
    verts = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0],        # valid
        [100, 0, 0], [101, 0, 0], [102, 0, 0],  # collinear -> area 0
    ], dtype=float)
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    pcd = mesh_to_pointcloud(Mesh(verts, faces), n=2000, seed=0)
    assert pcd.xyz[:, 0].max() < 5


# --------------------------------------------------------------------------
# attributes
# --------------------------------------------------------------------------
def test_color_matches_geometry():
    """RGB = (w0, w1, w2) must match the barycentric coordinates from xyz."""
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    pcd = mesh_to_pointcloud(triangle(colors=colors), n=1000, seed=0)

    x, y = pcd.xyz[:, 0], pcd.xyz[:, 1]
    expected = np.stack([1 - x - y, x, y], axis=1)
    assert np.allclose(pcd.colors, expected, atol=1e-5)


def test_uint8_colors_stay_uint8():
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
    pcd = mesh_to_pointcloud(triangle(colors=colors), n=500, seed=0)
    assert pcd.colors.dtype == np.uint8
    assert pcd.colors.min() >= 0 and pcd.colors.max() <= 255


def test_face_normals():
    pcd = mesh_to_pointcloud(triangle(), n=100, normals="face")
    assert np.allclose(pcd.normals, [0, 0, 1])


def test_vertex_normals_are_unit_and_smooth():
    # a "tent" of two triangles: vertex normals must differ from face normals
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]], dtype=float)
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    mesh = Mesh(verts, faces)

    pcd = mesh_to_pointcloud(mesh, n=2000, normals="vertex", seed=0)
    assert np.allclose(np.linalg.norm(pcd.normals, axis=1), 1.0, atol=1e-6)
    assert not np.allclose(pcd.normals, mesh_to_pointcloud(
        mesh, n=2000, normals="face", seed=0).normals)


def test_normals_can_be_disabled():
    assert mesh_to_pointcloud(triangle(), n=10, normals="none").normals is None


def test_colors_can_be_disabled():
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    pcd = mesh_to_pointcloud(triangle(colors=colors), n=10, colors=False)
    assert pcd.colors is None


# --------------------------------------------------------------------------
# reproducibility / immutability
# --------------------------------------------------------------------------
def test_same_seed_same_cloud():
    a = mesh_to_pointcloud(triangle(), n=1000, seed=7)
    b = mesh_to_pointcloud(triangle(), n=1000, seed=7)
    assert np.array_equal(a.xyz, b.xyz)


def test_different_seed_different_cloud():
    a = mesh_to_pointcloud(triangle(), n=1000, seed=1)
    b = mesh_to_pointcloud(triangle(), n=1000, seed=2)
    assert not np.array_equal(a.xyz, b.xyz)


def test_input_mesh_is_not_modified():
    m = triangle()
    before = m.vertices.copy()
    mesh_to_pointcloud(m, n=100, seed=0)
    assert np.array_equal(m.vertices, before)


# --------------------------------------------------------------------------
# errors and warnings
# --------------------------------------------------------------------------
def test_empty_mesh_raises():
    empty = Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32))
    with pytest.raises(Exception, match="empty mesh"):
        mesh_to_pointcloud(empty)


def test_zero_area_mesh_raises():
    verts = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=float)
    with pytest.raises(Exception, match="zero surface area"):
        mesh_to_pointcloud(Mesh(verts, np.array([[0, 1, 2]], dtype=np.int32)))


def test_small_n_warns():
    # 50 separate, valid triangles; asking for 5 points must warn
    verts = []
    faces = []
    for i in range(50):
        base = 3 * i
        verts += [[10 * i, 0, 0], [10 * i + 1, 0, 0], [10 * i, 1, 0]]
        faces.append([base, base + 1, base + 2])
    mesh = Mesh(np.array(verts, float), np.array(faces, np.int32))
    with pytest.warns(UserWarning, match="smaller than the number of non-degenerate"):
        mesh_to_pointcloud(mesh, n=5)


def test_blue_noise_is_an_explicit_todo():
    with pytest.raises(NotImplementedError, match="blue_noise"):
        mesh_to_pointcloud(triangle(), n=100, sampling="blue_noise")


def test_convert_dispatches_and_warns():
    with pytest.warns(Warning):
        pcd = convert(triangle(), "pointcloud", n=50)
    assert isinstance(pcd, PointCloud)


def test_convert_strict_raises():
    from vil3dtrans import LossyConversionWarning

    with pytest.raises(LossyConversionWarning):
        convert(triangle(), "pointcloud", n=50, strict=True)
