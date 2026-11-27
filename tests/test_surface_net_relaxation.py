import numpy as np
import pytest
from vil3dtrans import VoxelGrid, convert, InvalidData
from vil3dtrans.converters.voxelgrid_mesh import _relax_surface_net


def fixture():
    cells = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    vertices = cells.astype(float) + np.array([[.1, .1, .2], [-.1, .2, .1],
                                              [.2, -.1, -.1], [.1, -.2, .3]])
    return vertices, cells, np.array([[0, 1, 2, 3]])


def energy(v):
    return np.sum((v - np.roll(v, -1, axis=0)) ** 2)


def test_energy_decreases_and_vertices_stay_in_cells():
    vertices, cells, quads = fixture()
    previous = energy(vertices)
    for n in range(1, 8):
        out = _relax_surface_net(vertices, cells, quads, n, None)
        assert energy(out) <= previous + 1e-12
        assert (out >= cells - .5).all() and (out <= cells + .5).all()
        previous = energy(out)


def test_tolerance_stops_after_first_sweep():
    vertices, cells, quads = fixture()
    one = _relax_surface_net(vertices, cells, quads, 1, None)
    early = _relax_surface_net(vertices, cells, quads, 100, 1.0)
    np.testing.assert_array_equal(one, early)
    grid = VoxelGrid.from_dense(np.ones((4, 4, 4)))
    one_mesh = convert(grid, "mesh", method="surface_nets", iterations=1, energy_tol=None)
    early_mesh = convert(grid, "mesh", method="surface_nets", iterations=100, energy_tol=1.)
    later_mesh = convert(grid, "mesh", method="surface_nets", iterations=3, energy_tol=None)
    np.testing.assert_array_equal(one_mesh.vertices, early_mesh.vertices)
    assert not np.allclose(one_mesh.vertices, later_mesh.vertices)


def test_zero_energy_is_finite():
    vertices = np.zeros((4, 3))
    out = _relax_surface_net(vertices, np.zeros((4, 3), int),
                             np.array([[0, 1, 2, 3]]), 20, 1e-5)
    np.testing.assert_array_equal(out, vertices)


def test_public_smoothing_changes_geometry_and_preserves_attributes():
    grid = VoxelGrid.from_dense(np.ones((4, 4, 4)))
    grid.colors = np.tile([1., 0., 0.], (len(grid), 1))
    original = convert(grid, "mesh", method="surface_nets", iterations=0)
    out = convert(grid, "mesh", method="surface_nets", iterations=10, energy_tol=None)
    assert not np.allclose(original.vertices, out.vertices)
    assert out.n_vertices == original.n_vertices and out.n_faces == original.n_faces
    assert out.is_manifold()
    np.testing.assert_array_equal(original.vertex_colors, out.vertex_colors)
    scaled = grid.transform(np.diag([2., 2., 2., 1.]))
    other = convert(scaled, "mesh", method="surface_nets", iterations=10, energy_tol=None)
    np.testing.assert_allclose(other.vertices, out.vertices * 2)


@pytest.mark.parametrize("kwargs", [{"iterations": -1}, {"iterations": 1.2},
    {"iterations": True}, {"energy_tol": -1}, {"energy_tol": np.nan},
    {"energy_tol": np.inf}, {"energy_tol": "bad"}])
def test_invalid_parameters(kwargs):
    grid = VoxelGrid.from_dense(np.ones((1, 1, 1)))
    with pytest.raises(InvalidData):
        convert(grid, "mesh", method="surface_nets", **kwargs)
