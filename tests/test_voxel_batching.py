import numpy as np
import pytest
from vil3dtrans import Mesh
from vil3dtrans.core.errors import InvalidData
from vil3dtrans.converters.mesh_voxelgrid import mesh_to_voxelgrid_surface


@pytest.mark.parametrize("mode", ["thin", "conservative"])
@pytest.mark.parametrize("batch_size", [1, 7, 51])
def test_batches_preserve_geometry_and_attributes(mode, batch_size):
    rng = np.random.default_rng(24)
    vertices = rng.random((18, 3))
    mesh = Mesh(vertices, np.arange(18).reshape(-1, 3), vertex_colors=rng.random((18, 3)))
    expected = mesh_to_voxelgrid_surface(mesh, resolution=12, mode=mode, batch_size=1000000)
    actual = mesh_to_voxelgrid_surface(mesh, resolution=12, mode=mode, batch_size=batch_size)
    np.testing.assert_array_equal(actual.coords, expected.coords)
    np.testing.assert_array_equal(actual.origin, expected.origin)
    assert actual.shape == expected.shape and actual.pitch == expected.pitch
    np.testing.assert_allclose(actual.colors, expected.colors)
    np.testing.assert_allclose(actual.normals, expected.normals, atol=1e-12)


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True])
def test_invalid_batch_size(batch_size):
    mesh = Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    with pytest.raises(InvalidData, match="batch_size"):
        mesh_to_voxelgrid_surface(mesh, batch_size=batch_size)


def test_batch_bound_and_merge_work(monkeypatch):
    import vil3dtrans.converters.mesh_voxelgrid as module
    sizes, merge_work = [], []
    overlap, merge = module._overlap_mask, module._merge_runs
    def checked_overlap(points, *args):
        sizes.append(len(points))
        return overlap(points, *args)
    def checked_merge(left, right):
        merge_work.append(len(left[0]) + len(right[0]))
        return merge(left, right)
    monkeypatch.setattr(module, "_overlap_mask", checked_overlap)
    monkeypatch.setattr(module, "_merge_runs", checked_merge)
    mesh = Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 1]], [[0, 1, 2]])
    result = module.mesh_to_voxelgrid_surface(mesh, resolution=40, batch_size=7)
    assert len(sizes) > 10
    assert max(sizes) <= 7
    # At most three depth cells per projected column for this triangle;
    # balanced merging processes each contribution at most logarithmically.
    assert sum(merge_work) <= 3 * sum(sizes) * (np.ceil(np.log2(len(sizes))) + 1)
    assert len(result) > 0


def test_large_triangle_spans_batches_without_attributes():
    mesh = Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 1]], [[0, 1, 2]])
    a = mesh_to_voxelgrid_surface(mesh, resolution=25, batch_size=13, colors=False, normals=False)
    b = mesh_to_voxelgrid_surface(mesh, resolution=25, batch_size=10000, colors=False, normals=False)
    np.testing.assert_array_equal(a.coords, b.coords)
    assert a.colors is None and a.normals is None
