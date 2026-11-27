"""Tests for mesh -> voxelgrid (surface)."""

import numpy as np
import pytest

from vil3dtrans import Mesh, VoxelGrid, convert
from vil3dtrans.converters.mesh_voxelgrid import mesh_to_voxelgrid_surface


def cube(size=1.0, colors=None) -> Mesh:
    """Axis-aligned cube with 12 triangles, watertight."""
    v = np.array([[x, y, z] for x in (0, size) for y in (0, size) for z in (0, size)],
                 dtype=np.float64)
    f = np.array([
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
        [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
        [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
    ], dtype=np.int32)
    return Mesh(v, f, vertex_colors=colors)


# --------------------------------------------------------------------------
# grid definition
# --------------------------------------------------------------------------
def test_grid_from_pitch():
    vox = mesh_to_voxelgrid_surface(cube(), pitch=0.1)
    # 10 cells across + pad 1 on each side + 1 -> 13
    assert vox.shape == (13, 13, 13)
    assert vox.pitch == pytest.approx(0.1)
    assert np.allclose(vox.origin, [-0.1, -0.1, -0.1])


def test_grid_from_resolution():
    vox = mesh_to_voxelgrid_surface(cube(), resolution=100)
    assert vox.shape == (103, 103, 103)
    assert vox.pitch == pytest.approx(0.01)


def test_bounds_make_the_grid_reproducible():
    b = ((-0.1, -0.1, -0.1), (1.1, 1.1, 1.1))
    shift = np.eye(4)
    shift[:3, 3] = 0.05
    a = mesh_to_voxelgrid_surface(cube(0.9), pitch=0.1, bounds=b, pad=0)
    c = mesh_to_voxelgrid_surface(cube(0.9).transform(shift), pitch=0.1, bounds=b, pad=0)
    assert a.shape == c.shape and np.allclose(a.origin, c.origin)


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def test_cube_is_a_one_voxel_shell():
    vox = mesh_to_voxelgrid_surface(cube(), pitch=0.1)
    assert vox.shape == (13, 13, 13)
    lo, hi = 1, vox.shape[0] - 2                      # 1 and 11
    c = vox.coords
    on_face = (
        (c[:, 0] == lo) | (c[:, 0] == hi)
        | (c[:, 1] == lo) | (c[:, 1] == hi)
        | (c[:, 2] == lo) | (c[:, 2] == hi)
    )
    assert on_face.all(), "conservative voxelisation must not fill the interior"
    # 11^3 cells minus the 9^3 interior
    assert len(vox) == 11 ** 3 - 9 ** 3 == 602


def test_thin_is_not_thicker_than_conservative():
    conservative = mesh_to_voxelgrid_surface(cube(), pitch=0.1, mode="conservative")
    thin = mesh_to_voxelgrid_surface(cube(), pitch=0.1, mode="thin")
    assert len(thin) <= len(conservative)


def test_thin_drops_a_subvoxel_triangle():
    """A triangle much smaller than a voxel may be missed by centre sampling."""
    tri = Mesh(
        np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]]),
        np.array([[0, 1, 2]], dtype=np.int32),
    )
    conservative = mesh_to_voxelgrid_surface(tri, pitch=0.1, pad=2)
    assert len(conservative) >= 1

    try:
        thin = mesh_to_voxelgrid_surface(tri, pitch=0.1, pad=2, mode="thin")
        assert len(thin) <= len(conservative)
    except Exception as exc:                       # "produced no voxel" is allowed
        assert "no voxel" in str(exc)


def test_open_mesh_does_not_need_watertightness():
    tri = Mesh(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[0, 1, 2]], dtype=np.int32),
    )
    assert not tri.is_watertight()
    assert len(mesh_to_voxelgrid_surface(tri, pitch=0.05)) > 0


def test_shell_scales_with_area():
    """Halving the pitch must roughly quadruple the number of shell voxels."""
    coarse = len(mesh_to_voxelgrid_surface(cube(), pitch=0.1))
    fine = len(mesh_to_voxelgrid_surface(cube(), pitch=0.05))
    assert 3.5 < fine / coarse < 4.5


def test_degenerate_triangle_is_skipped():
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                      [0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=float)   # 2nd: collinear
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    vox = mesh_to_voxelgrid_surface(Mesh(verts, faces), pitch=0.1)
    assert len(vox) > 0


def test_every_surface_point_lands_in_an_occupied_cell():
    """The no-gap guarantee, checked directly: sample the mesh, voxelise the points.

    A point on a triangle belongs to the cell that contains it, and that cell's
    box then touches the triangle, so a conservative pass must have emitted it.
    """
    angle = 0.3
    rot = np.eye(4)
    rot[0, 0] = rot[1, 1] = np.cos(angle)
    rot[0, 1], rot[1, 0] = -np.sin(angle), np.sin(angle)
    mesh = cube().transform(rot)
    vox = mesh_to_voxelgrid_surface(mesh, pitch=0.03)

    rng = np.random.default_rng(0)
    a, b, c = (mesh.vertices[mesh.faces[:, i]] for i in range(3))
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    f = rng.choice(len(area2), size=20_000, p=area2 / area2.sum())
    s = np.sqrt(rng.random(len(f)))
    r = rng.random(len(f))
    pts = ((1 - s)[:, None] * a[f] + (s * (1 - r))[:, None] * b[f]
           + (s * r)[:, None] * c[f])

    ijk = np.floor((pts - vox.origin) / vox.pitch).astype(np.int64)
    assert (ijk >= 0).all() and (ijk < np.array(vox.shape)).all()
    assert vox.to_dense()[tuple(ijk.T)].all()


def test_closed_shell_has_no_leak():
    """A 6-connected flood fill from the border must never reach the interior.

    This is the property 26-separating voxelisation promises: no diagonal gap
    that a path could slip through, so blocky meshing gets a closed surface.
    The sealed cavity must therefore be exactly the 9x9x9 interior.
    """
    vox = mesh_to_voxelgrid_surface(cube(), pitch=0.1)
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
    assert cavity.sum() == 9 ** 3, f"leak: only {cavity.sum()} of 729 interior cells sealed"


def test_large_triangle_is_one_voxel_thick():
    """A 100x100-cell triangle must not be thickened by the depth interval."""
    plane = Mesh(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                 np.array([[0, 1, 2]], dtype=np.int32))
    vox = mesh_to_voxelgrid_surface(plane, pitch=0.01)
    assert len(vox) > 5000
    assert len(np.unique(vox.coords[:, 2])) == 1


# --------------------------------------------------------------------------
# colors
# --------------------------------------------------------------------------
def test_colors_are_interpolated():
    colors = np.tile([1.0, 0.0, 0.0], (8, 1))
    vox = mesh_to_voxelgrid_surface(cube(colors=colors), pitch=0.1)
    assert vox.colors is not None
    assert vox.colors.dtype == np.float32
    assert np.allclose(vox.colors, [1.0, 0.0, 0.0], atol=1e-6)


def test_uint8_colors_are_normalised():
    colors = np.tile([0, 255, 0], (8, 1)).astype(np.uint8)
    vox = mesh_to_voxelgrid_surface(cube(colors=colors), pitch=0.1)
    assert np.allclose(vox.colors, [0.0, 1.0, 0.0], atol=1e-6)


def test_normals_are_stored_and_point_outwards():
    vox = mesh_to_voxelgrid_surface(cube(), pitch=0.1)
    assert vox.normals is not None
    assert np.allclose(np.linalg.norm(vox.normals, axis=1), 1.0)
    # a voxel in the middle of the +x wall has exactly one exposed direction
    wall = (vox.coords[:, 0] == 11) & (vox.coords[:, 1] == 5) & (vox.coords[:, 2] == 5)
    assert np.allclose(vox.normals[wall], [[1.0, 0.0, 0.0]])
    # a corner voxel averages the three walls that meet there
    corner = (vox.coords == [11, 11, 11]).all(axis=1)
    assert np.allclose(vox.normals[corner], np.ones(3) / np.sqrt(3))


def test_normals_can_be_disabled():
    vox = mesh_to_voxelgrid_surface(cube(), pitch=0.1, normals=False)
    assert vox.normals is None


def test_colors_can_be_disabled():
    vox = mesh_to_voxelgrid_surface(cube(colors=np.ones((8, 3)) * 0.5), pitch=0.1,
                                    colors=False)
    assert vox.colors is None


# --------------------------------------------------------------------------
# errors / warnings / dispatch
# --------------------------------------------------------------------------
def test_solid_is_an_explicit_todo():
    with pytest.raises(NotImplementedError, match="solid"):
        mesh_to_voxelgrid_surface(cube(), pitch=0.1, mode="solid")


def test_unknown_mode():
    with pytest.raises(Exception, match="mode="):
        mesh_to_voxelgrid_surface(cube(), pitch=0.1, mode="fat")


def test_empty_mesh_raises():
    with pytest.raises(Exception, match="empty mesh"):
        mesh_to_voxelgrid_surface(Mesh(np.zeros((0, 3)), np.zeros((0, 3), np.int32)))


def test_bad_pitch_raises():
    with pytest.raises(Exception, match="pitch must be positive"):
        mesh_to_voxelgrid_surface(cube(), pitch=-1.0)


def test_out_of_bounds_is_dropped_with_a_warning():
    # bounds cover the mesh only partially: the +x wall is outside and is dropped
    with pytest.warns(UserWarning, match="outside the grid"):
        vox = mesh_to_voxelgrid_surface(cube(), pitch=0.05, pad=0,
                                        bounds=((0.0, 0.0, 0.0), (0.7, 1.0, 1.0)))
    assert len(vox) > 0


def test_all_out_of_bounds_is_an_error():
    with pytest.raises(Exception, match="outside `bounds`"):
        mesh_to_voxelgrid_surface(cube(), pitch=0.05, pad=0,
                                  bounds=((2.0, 2.0, 2.0), (3.0, 3.0, 3.0)))


def test_convert_dispatches_and_warns():
    with pytest.warns(Warning):
        vox = convert(cube(), "voxelgrid", pitch=0.1)
    assert isinstance(vox, VoxelGrid)


def test_inputs_are_not_modified():
    m = cube()
    before = m.vertices.copy()
    mesh_to_voxelgrid_surface(m, pitch=0.1)
    assert np.array_equal(m.vertices, before)
