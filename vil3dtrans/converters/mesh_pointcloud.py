"""mesh -> pointcloud: sample points on the surface.

Algorithm
---------
The target is not "some points on the mesh", it is the exact distribution

    p ~ Uniform(M, dA)        i.e. density proportional to surface area,

so that a region of area ``A`` receives ``N * A / A(M)`` points in expectation.
This is what Open3D (``TriangleMesh.sample_points_uniformly``) and PyTorch3D
(``sample_points_from_meshes``) do, and what 3D-learning datasets are built
with, so we match it bit for bit in distribution.

Three steps:

1. **Choose a triangle by area.**  ``p_i = A_i / sum(A)``, via a cumulative
   distribution and ``searchsorted`` (O(log F) per sample).
2. **Sample inside it uniformly.**  With ``u1, u2 ~ U[0,1)`` and ``s = sqrt(u1)``::

       p = (1 - s) a + s (1 - u2) b + s u2 c

   The ``sqrt`` is essential: mapping the unit square affinely onto the
   triangle is *not* uniform (it concentrates mass near ``a``); the ``sqrt``
   is the inverse CDF of the distance from ``a``.
3. **Interpolate the attributes with the same weights**, so a point's colour
   and normal belong to the same location as its coordinates.

Because the mesh winding already defines an outward direction, this is the
only conversion in the library that produces *correctly oriented* normals for
free; every other route (voxel, or estimated PCA normals) has to work for it.

Complexity: O(F + N) time, O(F + N) memory.

References
----------
* Turk, G. (1990). "Generating Random Points in Triangles." In *Graphics Gems*.
* Osada, R. et al. (2002). "Shape Distributions." *ACM TOG* 21(4).
* Veach, E. (1997). "Robust Monte Carlo Methods for Light Transport Simulation."
  PhD thesis, Stanford.
* Kazhdan, M., Bolitho, M., Hoppe, H. (2006). "Poisson Surface Reconstruction."
  *SGP* -- why the normals and the even density matter downstream.
* Yuksel, C. (2015). "Sample Elimination for Generating Poisson Disk Sample
  Sets." *CGF* 34(2) -- the plan for ``sampling="blue_noise"``.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..core.errors import InvalidData
from ..core.registry import register
from ..core.types import Mesh, PointCloud
from ._common import unit

__all__ = ["mesh_to_pointcloud"]

_DEFAULT_POINTS = 100_000


@register("mesh", "pointcloud", "area", lossy=True, default=True)
def mesh_to_pointcloud(
    mesh: Mesh,
    n: int | None = None,
    density: float | None = None,
    *,
    sampling: str = "random",
    normals: str = "vertex",
    colors: bool = True,
    seed: int = 0,
) -> PointCloud:
    """Sample ``n`` points uniformly (by area) on the surface of ``mesh``.

    Parameters
    ----------
    mesh
        Triangle mesh.  Must have at least one non-degenerate triangle.
    n
        Number of points.  Mutually exclusive with ``density``; defaults to
        ``100_000`` when neither is given.  With fewer points than non-degenerate
        triangles some triangles receive no sample -- correct area sampling, but
        an explicit ``n`` that low emits a warning.
    density
        Points per unit surface area.  ``N = round(density * area(mesh))``,
        which keeps the *spacing* constant instead of the count.  Preferred
        when the model scale is unknown.
    sampling
        ``"random"`` (default) -- independent area-weighted sampling, matching
        Open3D / PyTorch3D.

        ``"blue_noise"`` -- Poisson-disk sampling (minimum spacing, no
        clusters).  Not implemented yet (the plan is sample elimination,
        Yuksel 2015, on top of this sampler).  Note it changes the
        distribution, so numbers are no longer comparable with white-noise
        baselines.
    normals
        ``"vertex"`` -- interpolate area-weighted vertex normals, renormalise
        (smooth surfaces, the default).

        ``"face"`` -- use the triangle normal, constant per triangle (hard
        edges, cheaper).

        ``"none"`` -- skip normals entirely.
    colors
        Interpolate ``mesh.vertex_colors`` when present.  Ignored if the mesh
        has no colours.
    seed
        Seed for ``np.random.default_rng``.  Sampling is never allowed to touch
        the global RNG: an experiment must be reproducible from the seed alone.

    Returns
    -------
    PointCloud
        ``xyz`` in float64, ``colors`` with the same dtype as the input
        (uint8 stays uint8, float stays float).

    Examples
    --------
    >>> pcd = convert(mesh, "pointcloud", n=200_000, seed=0)      # doctest: +SKIP
    >>> pcd = convert(mesh, "pointcloud", density=1e5)            # doctest: +SKIP
    """
    if sampling not in ("random", "blue_noise"):
        raise InvalidData(
            f"unknown sampling={sampling!r}",
            hint="expected 'random' (area-uniform white noise) or 'blue_noise'",
        )
    if normals not in ("vertex", "face", "none"):
        raise InvalidData(
            f"unknown normals={normals!r}", hint="expected 'vertex', 'face' or 'none'"
        )
    if mesh.n_faces == 0:
        raise InvalidData("cannot sample an empty mesh (no faces)")
    if n is not None and density is not None:
        raise InvalidData(
            "pass either n or density, not both",
            hint="n fixes the count, density fixes the spacing",
        )
    if sampling == "blue_noise":
        raise NotImplementedError(
            "sampling='blue_noise' is planned but not implemented yet; "
            "the plan is sample elimination (Yuksel 2015) on top of this sampler"
        )

    if n is not None and (not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_))):
        raise InvalidData("n must be an integer")

    rng = np.random.default_rng(seed)

    # -- 1. per-triangle area and cumulative distribution -------------------
    tri = mesh.vertices[mesh.faces]                     # (F, 3, 3)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    edge1, edge2 = b - a, c - a
    cross = np.cross(edge1, edge2)                      # |cross| = 2 * area
    areas = 0.5 * np.linalg.norm(cross, axis=1)         # (F,)
    total_area = float(areas.sum())
    if not np.isfinite(total_area) or total_area <= 0:
        raise InvalidData(
            "the mesh has zero surface area (all triangles are degenerate)",
            hint="check the vertices; coincident or collinear points produce no samples",
        )

    # -- 2. how many points ------------------------------------------------
    if density is not None:
        if not np.isfinite(density) or density <= 0:
            raise InvalidData(f"density must be positive, got {density}")
        n_total = int(round(density * total_area))
    else:
        n_total = _DEFAULT_POINTS if n is None else int(n)
    if n_total < 1:
        raise InvalidData(
            f"the requested point count is {n_total}",
            hint="raise n, raise density, or check the mesh area",
        )
    # Only for an explicit ``n``: with the 100k default this fires on any dense
    # mesh, where an unmatched triangle is simply correct area sampling.
    n_tris = int((areas > 0).sum())
    if n is not None and n_total < n_tris:
        warnings.warn(
            f"n={n_total} is smaller than the number of non-degenerate triangles "
            f"({n_tris}); some triangles will receive no point",
            UserWarning,
            stacklevel=2,
        )

    # -- 3. pick triangles by area, then a point inside each ---------------
    cdf = np.cumsum(areas) / total_area
    idx = np.searchsorted(cdf, rng.random(n_total), side="right")
    np.clip(idx, 0, mesh.n_faces - 1, out=idx)          # guard float rounding

    u1 = rng.random(n_total)
    u2 = rng.random(n_total)
    s = np.sqrt(u1)                                     # <-- the sqrt is load-bearing
    w0 = 1.0 - s
    w1 = s * (1.0 - u2)
    w2 = s * u2
    weights = np.stack([w0, w1, w2], axis=1)            # (N, 3)

    sel = tri[idx]                                      # (N, 3, 3)
    xyz = np.einsum("nk,nkd->nd", weights, sel)

    # -- 4. attributes, using the very same weights ------------------------
    out_colors = None
    if colors and mesh.vertex_colors is not None:
        src = mesh.vertex_colors[mesh.faces[idx]]       # (N, 3, 3)
        interp = np.einsum("nk,nkc->nc", weights, src.astype(np.float64))
        if np.issubdtype(mesh.vertex_colors.dtype, np.integer):
            info = np.iinfo(mesh.vertex_colors.dtype)
            out_colors = np.clip(np.rint(interp), info.min, info.max).astype(
                mesh.vertex_colors.dtype)
        else:
            out_colors = np.clip(interp, 0.0, 1.0).astype(mesh.vertex_colors.dtype)

    out_normals = None
    if normals == "face":
        out_normals = unit(cross[idx])
    elif normals == "vertex":
        vnorm = _vertex_normals(mesh, cross)            # (V, 3)
        interp = np.einsum("nk,nkc->nc", weights, vnorm[mesh.faces[idx]])
        out_normals = unit(interp)
        # isolated vertices have no normal; fall back to the face normal
        bad = np.linalg.norm(out_normals, axis=1) < 0.5
        if bad.any():
            out_normals[bad] = unit(cross[idx[bad]])

    return PointCloud(xyz, colors=out_colors, normals=out_normals)


def _vertex_normals(mesh: Mesh, cross: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals.

    The unnormalised cross product already has magnitude ``2 * area``, so
    summing them over incident faces *is* the area weighting — no division
    needed, and it is what Open3D and most mesh libraries do.
    """
    vnorm = np.zeros((mesh.n_vertices, 3), dtype=np.float64)
    corner = mesh.faces.ravel().astype(np.int64, copy=False)
    weight = np.repeat(cross, 3, axis=0)
    for axis in range(3):
        vnorm[:, axis] = np.bincount(corner, weights=weight[:, axis],
                                     minlength=mesh.n_vertices)
    return unit(vnorm)
