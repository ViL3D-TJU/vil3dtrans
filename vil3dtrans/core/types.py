"""Core data structures: PointCloud, VoxelGrid, Mesh.

Only three conventions, and nothing else:

* **World axes: right-handed, Z-up** (the usual OBJ / CAD convention).
* **Units: whatever your data uses.**  The library never assumes metres, so
  every distance parameter (voxel pitch, sampling radius, ...) is in the same
  unit as your coordinates.
* **Colours: ``(N, 3)``**, either ``uint8`` in ``[0, 255]`` or ``float`` in
  ``[0, 1]``.

Everything is a plain NumPy array in a small dataclass.  No hidden state, no
backend objects, nothing that needs a GPU or an optional package to construct.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .errors import InvalidData

__all__ = ["Representation", "PointCloud", "VoxelGrid", "Mesh"]


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------
def _check(name: str, arr: np.ndarray, shape: tuple, n: int | None = None) -> np.ndarray:
    """Check ``arr`` has the given shape (``-1`` = any length) and optionally ``n`` rows."""
    if arr.ndim != len(shape) or any(s != -1 and s != d for s, d in zip(shape, arr.shape)):
        raise InvalidData(f"{name} must have shape {shape}, got {arr.shape}")
    if n is not None and len(arr) != n:
        raise InvalidData(f"{name} has {len(arr)} rows, expected {n}")
    return arr


def _check_colors(name: str, arr, n: int) -> np.ndarray:
    arr = _check(name, np.asarray(arr), (-1, 3), n)
    if not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
        raise InvalidData(f"{name} must be numeric, got {arr.dtype}")
    if np.issubdtype(arr.dtype, np.floating) and arr.size:
        if arr.min() < 0.0 or arr.max() > 1.0:
            raise InvalidData(
                f"{name} is float but outside [0, 1]",
                hint="use uint8 in [0, 255], or divide by 255 first",
            )
    if not np.isfinite(arr).all():
        raise InvalidData(f"{name} must be finite")
    if np.issubdtype(arr.dtype, np.integer):
        if arr.size and (arr.min() < 0 or arr.max() > 255):
            raise InvalidData(f"{name} must be in [0, 255]")
        arr = arr.astype(np.uint8)
    return arr


def _indices(name, values):
    arr = np.asarray(values)
    if arr.dtype.kind in "iu":                       # already integral: cheap path
        if arr.size and (arr.min() < 0 or arr.max() > np.iinfo(np.int32).max):
            raise InvalidData(f"{name} must contain nonnegative int32 indices")
        return arr.astype(np.int32, copy=False)
    if (arr.dtype.kind != "f" or not np.isfinite(arr).all()
            or (arr != np.floor(arr)).any()
            or (arr < 0).any() or (arr > np.iinfo(np.int32).max).any()):
        raise InvalidData(f"{name} must contain nonnegative int32 indices")
    return arr.astype(np.int32)


def _check_points(name: str, arr, n: int | None = None) -> np.ndarray:
    arr = _check(name, np.asarray(arr, dtype=np.float64), (-1, 3), n)
    if not np.isfinite(arr).all():
        raise InvalidData(f"{name} must be finite")
    return arr


# ---------------------------------------------------------------------------
# base
# ---------------------------------------------------------------------------
@dataclass(eq=False, repr=False)
class Representation:
    """Shared behaviour: bounding box and a rigid/affine transform.

    Subclasses declare ``kind`` (the string used by ``convert()``) and
    implement ``_bounds`` / ``_transform``.
    """

    kind: ClassVar[str] = "unknown"

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Axis-aligned bounding box as ``(min_xyz, max_xyz)``."""
        return self._bounds()

    def center(self) -> np.ndarray:
        lo, hi = self._bounds()
        return (lo + hi) * 0.5

    def size(self) -> np.ndarray:
        lo, hi = self._bounds()
        return hi - lo

    def diagonal(self) -> float:
        """Bounding-box diagonal.

        Use it to keep parameters scale-free: ``pitch = 0.01 * obj.diagonal()``
        behaves the same for a 5 cm part and a 50 m building.
        """
        return float(np.linalg.norm(self.size()))

    def transform(self, matrix: np.ndarray, *, inplace: bool = False) -> "Representation":
        """Apply a 4x4 homogeneous transform in world space."""
        m = np.asarray(matrix, dtype=np.float64)
        if m.shape != (4, 4):
            raise InvalidData(f"matrix must be 4x4, got {m.shape}")
        if not np.isfinite(m).all() or not np.allclose(m[3], [0, 0, 0, 1]):
            raise InvalidData("matrix must be finite and affine")
        if isinstance(self, PointCloud) and self.normals is not None and np.linalg.det(m[:3, :3]) == 0:
            raise InvalidData("normal transform requires an invertible matrix")
        out = self if inplace else copy.deepcopy(self)
        out._transform(m)
        return out

    def __repr__(self) -> str:
        """Show shapes, not numbers — a 5M-point cloud must not print itself."""
        parts = [
            f"{k}={v.shape} {v.dtype}" if isinstance(v, np.ndarray) else f"{k}={v!r}"
            for k, v in vars(self).items()
        ]
        return f"{type(self).__name__}({', '.join(parts)})"

    def _bounds(self):
        raise NotImplementedError

    def _transform(self, m: np.ndarray) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. point cloud
# ---------------------------------------------------------------------------
@dataclass(eq=False, repr=False)
class PointCloud(Representation):
    """A set of 3D points.

    Attributes
    ----------
    xyz : (N, 3) float
    colors : (N, 3), optional
    normals : (N, 3) float, optional
        Unit normals.  Needed by Poisson reconstruction; when missing, the
        point->mesh converter estimates them (and says so).
    """

    kind: ClassVar[str] = "pointcloud"

    xyz: np.ndarray
    colors: np.ndarray | None = None
    normals: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.xyz = _check_points("xyz", self.xyz)
        n = len(self.xyz)
        if self.colors is not None:
            self.colors = _check_colors("colors", self.colors, n)
        if self.normals is not None:
            self.normals = _check_points("normals", self.normals, n)
        if n == 0:
            raise InvalidData("point cloud is empty")

    def __len__(self) -> int:
        return len(self.xyz)

    def _bounds(self):
        return self.xyz.min(0), self.xyz.max(0)

    def _transform(self, m: np.ndarray) -> None:
        self.xyz = self.xyz @ m[:3, :3].T + m[:3, 3]
        if self.normals is not None:
            r = m[:3, :3]
            self.normals = self.normals @ np.linalg.inv(r)
            self.normals /= np.maximum(np.linalg.norm(self.normals, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------
# 2. voxel grid
# ---------------------------------------------------------------------------
@dataclass(eq=False, repr=False)
class VoxelGrid(Representation):
    """Sparse voxel grid — only occupied cells are stored.

    Dense storage is not an option: a 512^3 float32 volume is already 512 MB
    per channel.  Use :meth:`to_dense` only for visualisation or marching
    cubes.

    The index convention, which every converter must follow::

        ijk  = floor((p - origin) / pitch)
        center = origin + (ijk + 0.5) * pitch

    Attributes
    ----------
    coords : (M, 3) int32
        Integer index of each occupied cell.
    origin : (3,) float
        World position of the corner of cell ``(0, 0, 0)``.
    pitch : float
        Edge length of one cell, in the same unit as the coordinates.
    shape : (3,) int
        Grid resolution ``(X, Y, Z)``.
    colors : (M, 3), optional
        Per-voxel colour, e.g. averaged from the points that fell into it.
    normals : (M, 3) float, optional
        Per-voxel normal, e.g. averaged from a point cloud or taken from the
        exposed faces.  Not derived automatically: a shell voxelisation of a
        mesh does not store normals, because the mesh is the better source.
    """

    kind: ClassVar[str] = "voxelgrid"

    coords: np.ndarray
    origin: np.ndarray
    pitch: float
    shape: tuple[int, int, int]
    colors: np.ndarray | None = None
    normals: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.coords = _check("coords", _indices("coords", self.coords), (-1, 3))
        origin = np.asarray(self.origin, dtype=np.float64)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise InvalidData(f"origin must be a finite (3,) point, got {self.origin!r}")
        self.origin = origin
        try:
            self.pitch = float(self.pitch)
        except (TypeError, ValueError):
            raise InvalidData(f"pitch must be a scalar, got {self.pitch!r}") from None
        shape = np.asarray(self.shape)
        if shape.shape != (3,):
            raise InvalidData(f"shape must be (X, Y, Z), got {self.shape!r}")
        self.shape = tuple(int(s) for s in _indices("shape", shape))
        if any(s <= 0 for s in self.shape):
            raise InvalidData(f"shape must be positive, got {self.shape}")
        if not np.isfinite(self.pitch) or self.pitch <= 0:
            raise InvalidData(f"pitch must be positive, got {self.pitch}")
        if len(self.coords) and (
            (self.coords < 0).any() or (self.coords >= np.array(self.shape)).any()
        ):
            raise InvalidData("coords fall outside shape")
        # Uniqueness is checked *after* the bounds, which makes the linear index
        # a bijection.  One int64 sort is several times faster than the
        # lexicographic ``np.unique(coords, axis=0)`` on a million cells; the
        # fallback covers shapes whose product would overflow int64.
        if len(self.coords) > 1:
            capacity = self.shape[0] * self.shape[1] * self.shape[2]  # exact ints
            if capacity < 2 ** 62:
                x, y, z = self.coords.astype(np.int64).T
                lin = x + self.shape[0] * (y + self.shape[1] * z)
                lin.sort()
                duplicate = bool((lin[1:] == lin[:-1]).any())
            else:
                duplicate = len(np.unique(self.coords, axis=0)) != len(self.coords)
            if duplicate:
                raise InvalidData("coords must be unique")
        if self.colors is not None:
            self.colors = _check_colors("colors", self.colors, len(self.coords))
        if self.normals is not None:
            self.normals = _check_points("normals", self.normals, len(self.coords))

    def __len__(self) -> int:
        return len(self.coords)

    @property
    def centers(self) -> np.ndarray:
        """(M, 3) world coordinates of the occupied cell centres."""
        return self.origin + (self.coords + 0.5) * self.pitch

    def _bounds(self):
        pitch = np.full(3, self.pitch)
        return (self.origin + self.coords * pitch).min(0), \
               (self.origin + (self.coords + 1) * pitch).max(0)

    def _transform(self, m: np.ndarray) -> None:
        # A voxel lattice can only be translated or uniformly scaled; rotating
        # it would require resampling, which is a converter, not a transform.
        if not np.allclose(m[:3, :3], np.eye(3) * m[0, 0], atol=1e-9):
            raise InvalidData(
                "VoxelGrid.transform supports translation and uniform scaling only",
                hint="convert to a point cloud, transform, then voxelise again",
            )
        if m[0, 0] <= 0:
            raise InvalidData("voxel scale must be positive")
        self.origin = self.origin @ m[:3, :3].T + m[:3, 3]
        self.pitch *= float(m[0, 0])
        # a uniform scale leaves directions unchanged, so normals stay valid

    def to_dense(self) -> np.ndarray:
        """Dense ``(X, Y, Z)`` occupancy array with 0/1 values."""
        dense = np.zeros(self.shape, dtype=np.uint8)
        dense[tuple(self.coords.T)] = 1
        return dense

    @classmethod
    def from_dense(cls, volume, origin=(0.0, 0.0, 0.0), pitch: float = 1.0) -> "VoxelGrid":
        """Build from a dense array; every non-zero cell is kept."""
        volume = np.asarray(volume)
        if volume.ndim != 3:
            raise InvalidData(f"volume must be (X, Y, Z), got {volume.shape}")
        coords = np.argwhere(volume != 0).astype(np.int32)
        if len(coords) == 0:
            raise InvalidData("volume has no occupied cell")
        return cls(coords, np.asarray(origin, float), pitch, volume.shape)

    def is_surface(self) -> np.ndarray:
        """(M,) mask: True for cells with at least one empty face-neighbour.

        Telling a *shell* (surface voxelisation) from a *solid* (filled
        interior) matters: a solid turned into points gives interior points,
        which is usually not what you want.
        """
        return self.exposed_faces().any(axis=(1, 2))

    def exposed_faces(self) -> np.ndarray:
        """Sparse neighbour query, shape (M, 3, 2): negative/positive faces."""
        coords = self.coords.astype(np.int64)
        shape = np.asarray(self.shape, dtype=np.int64)
        out = np.empty((len(coords), 3, 2), dtype=bool)
        if not len(coords):
            return out

        # A linear index is a bijection only when the whole shape fits in int64.
        # ``shape[0]*shape[1]*shape[2]`` is computed with Python ints, so the
        # check itself cannot overflow.
        if self.shape[0] * self.shape[1] * self.shape[2] < 2 ** 62:
            keys = np.sort(coords[:, 0] + shape[0]
                           * (coords[:, 1] + shape[1] * coords[:, 2]))
            for axis in range(3):
                for side, step in enumerate((-1, 1)):
                    nb = coords.copy()
                    nb[:, axis] += step
                    # A neighbour outside the grid is an exposed face, and its
                    # clamped index must not be looked up -- that is what made
                    # the old wrap-around bug possible.
                    inside = ((nb >= 0) & (nb < shape)).all(axis=1)
                    np.clip(nb, 0, shape - 1, out=nb)
                    lin = nb[:, 0] + shape[0] * (nb[:, 1] + shape[1] * nb[:, 2])
                    pos = np.minimum(np.searchsorted(keys, lin), len(keys) - 1)
                    out[:, axis, side] = ~inside | (keys[pos] != lin)
            return out

        # Exotic shape (a lattice larger than int64 cells): compare triples.
        dtype = np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])
        keys = np.ascontiguousarray(coords).view(dtype).reshape(-1)
        for axis in range(3):
            for side, step in enumerate((-1, 1)):
                nb = coords.copy()
                nb[:, axis] += step
                query = np.ascontiguousarray(nb).view(dtype).reshape(-1)
                out[:, axis, side] = ~np.isin(query, keys)
        return out



# ---------------------------------------------------------------------------
# 3. mesh
# ---------------------------------------------------------------------------
@dataclass(eq=False, repr=False)
class Mesh(Representation):
    """Indexed triangle mesh.  Counter-clockwise winding = outward normal.

    Attributes
    ----------
    vertices : (V, 3) float
    faces : (F, 3) int32
    vertex_colors : (V, 3), optional
    """

    kind: ClassVar[str] = "mesh"

    vertices: np.ndarray
    faces: np.ndarray
    vertex_colors: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.vertices = _check_points("vertices", self.vertices)
        self.faces = _check("faces", _indices("faces", self.faces), (-1, 3))
        v = len(self.vertices)
        if len(self.faces):
            if self.faces.min() < 0 or self.faces.max() >= v:
                raise InvalidData("faces reference vertex indices out of range")
        if self.vertex_colors is not None:
            self.vertex_colors = _check_colors("vertex_colors", self.vertex_colors, v)

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    @property
    def n_faces(self) -> int:
        return len(self.faces)

    def _bounds(self):
        return self.vertices.min(0), self.vertices.max(0)

    def _transform(self, m: np.ndarray) -> None:
        self.vertices = self.vertices @ m[:3, :3].T + m[:3, 3]
        # A mirroring transform (det < 0) flips every triangle inside out.
        if np.linalg.det(m[:3, :3]) < 0:
            self.faces = self.faces[:, [0, 2, 1]]

    def face_areas(self) -> np.ndarray:
        """(F,) triangle areas — the weights for area-uniform point sampling."""
        a, b, c = (self.vertices[self.faces[:, i]] for i in range(3))
        return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)

    def is_watertight(self) -> bool:
        """True if every edge is shared by exactly two faces.

        Solid voxelisation and interior filling need this; an open surface
        must be rejected instead of silently producing garbage.
        """
        edges = np.sort(
            np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]],
                            self.faces[:, [2, 0]]]), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        return bool(len(counts)) and bool(np.all(counts == 2))

    def is_manifold(self) -> bool:
        """True if the mesh is a *closed 2-manifold*.

        Strictly stronger than :meth:`is_watertight`, which only looks at
        edges.  Two cones of triangles can meet at a single vertex ("bowtie")
        and still give every edge exactly two faces; the surface then pinches
        and no downstream algorithm that walks the one-ring can cope.  Voxel
        derived meshes are precisely where that happens: two occupied cells
        touching only at a corner force the surface to meet itself at a point.

        The test is the textbook one: every edge has two faces, and the
        triangles around every vertex form a single cycle. Connectivity is
        checked across both incident edges, independently of face winding.
        This is a topological check, not a self-intersection or orientation test.
        """
        faces = self.faces
        n_faces = len(faces)
        if n_faces == 0:
            return False
        if ((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2])
                | (faces[:, 2] == faces[:, 0])).any():
            return False

        # One entry per face *edge*, tagged with the slot (and face) it came from.
        edge = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        face_of = np.tile(np.arange(n_faces), 3)
        _, inverse, counts = np.unique(np.sort(edge, axis=1), axis=0,
                                       return_inverse=True, return_counts=True)
        if not np.all(counts == 2):
            return False                      # open or 4-face edge

        # The other face across every edge: a fixed-point-free involution.
        order = np.argsort(inverse, kind="stable")
        partner = np.empty(len(order), dtype=np.int64)
        partner[order[0::2]] = order[1::2]
        partner[order[1::2]] = order[0::2]

        other = face_of[partner]
        slot = np.arange(3 * n_faces) // n_faces          # 0,1,2 -> edge (k,k+1)
        neighbours = np.empty((3 * n_faces, 2), dtype=np.int64)
        for endpoint in (0, 1):
            vertex = edge[:, endpoint]
            local = (faces[other, 1] == vertex) * 1 + (faces[other, 2] == vertex) * 2
            corner = face_of * 3 + (slot + endpoint) % 3
            neighbours[corner, endpoint] = other * 3 + local

        corner_vertex = faces.reshape(-1)
        rounds = int(np.bincount(corner_vertex).max()) // 2 + 2
        label = np.arange(3 * n_faces)
        for _ in range(rounds):
            merged = np.minimum(label, label[neighbours].min(axis=1))
            if np.array_equal(merged, label):
                break
            label = merged

        # All corners of one vertex must have collapsed onto one label.
        order = np.argsort(corner_vertex, kind="stable")
        vertex = corner_vertex[order]
        fan = label[order]
        starts = np.flatnonzero(np.r_[True, vertex[1:] != vertex[:-1]])
        return bool(np.all(np.minimum.reduceat(fan, starts)
                           == np.maximum.reduceat(fan, starts)))

    def signed_volume(self) -> float:
        """Enclosed volume via the divergence theorem; negative if inverted."""
        a, b, c = (self.vertices[self.faces[:, i]] for i in range(3))
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)

    def volume(self) -> float:
        """Enclosed volume, independent of the winding direction."""
        return abs(self.signed_volume())
