"""Converters.  Importing this package registers every edge in the registry.

One module per *source* representation, so the file you need to open is
obvious from the error message you got.
"""

from __future__ import annotations

from . import mesh_pointcloud  # noqa: F401  (imported for its registration side effect)
from . import mesh_voxelgrid  # noqa: F401
from . import pointcloud_voxelgrid  # noqa: F401
from . import voxelgrid_mesh  # noqa: F401
from . import voxelgrid_pointcloud  # noqa: F401

__all__ = [
    "mesh_pointcloud",
    "mesh_voxelgrid",
    "pointcloud_voxelgrid",
    "voxelgrid_mesh",
    "voxelgrid_pointcloud",
]
