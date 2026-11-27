"""vil3dtrans — conversion between 3D representations.

Currently three representations and their six conversions:

    pointcloud <-> voxelgrid <-> mesh

World axes are **right-handed, Z-up**; units are whatever your data uses.

>>> from vil3dtrans import Mesh, convert
>>> import numpy as np
>>> v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
>>> f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
>>> tet = Mesh(v, f)
>>> tet.is_watertight()
True
>>> vox = convert(tet, "voxelgrid", pitch=0.25)        # doctest: +SKIP
"""

from __future__ import annotations

from .core import errors, registry, types
from .core.convert import CONVERTERS, convert, list_conversions
from .core.errors import (
    InvalidData,
    LossyConversionWarning,
    ManifoldWarning,
    MissingBackend,
    UnsupportedConversion,
    Vil3DError,
)
from .core.registry import register
from .core.types import Mesh, PointCloud, Representation, VoxelGrid

# Importing the converters package registers every edge.  Keep this last: the
# converter modules import the core, never the other way round.
from . import converters  # noqa: E402,F401

__version__ = "0.1.0.dev0"

__all__ = [
    "Representation",
    "PointCloud",
    "VoxelGrid",
    "Mesh",
    "convert",
    "list_conversions",
    "CONVERTERS",
    "register",
    "registry",
    "errors",
    "types",
    "converters",
    "Vil3DError",
    "InvalidData",
    "UnsupportedConversion",
    "MissingBackend",
    "LossyConversionWarning",
    "ManifoldWarning",
    "__version__",
]
