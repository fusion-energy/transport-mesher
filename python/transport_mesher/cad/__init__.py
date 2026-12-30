"""Mesh CAD for particle transport.

:func:`mesh_step` meshes a STEP file, :func:`mesh_assembly` a CadQuery assembly
and :func:`mesh_shape` one CadQuery solid. Each returns a watertight surface
mesh and, for the solids asked for, tetrahedra. :func:`check_cad_overlaps` finds
every pair of solids that share volume.

No CAD package is needed: STEP is read by springrep, which is compiled in.
"""

from ._mesh import SolidConfig, check_cad_overlaps, mesh_assembly, mesh_shape, mesh_step
from ._overlaps import CadOverlap, CadOverlapReport, MeshFidelityError, OverlappingSolidsError

__all__ = [
    "CadOverlap",
    "CadOverlapReport",
    "MeshFidelityError",
    "OverlappingSolidsError",
    "SolidConfig",
    "check_cad_overlaps",
    "mesh_assembly",
    "mesh_shape",
    "mesh_step",
]
