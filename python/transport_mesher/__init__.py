"""Triangle and tetrahedral meshes for particle transport.

The functions here work on arrays. :mod:`transport_mesher.cad` meshes CAD.
"""

from transport_mesher.transport_mesher import (
    CadModel,
    EdgeInput,
    FaceInput,
    FaceOutput,
    VolumeInput,
    VolumeOutput,
    find_solid_overlaps,
    find_solid_self_intersections,
    mesh_face,
    mesh_faces_parallel,
    mesh_solids,
    mesh_volume,
    set_scoped_thread_count,
    set_thread_count,
    surface_enclosed_volume,
    tet_mesh_volume,
)

__all__ = [
    "CadModel",
    "EdgeInput",
    "FaceInput",
    "FaceOutput",
    "VolumeInput",
    "VolumeOutput",
    "find_solid_overlaps",
    "find_solid_self_intersections",
    "mesh_face",
    "mesh_faces_parallel",
    "mesh_solids",
    "mesh_volume",
    "set_scoped_thread_count",
    "set_thread_count",
    "surface_enclosed_volume",
    "tet_mesh_volume",
]
