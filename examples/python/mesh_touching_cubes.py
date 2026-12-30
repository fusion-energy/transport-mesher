"""
CadQuery -> transport-mesher surface mesh -> DAGMC h5m: two touching cubes.

Two touching cubes, imprinted so that they share
one face.  Uses ``mesh_assembly`` for proper shared-face tracking
and produces a DAGMC h5m file via ``vertices_to_h5m``.

Requirements:
    pip install cadquery transport-mesher cad-to-dagmc
"""

import cadquery as cq
from cad_to_dagmc import vertices_to_h5m
from dagmc_h5m_file_inspector import convert_h5m_to_vtkhdf

from transport_mesher.cad import SolidConfig, mesh_assembly

# -- Geometry ---------------------------------------------------------------
# Two adjacent cubes sharing a face.  After imprinting, the shared
# interface is meshed once and referenced by both volumes.

assembly = cq.Assembly()
assembly.add(
    cq.Workplane("XY").box(10, 10, 10).translate((5, 0, 0)),
    name="left_cube",
)
assembly.add(
    cq.Workplane("XY").box(10, 10, 10).translate((15, 0, 0)),
    name="right_cube",
)

# -- Mesh and export --------------------------------------------------------

result = mesh_assembly(
    assembly,
    solid_config=[
        SolidConfig("left_cube", tolerance=0.1),
        SolidConfig("right_cube", tolerance=0.1),
    ],
    imprint="partial",
    imprint_threads=1,  # Limit imprint RAM without limiting subsequent meshing.
)

vertices_to_h5m(
    vertices=result["vertices"],
    triangles_by_solid_by_face=result["triangles_by_solid_by_face"],
    material_tags=result["material_tags"],
    h5m_filename="two_cubes.h5m",
)

vtk_filename = convert_h5m_to_vtkhdf("two_cubes.h5m")

# Print summary
tris_map = result["triangles_by_solid_by_face"]
total_tris = sum(
    len(t)
    for faces in tris_map.values()
    for t in faces.values()
)

# Find shared faces
all_face_ids = {}
for solid_id, faces in tris_map.items():
    for face_id in faces:
        all_face_ids.setdefault(face_id, []).append(solid_id)
shared = {fid: sids for fid, sids in all_face_ids.items() if len(sids) > 1}

print("two_cubes.h5m:")
print(f"  Vertices: {len(result['vertices'])}")
print(f"  Solids:   {len(tris_map)}")
print(f"  Faces:    {len(all_face_ids)}")
print(f"  Shared:   {len(shared)} faces {dict(shared)}")
print(f"  Triangles: {total_tris}")
for solid_id, faces in sorted(tris_map.items()):
    n = sum(len(t) for t in faces.values())
    print(f"    solid {solid_id} ({result['material_tags'][solid_id - 1]}): {len(faces)} faces, {n} tris")
print(f"  VTKHDF:   {vtk_filename}")
