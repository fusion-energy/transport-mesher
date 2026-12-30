"""Mesh a box, a cylinder and a filleted box, each to a DAGMC file.

Flat faces get as few triangles as their outline allows, and curved faces as
many as the tolerances need.

    pip install cadquery transport-mesher cad_to_dagmc
"""

import cadquery as cq
from cad_to_dagmc import vertices_to_h5m

from transport_mesher.cad import mesh_shape

shapes = {
    "box": cq.Workplane().box(10, 10, 10),
    "cylinder": cq.Workplane().cylinder(10, 5),
    "filleted_box": cq.Workplane().box(10, 10, 10).edges("|Z").fillet(2),
}

for name, shape in shapes.items():
    mesh = mesh_shape(shape.val(), "steel", tolerance=0.1, angular_tolerance=0.1)
    vertices_to_h5m(
        vertices=mesh["vertices"],
        triangles_by_solid_by_face=mesh["triangles_by_solid_by_face"],
        material_tags=mesh["material_tags"],
        h5m_filename=f"{name}.h5m",
    )
    faces = mesh["triangles_by_solid_by_face"][1].values()
    print(f"{name}.h5m: {len(faces)} faces, {sum(map(len, faces))} triangles")
