"""Two adjacent cubes: one surface-only, one with tet mesh.

Uses mesh_assembly with tet_volumes to handle everything in one pass:
imprinting, surface meshing, selective tet meshing, shared face handling.

Output files:
  - two_cubes.h5m        : DAGMC surface mesh (both cubes, no duplicates)
  - two_cubes.vtkhdf     , same, converted for ParaView
  - cube_b_tets.vtk      : tet mesh of cube B (for OpenMC tally)
"""

import cadquery as cq
from transport_mesher.cad import SolidConfig, mesh_assembly
from cad_to_dagmc.core import vertices_to_h5m
from dagmc_h5m_file_inspector import convert_h5m_to_vtkhdf


# --- Build assembly ---
side = 2.0
assy = cq.Assembly()
assy.add(cq.Workplane("XY").box(side, side, side).translate((0, 0, 0)), name="left")
assy.add(cq.Workplane("XY").box(side, side, side).translate((side, 0, 0)), name="right")

# --- Mesh: surface for left, surface + tets for right ---
result = mesh_assembly(
    assy,
    solid_config=[
        SolidConfig("left", tolerance=0.1, angular_tolerance=0.5),
        SolidConfig("right", tolerance=0.1, angular_tolerance=0.5, target_edge_length=0.5),
    ],
)

# Print stats
n_tris_a = sum(len(t) for t in result["triangles_by_solid_by_face"].get(1, {}).values())
n_tris_b = sum(len(t) for t in result["triangles_by_solid_by_face"].get(2, {}).values())
print(f"Cube A surface: {n_tris_a} tris")
print(f"Cube B surface: {n_tris_b} tris (fine, for tet mesh)")
if "tet_data" in result:
    for sid, td in result["tet_data"].items():
        print(f"Solid {sid} tets: {len(td['tetrahedra'])}")

# --- Write DAGMC h5m ---
h5m_file = vertices_to_h5m(
    vertices=result["vertices"],
    triangles_by_solid_by_face=result["triangles_by_solid_by_face"],
    material_tags=result["material_tags"],
    h5m_filename="two_cubes.h5m",
)
convert_h5m_to_vtkhdf("two_cubes.h5m", "two_cubes.vtkhdf")

# --- Write tet VTK ---
def write_vtk_tets(filename, vertices, tetrahedra):
    with open(filename, "w") as f:
        f.write("# vtk DataFile Version 2.0\nVolume mesh\nASCII\n")
        f.write("DATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {len(vertices)} double\n")
        for v in vertices:
            f.write(f"{v[0]} {v[1]} {v[2]}\n")
        n = len(tetrahedra)
        f.write(f"CELLS {n} {n * 5}\n")
        for t in tetrahedra:
            f.write(f"4 {t[0]} {t[1]} {t[2]} {t[3]}\n")
        f.write(f"CELL_TYPES {n}\n")
        for _ in range(n):
            f.write("10\n")

if "tet_data" in result:
    td = list(result["tet_data"].values())[0]
    write_vtk_tets("cube_b_tets.vtk", td["vertices"], td["tetrahedra"])
    print(f"\nTet mesh: cube_b_tets.vtk ({len(td['tetrahedra'])} tets)")

print("\nparaview two_cubes.vtkhdf cube_b_tets.vtk")
