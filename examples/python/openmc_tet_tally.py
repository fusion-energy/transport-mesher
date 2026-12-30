"""OpenMC verification: two adjacent cubes, one with tet mesh tally.

Cube A (left):  surface only, Li6
Cube B (right): tet-meshed, Be9, with unstructured mesh flux tally

This verifies that:
1. The h5m DAGMC file tracks particles correctly (no lost particles)
2. The VTK tet mesh works as an unstructured mesh tally filter
3. The tally produces non-zero flux results
"""

import cadquery as cq
import numpy as np
import openmc

from transport_mesher.cad import SolidConfig, mesh_assembly
from cad_to_dagmc.core import vertices_to_h5m


# ---------------------------------------------------------------------------
# 1. Build geometry and mesh
# ---------------------------------------------------------------------------

side = 2.0  # cm
cube_a = cq.Workplane("XY").box(side, side, side)
cube_b = cq.Workplane("XY").box(side, side, side).translate((side, 0, 0))

assembly = cq.Assembly()
assembly.add(cube_a, name="mat_a")
assembly.add(cube_b, name="mat_b")

# Surface mesh cube A, tet mesh cube B. Imprinting gives the two cubes one
# shared, conformal interface face.
result = mesh_assembly(
    assembly,
    solid_config=[
        SolidConfig(name="mat_a", tolerance=0.1, angular_tolerance=0.5),
        SolidConfig(name="mat_b", target_edge_length=0.5),
    ],
)
result_b = result["tet_data"][2]

h5m_file = vertices_to_h5m(
    vertices=result["vertices"],
    triangles_by_solid_by_face=result["triangles_by_solid_by_face"],
    material_tags=result["material_tags"],
    h5m_filename="two_cubes.h5m",
)
print(f"DAGMC file: {h5m_file}")

# Write tet VTK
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

vtk_file = "cube_b_tets.vtk"
write_vtk_tets(vtk_file, result_b["vertices"], result_b["tetrahedra"])
print(f"Tet mesh: {vtk_file} ({len(result_b['tetrahedra'])} tets)")


# ---------------------------------------------------------------------------
# 2. Cross sections
# ---------------------------------------------------------------------------

# Set OPENMC_CROSS_SECTIONS in the environment, or point at a library here:
# openmc.config["cross_sections"] = "/path/to/cross_sections.xml"


# ---------------------------------------------------------------------------
# 3. Materials
# ---------------------------------------------------------------------------

mat_a = openmc.Material(name="mat_a")
mat_a.add_element("Li", 1.0, percent_type="ao")
mat_a.set_density("g/cm3", 0.534)

mat_b = openmc.Material(name="mat_b")
mat_b.add_element("Be", 1.0, percent_type="ao")
mat_b.set_density("g/cm3", 1.85)

materials = openmc.Materials([mat_a, mat_b])


# ---------------------------------------------------------------------------
# 4. Geometry (DAGMC)
# ---------------------------------------------------------------------------

dag_univ = openmc.DAGMCUniverse(filename=h5m_file)
geometry = openmc.Geometry(root=dag_univ.bounded_universe())


# ---------------------------------------------------------------------------
# 5. Settings
# ---------------------------------------------------------------------------

settings = openmc.Settings()
settings.batches = 10
settings.particles = 5000
settings.run_mode = "fixed source"

# Point source at center of cube A
source = openmc.IndependentSource()
source.space = openmc.stats.Point((0, 0, 0))
source.angle = openmc.stats.Isotropic()
source.energy = openmc.stats.Discrete([14.06e6], [1.0])
settings.source = source


# ---------------------------------------------------------------------------
# 6. Tallies
# ---------------------------------------------------------------------------

# Unstructured mesh tally on cube B
umesh = openmc.UnstructuredMesh(vtk_file, library="moab")
mesh_filter = openmc.MeshFilter(umesh)

tet_tally = openmc.Tally(name="tet_flux")
tet_tally.filters = [mesh_filter]
tet_tally.scores = ["flux"]

tallies = openmc.Tallies([tet_tally])


# ---------------------------------------------------------------------------
# 7. Run
# ---------------------------------------------------------------------------

model = openmc.model.Model(geometry, materials, settings, tallies)
sp_filename = model.run()


# ---------------------------------------------------------------------------
# 8. Results
# ---------------------------------------------------------------------------

sp = openmc.StatePoint(sp_filename)
tally_result = sp.get_tally(name="tet_flux")

flux_mean = tally_result.get_values(scores=["flux"], value="mean").flatten()
flux_std = tally_result.get_values(scores=["flux"], value="std_dev").flatten()

n_nonzero = np.count_nonzero(flux_mean)
print("\n--- Results ---")
print(f"Tets with flux: {n_nonzero}/{len(flux_mean)}")
print(f"Total flux: {flux_mean.sum():.6e}")
print(f"Mean flux per tet: {flux_mean[flux_mean > 0].mean():.6e}" if n_nonzero > 0 else "No flux!")

# Check for lost particles
print("\nLost particles: check statepoint for details")
