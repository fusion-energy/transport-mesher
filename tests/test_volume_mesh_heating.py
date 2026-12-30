"""Heating-consistency test: unstructured-mesh heating SUM == material heating.

A combined surface+volume mesh is run in OpenMC with a box volume source over
the bounding box (Beryllium). The total heating tallied on the unstructured
tet mesh must equal the heating tallied with a material filter over the same
solid, to within 3x the combined Monte-Carlo standard error.

Needs OpenMC with DAGMC AND a heating-capable cross-section library (set
OPENMC_CROSS_SECTIONS). Skips otherwise, so it does not run in a CI that only
has the bundled neutron-only library.
"""
import os

import numpy as np
import pytest

openmc = pytest.importorskip("openmc")

pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENMC_CROSS_SECTIONS"),
    reason="needs a heating-capable cross-section library (OPENMC_CROSS_SECTIONS)",
)


def _write_vtk_tets(verts, tets, path):
    V = np.asarray(verts, float)
    with open(path, "w") as f:
        f.write("# vtk DataFile Version 3.0\ntets\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {len(V)} double\n")
        for p in V:
            f.write(f"{p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")
        f.write(f"CELLS {len(tets)} {len(tets)*5}\n")
        for t in tets:
            f.write(f"4 {t[0]} {t[1]} {t[2]} {t[3]}\n")
        f.write(f"CELL_TYPES {len(tets)}\n")
        f.writelines("10\n" for _ in tets)


def test_unstructured_heating_sum_equals_material_heating(tmp_path):
    import model_benchmark_zoo as zoo
    from transport_mesher.cad import mesh_assembly
    from cad_to_dagmc import vertices_to_h5m

    r = mesh_assembly(zoo.Cuboid().cadquery_assembly(), material_tags=["mat_0"],
                      tet_volumes=["mat_0"], target_edge_length=2.0, check=False)
    td = r["tet_data"][1]
    vtk = str(tmp_path / "cuboid.vtk")
    _write_vtk_tets(td["vertices"], td["tetrahedra"], vtk)

    h5m = str(tmp_path / "cuboid.h5m")
    vertices_to_h5m(vertices=r["vertices"],
                    triangles_by_solid_by_face=r["triangles_by_solid_by_face"],
                    material_tags=["mat_0"], h5m_filename=h5m)

    V = np.asarray(r["vertices"], float)
    ll, ur = V.min(0).tolist(), V.max(0).tolist()

    mat = openmc.Material(name="mat_0"); mat.add_element("Be", 1.0)
    mat.set_density("g/cm3", 0.1)
    univ = openmc.DAGMCUniverse(h5m).bounded_universe()
    umesh = openmc.UnstructuredMesh(vtk, library="moab")

    t_mat = openmc.Tally(name="mat")
    t_mat.filters = [openmc.MaterialFilter([mat])]; t_mat.scores = ["heating"]
    t_mesh = openmc.Tally(name="mesh")
    t_mesh.filters = [openmc.MeshFilter(umesh)]; t_mesh.scores = ["heating"]

    s = openmc.Settings()
    s.run_mode = "fixed source"; s.batches = 10; s.particles = 20000
    s.source = openmc.IndependentSource(
        space=openmc.stats.Box(ll, ur),
        energy=openmc.stats.Discrete([14.06e6], [1.0]))

    model = openmc.Model(geometry=openmc.Geometry(univ),
                         materials=openmc.Materials([mat]), settings=s,
                         tallies=openmc.Tallies([t_mat, t_mesh]))
    sp_path = model.run(cwd=str(tmp_path), output=False)

    with openmc.StatePoint(sp_path) as sp:
        tm = sp.get_tally(name="mat"); tu = sp.get_tally(name="mesh")
        mat_h = float(tm.mean.sum())
        mat_sd = float(np.sqrt((tm.std_dev ** 2).sum()))
        mesh_h = float(tu.mean.sum())
        mesh_sd = float(np.sqrt((tu.std_dev ** 2).sum()))

    assert mat_h > 0, "no heating tallied: source/material issue"
    three_sigma = 3.0 * np.sqrt(mat_sd ** 2 + mesh_sd ** 2)
    assert abs(mat_h - mesh_h) <= three_sigma, (
        f"unstructured-mesh heating sum {mesh_h:.4e} vs material heating "
        f"{mat_h:.4e}: diff {abs(mat_h-mesh_h):.2e} > 3sigma {three_sigma:.2e}"
    )
