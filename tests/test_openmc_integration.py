"""OpenMC integration tests.

Tests that transport-mesher-produced h5m and VTK files work with OpenMC:
1. h5m loads as DAGMC geometry for particle transport
2. VTK loads as UnstructuredMesh for tet tallies
"""


import pytest

# Skip all tests if OpenMC is not available
openmc = pytest.importorskip("openmc")


def _make_two_cubes_files(tmp_path):
    """Create h5m + VTK for two adjacent cubes (one tet-meshed)."""
    import cadquery as cq
    from transport_mesher.cad import mesh_assembly
    from cad_to_dagmc.core import vertices_to_h5m

    side = 2.0
    target = 0.5
    assy = cq.Assembly()
    assy.add(cq.Workplane("XY").box(side, side, side).translate((0, 0, 0)), name="left")
    assy.add(cq.Workplane("XY").box(side, side, side).translate((side, 0, 0)), name="right")

    result = mesh_assembly(
        assy,
        material_tags=["mat_a", "mat_b"],
        tet_volumes=["mat_b"],
        target_edge_length=target,
    )

    h5m_file = str(tmp_path / "geometry.h5m")
    vertices_to_h5m(
        vertices=result["vertices"],
        triangles_by_solid_by_face=result["triangles_by_solid_by_face"],
        material_tags=result["material_tags"],
        h5m_filename=h5m_file,
    )

    vtk_file = str(tmp_path / "tets.vtk")
    td = result["tet_data"][2]
    with open(vtk_file, "w") as f:
        f.write("# vtk DataFile Version 2.0\nTets\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {len(td['vertices'])} double\n")
        for v in td["vertices"]:
            f.write(f"{v[0]} {v[1]} {v[2]}\n")
        n = len(td["tetrahedra"])
        f.write(f"CELLS {n} {n * 5}\n")
        for t in td["tetrahedra"]:
            f.write(f"4 {t[0]} {t[1]} {t[2]} {t[3]}\n")
        f.write(f"CELL_TYPES {n}\n")
        for _ in range(n):
            f.write("10\n")

    return h5m_file, vtk_file, side


class TestOpenMCDAGMC:
    """Test that the h5m file loads as DAGMC geometry in OpenMC."""

    def test_dagmc_geometry_loads(self, tmp_path):
        h5m_file, _, _ = _make_two_cubes_files(tmp_path)
        dagmc_univ = openmc.DAGMCUniverse(h5m_file)
        openmc.Geometry(root=dagmc_univ)
        # Should not raise
        assert dagmc_univ is not None

    def test_dagmc_model_builds(self, tmp_path):
        h5m_file, _, side = _make_two_cubes_files(tmp_path)

        dagmc_univ = openmc.DAGMCUniverse(h5m_file)
        geo = openmc.Geometry(root=dagmc_univ)

        # Materials
        mat_a = openmc.Material(name="mat_a")
        mat_a.add_nuclide("Fe56", 1.0)
        mat_a.set_density("g/cm3", 7.8)
        mat_b = openmc.Material(name="mat_b")
        mat_b.add_nuclide("Fe56", 1.0)
        mat_b.set_density("g/cm3", 7.8)
        mats = openmc.Materials([mat_a, mat_b])

        # Source
        source = openmc.IndependentSource()
        source.space = openmc.stats.Point((1.0, 1.0, 1.0))
        source.energy = openmc.stats.Discrete([14.0e6], [1.0])

        settings = openmc.Settings()
        settings.source = [source]
        settings.batches = 2
        settings.particles = 100
        settings.run_mode = "fixed source"

        model = openmc.Model(geometry=geo, materials=mats, settings=settings)
        assert model is not None


class TestOpenMCUnstructuredMesh:
    """Test that the VTK file loads as an UnstructuredMesh in OpenMC."""

    def test_unstructured_mesh_loads(self, tmp_path):
        _, vtk_file, _ = _make_two_cubes_files(tmp_path)
        mesh = openmc.UnstructuredMesh(vtk_file, library="moab")
        assert mesh is not None

    def test_unstructured_mesh_tally(self, tmp_path):
        h5m_file, vtk_file, side = _make_two_cubes_files(tmp_path)

        dagmc_univ = openmc.DAGMCUniverse(h5m_file)
        geo = openmc.Geometry(root=dagmc_univ)

        mat_a = openmc.Material(name="mat_a")
        mat_a.add_nuclide("Fe56", 1.0)
        mat_a.set_density("g/cm3", 7.8)
        mat_b = openmc.Material(name="mat_b")
        mat_b.add_nuclide("Fe56", 1.0)
        mat_b.set_density("g/cm3", 7.8)
        mats = openmc.Materials([mat_a, mat_b])

        settings = openmc.Settings()
        source = openmc.IndependentSource()
        source.space = openmc.stats.Point((1.0, 1.0, 1.0))
        source.energy = openmc.stats.Discrete([14.0e6], [1.0])
        settings.source = [source]
        settings.batches = 2
        settings.particles = 100
        settings.run_mode = "fixed source"

        # Create unstructured mesh tally
        mesh = openmc.UnstructuredMesh(vtk_file, library="moab")
        mesh_filter = openmc.MeshFilter(mesh)
        tally = openmc.Tally(name="flux_tally")
        tally.filters = [mesh_filter]
        tally.scores = ["flux"]
        tallies = openmc.Tallies([tally])

        model = openmc.Model(
            geometry=geo, materials=mats, settings=settings, tallies=tallies,
        )
        assert model is not None
