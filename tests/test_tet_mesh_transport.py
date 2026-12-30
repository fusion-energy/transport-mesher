"""CI test: a tet (volume) mesh works as an OpenMC unstructured-mesh tally.

The volume-mesh analogue of ``test_transport_check`` (which exercises the
*surface* mesh in DAGMC transport). Here we:

1. tet-mesh a solid and write it to a legacy VTK unstructured grid,
2. enclose it in a large CSG sphere filled with the bundled He4 neutron
   material (vacuum boundary),
3. run a fixed-source transport, and
4. tally flux on the tet mesh via an OpenMC ``UnstructuredMesh`` (library
   ``"moab"``, which reads the VTK file directly).

Using a CSG sphere as the container means transport itself can never lose a
particle, so the test isolates one question: *does the tetrahedral mesh load
and score correctly as an unstructured-mesh tally?* A valid tet mesh produces
a non-zero flux in every reachable element and exactly one tally bin per tet.

``test_moab_element_volumes_are_positive`` covers the second half of that: MOAB
computes a SIGNED tet volume, so a negatively oriented tet reports a negative
element volume and every volume normalisation built on it (including OpenMC's
own ``UnstructuredMesh.write_data_to_vtk(volume_normalization=True)``) comes out
wrong, silently. That is the half DAGMC sees, and the reason
``mesh_volume`` enforces positive orientation at its output boundary.

Zero-config: uses the bundled He4 neutron library (data/cross_sections.xml),
so no external nuclear data is required. Needs OpenMC built with DAGMC/MOAB::

    python -m pip install --extra-index-url https://shimwell.github.io/wheels openmc
"""
import numpy as np
import pytest

openmc = pytest.importorskip("openmc")  # skip the module if OpenMC is absent


def _write_vtk_tets(verts, tets, path):
    """Write a legacy ASCII VTK unstructured grid of tetrahedra (VTK_TETRA=10)."""
    v = np.asarray(verts, float)
    with open(path, "w") as f:
        f.write("# vtk DataFile Version 3.0\ntets\nASCII\n"
                "DATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {len(v)} double\n")
        for p in v:
            f.write(f"{p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")
        f.write(f"CELLS {len(tets)} {len(tets) * 5}\n")
        for t in tets:
            f.write(f"4 {t[0]} {t[1]} {t[2]} {t[3]}\n")
        f.write(f"CELL_TYPES {len(tets)}\n")
        f.writelines("10\n" for _ in tets)


def test_tet_mesh_unstructured_tally_transport(tmp_path):
    """A tet mesh must load as a MOAB unstructured mesh and score flux in
    transport, with one tally bin per tetrahedron and a positive total."""
    import model_benchmark_zoo as zoo
    from transport_mesher.cad import mesh_assembly
    from transport_mesher.transport_check import _BUNDLED_XS, _CHECK_NUCLIDE

    # 1. Tet-mesh a solid and write the VTK.
    r = mesh_assembly(zoo.Cuboid().cadquery_assembly(), material_tags=["mat_0"],
                      tet_volumes=["mat_0"], target_edge_length=2.0, check=False)
    td = r["tet_data"][1]
    n_tets = len(td["tetrahedra"])
    assert n_tets > 0, "no tetrahedra produced"
    vtk = str(tmp_path / "cuboid.vtk")
    _write_vtk_tets(td["vertices"], td["tetrahedra"], vtk)

    # 2. Large CSG sphere enclosing the bounding box, filled with He4.
    v = np.asarray(r["vertices"], float)
    center = v.mean(0)
    radius = float(np.linalg.norm(v.max(0) - v.min(0)))  # comfortably > bbox

    mat = openmc.Material(name="he")
    mat.add_nuclide(_CHECK_NUCLIDE, 1.0)
    mat.set_density("g/cm3", 0.1)
    mats = openmc.Materials([mat])
    mats.cross_sections = _BUNDLED_XS

    sphere = openmc.Sphere(x0=center[0], y0=center[1], z0=center[2],
                           r=radius, boundary_type="vacuum")
    cell = openmc.Cell(fill=mat, region=-sphere)
    geometry = openmc.Geometry([cell])

    # 3. Fixed source at the centre (inside the tet region).
    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.batches = 5
    settings.particles = 4000
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Point(center.tolist()),
        energy=openmc.stats.Discrete([14.06e6], [1.0]))

    # 4. Unstructured-mesh flux tally reading the VTK tet mesh.
    umesh = openmc.UnstructuredMesh(vtk, library="moab")
    tally = openmc.Tally(name="mesh")
    tally.filters = [openmc.MeshFilter(umesh)]
    tally.scores = ["flux"]

    model = openmc.Model(geometry=geometry, materials=mats, settings=settings,
                         tallies=openmc.Tallies([tally]))
    sp_path = model.run(cwd=str(tmp_path), output=False)

    with openmc.StatePoint(sp_path) as sp:
        t = sp.get_tally(name="mesh")
        mean = np.asarray(t.mean).ravel()

    # One tally bin per tetrahedron: confirms the whole mesh loaded.
    assert mean.size == n_tets, (
        f"unstructured tally has {mean.size} bins but the mesh has {n_tets} "
        f"tets: the VTK did not load fully as a MOAB mesh"
    )
    # The source sits in the mesh, so the total tallied flux must be positive.
    assert float(mean.sum()) > 0.0, (
        "unstructured-mesh flux tally scored nothing: the tet mesh was not "
        "tallied during transport"
    )
    # No element may be negative (a sign of a corrupt/degenerate mesh).
    assert float(mean.min()) >= 0.0, "negative flux in a tet: corrupt mesh"


def _unit_cube_boundary(s):
    """Closed, outward-wound triangulated cube of side ``s`` at the origin.

    Built here rather than via CAD so this test needs neither cadquery nor
    ``model_benchmark_zoo``: the question it asks is about the tets, not about
    how the boundary was produced.
    """
    verts = [
        [0.0, 0.0, 0.0], [s, 0.0, 0.0], [s, s, 0.0], [0.0, s, 0.0],
        [0.0, 0.0, s], [s, 0.0, s], [s, s, s], [0.0, s, s],
    ]
    tris = [
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ]
    return verts, tris


def test_moab_element_volumes_are_positive(tmp_path):
    """MOAB's element volumes must all be positive and sum to the analytic
    volume, and the mesh tally must agree with a CSG tally over the same solid.

    MOAB reports a SIGNED tet volume, so this is the assertion that ties the
    mesher's positive-orientation guarantee to something a DAGMC
    consumer can actually observe. Measured on a mesh whose orientation passes
    were disabled: OpenMC and MOAB accepted it without a word and the raw
    track-length tally was unchanged to 1e-13, but 1724 of 3874 elements
    reported a negative volume and the total came out 251.3 instead of 1000,
    which turns every volume-normalised flux density in those elements
    negative.
    """
    from transport_mesher import VolumeInput, mesh_volume
    from transport_mesher.transport_check import _BUNDLED_XS, _CHECK_NUCLIDE

    side = 10.0
    analytic_volume = side ** 3
    centre = (side / 2, side / 2, side / 2)

    bv, bt = _unit_cube_boundary(side)
    out = mesh_volume(VolumeInput(bv, bt, 2.0))
    verts = np.vstack([np.asarray(bv, float),
                       np.asarray(out.interior_vertices, float)])
    tets = np.asarray(out.tetrahedra, dtype=np.int64)
    assert len(tets) > 0, "no tetrahedra produced"

    vtk = str(tmp_path / "cube.vtk")
    _write_vtk_tets(verts, tets, vtk)

    mat = openmc.Material(name="he")
    mat.add_nuclide(_CHECK_NUCLIDE, 1.0)
    mat.set_density("g/cm3", 0.1)
    mats = openmc.Materials([mat])
    mats.cross_sections = _BUNDLED_XS

    sphere = openmc.Sphere(x0=centre[0], y0=centre[1], z0=centre[2],
                           r=3 * side, boundary_type="vacuum")
    box = openmc.model.RectangularParallelepiped(0, side, 0, side, 0, side)
    inner = openmc.Cell(fill=mat, region=-box, name="cube")
    outer = openmc.Cell(fill=mat, region=-sphere & +box)
    geometry = openmc.Geometry([inner, outer])

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.batches = 10
    settings.particles = 4000
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Point(centre),
        energy=openmc.stats.Discrete([14.06e6], [1.0]))

    umesh = openmc.UnstructuredMesh(vtk, library="moab")
    mesh_tally = openmc.Tally(name="mesh")
    mesh_tally.filters = [openmc.MeshFilter(umesh)]
    mesh_tally.scores = ["flux"]

    csg_tally = openmc.Tally(name="csg")
    csg_tally.filters = [openmc.CellFilter([inner])]
    csg_tally.scores = ["flux"]

    model = openmc.Model(geometry=geometry, materials=mats, settings=settings,
                         tallies=openmc.Tallies([mesh_tally, csg_tally]))
    sp_path = model.run(cwd=str(tmp_path), output=False)

    with openmc.StatePoint(sp_path) as sp:
        mesh_mean = np.asarray(sp.get_tally(name="mesh").mean).ravel()
        mesh_std = np.asarray(sp.get_tally(name="mesh").std_dev).ravel()
        csg_mean = float(np.asarray(sp.get_tally(name="csg").mean).ravel()[0])
        csg_std = float(np.asarray(sp.get_tally(name="csg").std_dev).ravel()[0])
        volumes = np.asarray(list(sp.meshes.values())[0].volumes, float).ravel()

    n_negative = int((volumes < 0).sum())
    assert n_negative == 0, (
        f"MOAB reports a negative volume for {n_negative} of {volumes.size} "
        f"elements, so those tets reached it negatively oriented; every volume "
        f"normalisation over them (openmc's own included) flips sign silently"
    )
    assert volumes.sum() == pytest.approx(analytic_volume, rel=1e-6), (
        f"MOAB total mesh volume {volumes.sum():.4f} != analytic "
        f"{analytic_volume:.4f}; a signed-volume cancellation from mixed tet "
        f"orientation looks exactly like this"
    )

    # The mesh tally must reproduce a CSG tally over the same solid. Both are
    # track-length estimators of the same quantity, so compare on combined
    # sigma rather than on a percentage.
    total = float(mesh_mean.sum())
    total_sigma = float(np.sqrt((mesh_std ** 2).sum()))
    z = (total - csg_mean) / np.sqrt(total_sigma ** 2 + csg_std ** 2)
    assert abs(z) < 4.0, (
        f"tet-mesh total flux {total:.6f} +/- {total_sigma:.3e} disagrees with "
        f"the CSG cell tally {csg_mean:.6f} +/- {csg_std:.3e} (z = {z:+.2f})"
    )
