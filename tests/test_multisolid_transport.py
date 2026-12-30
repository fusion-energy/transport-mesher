"""CI gate: MULTI-SOLID imprinted assemblies transport with lost=0.

The single-solid transport smoke never exercises the machinery where
the 2026-06 production leaks actually lived: imprinting, shared faces
with single-storage blanking, surface-sense bookkeeping across solids,
and thin nested gaps. This test transports a 3-solid nested-cylinder +
touching-box assembly through DAGMC and requires zero lost particles.

Zero-config nuclear data (the bundled He4 library), same as
test_transport_check.
"""
import cadquery as cq
import pytest

openmc = pytest.importorskip("openmc")


def test_multisolid_imprinted_assembly_lost_zero(tmp_path):
    from cad_to_dagmc import vertices_to_h5m

    from transport_mesher.cad import SolidConfig, mesh_assembly
    from transport_mesher.transport_check import check_transport_readiness

    # Inner cylinder inside a hollow shell (shared curved faces after
    # imprint, thin radial gap), plus a box touching the shell laterally
    # (shared planar patch).
    inner = cq.Workplane().cylinder(10, 3).val()
    shell = (cq.Workplane().cylinder(10, 5)
             .cut(cq.Workplane().cylinder(10, 3))).val()
    box = cq.Workplane().transformed(offset=(10, 0, 0)).box(10, 12, 10).val()

    asm = cq.Assembly()
    asm.add(inner, name="s0")
    asm.add(shell, name="s1")
    asm.add(box, name="s2")

    names = ["s0", "s1", "s2"]
    r = mesh_assembly(
        asm,
        solid_config=[SolidConfig(n, tolerance=0.05, angular_tolerance=0.1)
                      for n in names],
        imprint="partial",
        check=False,
    )
    h5m = str(tmp_path / "multisolid.h5m")
    vertices_to_h5m(
        vertices=r["vertices"],
        triangles_by_solid_by_face=r["triangles_by_solid_by_face"],
        material_tags=[f"m{i}" for i in range(len(names))],
        h5m_filename=h5m,
    )

    report = check_transport_readiness(h5m, total_number_of_particles=20000)
    assert report["lost"] == 0, (
        f"multi-solid assembly lost {report['lost']} particles: "
        f"{report['lost_positions'][:5]}"
    )


def test_overlapping_mesh_is_invisible_to_lost_particle_counting(tmp_path):
    """DAGMC loses nothing on a 50%-overlapped mesh. That is the whole point.

    Two cubes meshed separately and combined so their meshes interpenetrate over
    half their volume -- as broken as inter-solid geometry gets. Firing 40k
    particles through it, DAGMC lost ZERO. The particles are not lost, they are
    silently transported in whichever material the sense lookup happened to
    hand back, and nothing reports it.

    So "the transport check found no lost particles" does not mean the geometry
    is sound, and this class of defect cannot be found by looking for losses at
    all. The deterministic overlap check flags it immediately, which is why it
    is a check rather than a suggestion to go and run transport.

    The assertion is the claim actually being made -- that `exposure` bounds the
    lost fraction from above, since a mis-tracked particle may be lost or may be
    quietly mis-materialised. If DAGMC ever does start losing particles here the
    test still holds, and the deterministic check still found it first.
    """
    from cad_to_dagmc import vertices_to_h5m

    from transport_mesher.cad import mesh_assembly
    from transport_mesher.transport_check import (
        check_solid_overlaps,
        check_transport_readiness,
    )

    def mesh_one(shape):
        asm = cq.Assembly()
        asm.add(shape, name="s")
        return mesh_assembly(asm, material_tags=["s"], check=False)

    side = 10.0
    a = mesh_one(cq.Workplane().box(side, side, side).val())
    b = mesh_one(
        cq.Workplane().transformed(offset=(side / 2, 0, 0))
        .box(side, side, side).val()
    )
    verts = [[float(x) for x in p] for p in a["vertices"]]
    offset = len(verts)
    verts += [[float(x) for x in p] for p in b["vertices"]]
    faces_a = next(iter(a["triangles_by_solid_by_face"].values()))
    faces_b = next(iter(b["triangles_by_solid_by_face"].values()))
    next_fid = max(faces_a, default=0) + 1
    tbsbf = {
        1: {fid: [[int(i) for i in t] for t in tris] for fid, tris in faces_a.items()},
        2: {next_fid + fid: [[int(i) + offset for i in t] for t in tris]
            for fid, tris in faces_b.items()},
    }

    report = check_solid_overlaps(verts, tbsbf)
    assert not report["clean"], "the deterministic check must flag this"
    exposure = report["worst_exposure"]
    assert exposure > 0.01, report["overlaps"]

    h5m = str(tmp_path / "overlapping.h5m")
    vertices_to_h5m(vertices=verts, triangles_by_solid_by_face=tbsbf,
                    material_tags=["m0", "m1"], h5m_filename=h5m)
    transport = check_transport_readiness(h5m, total_number_of_particles=20000)

    assert transport["lost_fraction"] <= exposure, (
        f"lost fraction {transport['lost_fraction']:.3e} exceeds the estimated "
        f"affected fraction {exposure:.3e}"
    )
