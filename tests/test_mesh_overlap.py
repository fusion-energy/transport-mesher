"""Inter-solid mesh overlap detection (layer 1b).

DAGMC needs every point to belong to exactly one volume. The CAD-level check
rejects overlapping *input*; this catches overlapping *output*, which is a
different failure and survives a clean input. Faceting two near-tangent curved
surfaces can make them cross by about the chord tolerance where the solids only
touch, and meshes produced separately and combined -- a common workflow, and
what ``imprint=False`` amounts to -- have had nothing reconcile their surfaces.

The two layers are complementary, not redundant, and the zoo shows it both ways:
``OverlappingSpheres`` has overlapping CAD but a clean mesh, because imprinting
resolves the overlap into disjoint regions before meshing, so only the CAD check
sees it. Conversely nothing in the CAD can tell you two facetings will cross.

The false-positive tests carry more weight than the detection ones. A DAGMC
assembly is mostly contact: touching cuboids, nested spheres, concentric
cylinders, and a check that flags those is worse than no check, so the bulk of
this file is real zoo assemblies that must stay silent.
"""
import contextlib
import io

import cadquery as cq
import pytest

from transport_mesher.cad import mesh_assembly
from transport_mesher.transport_check import (
    _EXPOSURE_FLOOR,
    assess_mesh,
    check_solid_overlaps,
)

SIDE = 10.0


@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def _mesh(assembly, tags, **kw):
    with _quiet():
        return mesh_assembly(assembly, material_tags=tags, check=False, **kw)


def _zoo(name, n_solids, **kw):
    import model_benchmark_zoo as zoo

    return _mesh(getattr(zoo, name)().cadquery_assembly(),
                 [f"m{i}" for i in range(n_solids)], **kw)


def _offset_cubes(offset):
    a = cq.Workplane().box(SIDE, SIDE, SIDE).val()
    b = cq.Workplane().transformed(offset=(offset, 0, 0)).box(SIDE, SIDE, SIDE).val()
    asm = cq.Assembly()
    asm.add(a, name="s0")
    asm.add(b, name="s1")
    return asm


def _one_solid(shape):
    asm = cq.Assembly()
    asm.add(shape, name="s")
    return asm


def _combine(result_a, result_b):
    """Splice two single-solid meshes into one two-solid mesh.

    Handing ``mesh_assembly`` two overlapping solids is not a route to an
    overlapping mesh: the CAD-level check rejects overlapping input before
    meshing, whether or not imprinting is on, which is the correct behaviour and
    exactly what that check is for. Meshing each solid alone and splicing the
    results is how an overlapping mesh actually arises in practice -- parts
    meshed separately and combined -- and it reaches this layer without going
    through the CAD gate.

    Nothing is shared between the two, which is the point: no face is common, so
    no vertex is excluded and every feature of each is tested against the other.
    """
    verts = [[float(x) for x in p] for p in result_a["vertices"]]
    offset = len(verts)
    verts += [[float(x) for x in p] for p in result_b["vertices"]]

    faces_a = next(iter(result_a["triangles_by_solid_by_face"].values()))
    faces_b = next(iter(result_b["triangles_by_solid_by_face"].values()))
    next_fid = max(faces_a, default=0) + 1
    return {
        "vertices": verts,
        "triangles_by_solid_by_face": {
            1: {fid: [[int(i) for i in t] for t in tris]
                for fid, tris in faces_a.items()},
            2: {next_fid + fid: [[int(i) + offset for i in t] for t in tris]
                for fid, tris in faces_b.items()},
        },
    }


def _overlapping_cubes_mesh(offset):
    """Two cubes, the second offset along x, meshed separately and combined."""
    a = cq.Workplane().box(SIDE, SIDE, SIDE).val()
    b = cq.Workplane().transformed(offset=(offset, 0, 0)).box(SIDE, SIDE, SIDE).val()
    return _combine(_mesh(_one_solid(a), ["s"]), _mesh(_one_solid(b), ["s"]))


def _report(result):
    return check_solid_overlaps(result["vertices"],
                                result["triangles_by_solid_by_face"])


# ---------------------------------------------------------------------------
# False positives -- the regressions that matter most
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model,n_solids", [
    ("TwoTouchingCuboids", 2),
    ("ThreeTouchingCuboids", 3),
    ("NestedSphere", 2),
    ("SphereInBox", 2),
    ("ConcentricCylinders", 3),
    ("CylinderInBox", 2),
    ("FuelPinCell", 3),
])
def test_conformal_assemblies_report_no_overlap(model, n_solids):
    """Imprinted assemblies must stay silent.

    These are the shapes the check would wreck if it were wrong: planar contact,
    curved contact, and fully nested solids whose shells are separated only by
    the material between them.
    """
    report = _report(_zoo(model, n_solids))
    assert report["clean"], f"{model}: false positive {report['overlaps']}"


def test_touching_cubes_without_imprint_report_no_overlap():
    """Contact with no shared faces at all: every vertex of one lies exactly on
    the other's surface, and none of them is strictly inside."""
    report = _report(_mesh(_offset_cubes(SIDE), ["s0", "s1"], imprint=False))
    assert report["clean"], report["overlaps"]


def test_disjoint_solids_report_no_overlap():
    report = _report(_mesh(_offset_cubes(SIDE * 3), ["s0", "s1"], imprint=False))
    assert report["clean"], report["overlaps"]


def test_single_solid_reports_no_overlap():
    asm = cq.Assembly()
    asm.add(cq.Workplane().box(SIDE, SIDE, SIDE).val(), name="only")
    assert _report(_mesh(asm, ["only"]))["clean"]


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def test_overlapping_meshes_are_found_with_depth():
    """Half-overlapped cubes, meshed separately and combined so the overlap
    reaches the mesh. The deepest interior point is 5 from the nearest wall."""
    report = _report(_overlapping_cubes_mesh(SIDE / 2))
    assert not report["clean"]
    assert len(report["overlaps"]) == 1
    overlap = report["overlaps"][0]
    assert overlap["max_depth"] == pytest.approx(SIDE / 2, rel=0.05)
    assert overlap["exposure"] > 0.01, overlap


def test_coincident_cross_sections_need_the_face_probe():
    """Two cubes sharing y/z extents put NO vertex strictly inside the other.

    Every vertex and edge of each lies exactly on the other's surface, so the
    overlap is visible only through face interiors. Pinning it here stops the
    face probe being optimised away as redundant -- an axis-aligned duplicate of
    a part is an ordinary modelling slip, and without this probe a 50% overlap
    goes unreported.
    """
    overlap = _report(_overlapping_cubes_mesh(SIDE / 2))["overlaps"][0]
    assert overlap["inside_vertices"] == 0
    assert overlap["inside_faces"] > 0, overlap


def test_deeper_overlap_reports_greater_depth_and_exposure():
    shallow = _report(_overlapping_cubes_mesh(SIDE * 0.9))["overlaps"][0]
    deep = _report(_overlapping_cubes_mesh(SIDE * 0.3))["overlaps"][0]
    assert shallow["max_depth"] < deep["max_depth"]
    assert shallow["exposure"] < deep["exposure"]


def test_full_containment_is_found():
    """A solid inside another puts no vertex of the outer one inside the inner,
    so only the opposite direction sees it."""
    outer = cq.Workplane().box(SIDE, SIDE, SIDE).val()
    inner = cq.Workplane().box(SIDE / 2, SIDE / 2, SIDE / 2).val()
    report = _report(_combine(_mesh(_one_solid(outer), ["s"]),
                              _mesh(_one_solid(inner), ["s"])))
    assert not report["clean"], "a contained solid is doubly-claimed space"


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def test_assess_mesh_surfaces_the_overlap_as_a_warning():
    """``check=True`` picks this up through assess_mesh, like the other layers."""
    result = _overlapping_cubes_mesh(SIDE / 2)
    assessment = assess_mesh(result["vertices"], result["triangles_by_solid_by_face"])
    assert assessment["no_overlaps"] is False
    assert any("overlap" in w for w in assessment["warnings"]), assessment["warnings"]


def test_assess_mesh_stays_quiet_on_a_conformal_assembly():
    result = _zoo("TwoTouchingCuboids", 2)
    assessment = assess_mesh(result["vertices"], result["triangles_by_solid_by_face"])
    assert assessment["no_overlaps"] is True
    assert not any("overlap" in w for w in assessment["warnings"])


def test_warning_quantifies_rather_than_deferring_to_transport():
    """The message must carry depth and track fraction.

    The point of a deterministic check is that it answers the question instead
    of telling the reader to go run OpenMC: a clean lost-particle count does not
    certify the geometry, because a mis-tracked particle can be silently given
    the wrong material rather than lost.
    """
    result = _overlapping_cubes_mesh(SIDE / 2)
    warning = next(w for w in assess_mesh(
        result["vertices"], result["triangles_by_solid_by_face"])["warnings"]
        if "overlap" in w)
    assert "penetration" in warning
    assert "% of tracks" in warning


def test_exposure_floor_suppresses_negligible_overlaps():
    """Below the floor a defect is under the Monte Carlo noise of any real run.

    Checked against the reporting path rather than the detector: the detector
    still reports the geometry, the floor only decides what is worth saying.
    """
    result = _zoo("TwoTouchingCuboids", 2)
    assessment = assess_mesh(result["vertices"], result["triangles_by_solid_by_face"])
    for overlap in assessment["solid_overlaps"]["overlaps"]:
        if overlap["exposure"] < _EXPOSURE_FLOOR:
            assert not any(
                f"{overlap['solid_a']} and {overlap['solid_b']}" in w
                for w in assessment["warnings"]
            )


def test_results_are_deterministic():
    result = _overlapping_cubes_mesh(SIDE / 2)
    first = _report(result)
    second = _report(result)
    assert first == second
