"""Overlapping input CAD.

DAGMC requires every point to belong to exactly one volume, so two solids
sharing material is invalid however well it meshes. The failure is otherwise
silent in both of its forms: where imprint can resolve the overlap it hands the
shared material to one input and everything downstream passes, leaving a solid
quietly smaller than the CAD; where it cannot, the overlap survives into the
mesh and DAGMC tracks particles through doubly-claimed space.

Meshing always looks: it works out exactly what two solids share when their
meshes overlap at all, or when they fill one box. :func:`check_cad_overlaps`
works it out for every pair whose bounding boxes meet, without meshing.

The false-positive tests matter as much as the detection ones: touching solids
are the normal case for a DAGMC assembly, and a check that flags them is worse
than no check at all.
"""
import re
import math

import cadquery as cq
import pytest

from transport_mesher import CadModel
from transport_mesher.cad import (
    CadOverlap,
    OverlappingSolidsError,
    SolidConfig,
    check_cad_overlaps,
    mesh_assembly,
)
from transport_mesher.cad._overlaps import _figure, _percent
from transport_mesher.cad._step import step_of_assembly

SIDE = 10.0
RADIUS = 5.0


def two_cubes(offset):
    """Two ``SIDE`` cubes, the second shifted ``offset`` along x."""
    a = cq.Workplane().box(SIDE, SIDE, SIDE).val()
    b = cq.Workplane().transformed(offset=(offset, 0, 0)).box(SIDE, SIDE, SIDE).val()
    asm = cq.Assembly()
    asm.add(a, name="s0")
    asm.add(b, name="s1")
    return asm


def two_spheres(offset):
    """Two spheres -- a curved intersection with no coincident faces."""
    a = cq.Workplane().sphere(RADIUS).val()
    b = cq.Workplane().transformed(offset=(offset, 0, 0)).sphere(RADIUS).val()
    asm = cq.Assembly()
    asm.add(a, name="sphere_a")
    asm.add(b, name="sphere_b")
    return asm


def mesh(assembly, **kwargs):
    names = [part.name for _, part in assembly.traverse() if part.obj is not None]
    return mesh_assembly(
        assembly, solid_config=[SolidConfig(name) for name in names], **kwargs)


def check(assembly, **kwargs):
    return check_cad_overlaps(assembly, progress=False, **kwargs)


# ---------------------------------------------------------------------------
# Detection while meshing
# ---------------------------------------------------------------------------

def test_overlapping_cubes_raise():
    with pytest.raises(OverlappingSolidsError) as excinfo:
        mesh(two_cubes(offset=SIDE / 2))
    message = str(excinfo.value)
    assert "'s0' and 's1'" in message
    assert "Boolean-subtract" in message


def test_message_reports_the_exact_overlap_volume():
    """Half-overlapped cubes share exactly half of each: 500 cm³, 50% apiece.

    The number is what makes the error actionable -- it tells a real modelling
    mistake apart from a sliver without the reader having to go measure.
    """
    with pytest.raises(OverlappingSolidsError) as excinfo:
        mesh(two_cubes(offset=SIDE / 2))
    message = str(excinfo.value)
    assert "'s0' and 's1' overlap by 500 cm³ (50.0% of 's0', 50.0% of 's1')" in message
    # Not a layer: half of one cube sunk into the other.
    assert "contact surface" not in message
    assert "spanning 5 x 10 x 10 cm around (2.5, 0, 0)" in message


def test_fully_coincident_solids_raise():
    with pytest.raises(OverlappingSolidsError) as excinfo:
        mesh(two_cubes(offset=0.0))
    message = str(excinfo.value)
    assert "100.0% of 's0'" in message
    assert "100.0% of 's1'" in message


def test_small_overlap_still_raises():
    """A 2% overlap is still doubly-claimed space, and still an error.

    Guards against anyone reintroducing a meaningful tolerance: nothing waves
    through small real overlaps.
    """
    with pytest.raises(OverlappingSolidsError) as excinfo:
        mesh(two_cubes(offset=SIDE * 0.98))
    assert "2.0% of 's0'" in str(excinfo.value)


def test_thin_overlap_is_described_as_a_layer_along_a_contact_surface():
    """Two faces meant to touch, one pushed 0.2 into the other.

    The message has to say so: a layer this thin over a whole face is a
    misplaced face, not one solid inside another, and the percentages alone do
    not tell the two apart on large solids.
    """
    with pytest.raises(OverlappingSolidsError) as excinfo:
        mesh(two_cubes(offset=SIDE * 0.98))
    message = str(excinfo.value)
    assert (
        "'s0' and 's1' overlap by 20 cm³ along a contact surface "
        "(2.0% of 's0', 2.0% of 's1'): a layer about 0.19 cm thick, "
        "spanning 0.2 x 10 x 10 cm around (4.9, 0, 0)"
    ) in message
    assert "moving that face back" in message


def test_a_tiny_share_of_large_solids_is_not_printed_as_zero():
    """A thin contact overlap of two large solids is a millionth of either.

    "0.0%" would read as no overlap at all next to a volume that says there is
    one.
    """
    assert _percent(2.42, 2_710_755) == "0.000089%"
    assert _percent(5, 1000) == "0.5%"
    assert _percent(1, 1000) == "0.1%"
    assert _percent(0.9, 1000) == "0.090%"
    assert _percent(0, 1000) == "0.0%"
    assert _percent(100, 100_000.0001) == "0.1%"
    assert _percent(155, 1000) == "15.5%"


def test_volumes_and_lengths_are_written_out_in_full():
    """A sphere sunk in a block shares thousands of cm³; "4.19e+03" is harder to
    read than it needs to be."""
    assert _figure(4188.79) == "4,189"
    assert _figure(500.0) == "500"
    assert _figure(92.49) == "92.5"
    assert _figure(2.4203) == "2.42"
    assert _figure(0.0) == "0"
    assert _figure(-12.345, 4) == "-12.35"


def test_overlaps_are_listed_largest_first():
    """The pair worth looking at first heads the list."""
    asm = cq.Assembly()
    asm.add(cq.Workplane().box(SIDE, SIDE, SIDE).val(), name="middle")
    asm.add(
        cq.Workplane().transformed(offset=(SIDE * 0.98, 0, 0)).box(SIDE, SIDE, SIDE).val(),
        name="slightly",
    )
    asm.add(
        cq.Workplane().transformed(offset=(0, SIDE / 2, 0)).box(SIDE, SIDE, SIDE).val(),
        name="half",
    )
    report = check(asm)
    assert [str(o).split(" overlap by")[0] for o in report.overlaps] == [
        "'middle' and 'half'", "'middle' and 'slightly'", "'slightly' and 'half'"
    ]
    lines = [line for line in str(report).splitlines() if "overlap by" in line]
    assert lines[0].startswith("  'middle' and 'half' overlap by 500 cm³")


def test_the_check_needs_no_imprint():
    """It works on the input solids, so geometry meshed with ``imprint=False``
    (which has no origins to read) can be checked too."""
    report = check(two_cubes(offset=SIDE / 2))
    assert [(o.name_a, o.name_b) for o in report.overlaps] == [("s0", "s1")]
    assert report.overlaps[0].shared == pytest.approx(500.0)


def test_spheres_overlap_is_caught_by_the_exact_check():
    report = check(two_spheres(offset=RADIUS))
    assert (report.unchecked, report.failed, report.pairs) == (0, [], 1)
    assert len(report.overlaps) == 1
    overlap = report.overlaps[0]
    assert isinstance(overlap, CadOverlap)
    assert {overlap.name_a, overlap.name_b} == {"sphere_a", "sphere_b"}
    # Two spheres of radius r with centres r apart share 5*pi*r^3/12.
    assert overlap.shared == pytest.approx(5 * math.pi * RADIUS**3 / 12, rel=1e-3)
    # A lens r thick and r*sqrt(3) across, which is no layer.
    xmin, ymin, _zmin, xmax, ymax, _zmax = overlap.box
    assert xmax - xmin == pytest.approx(RADIUS, rel=1e-3)
    assert ymax - ymin == pytest.approx(RADIUS * math.sqrt(3), rel=1e-3)


# ---------------------------------------------------------------------------
# False positives -- the regressions that matter most
# ---------------------------------------------------------------------------

def test_touching_cubes_do_not_raise():
    """Face-to-face contact is the normal DAGMC case and must stay silent."""
    assert mesh(two_cubes(offset=SIDE))["material_tags"] == [
        "s0", "s1"
    ]


def test_touching_cubes_share_no_volume():
    """The boolean returns the shared face, whose volume is exactly zero."""
    report = check(two_cubes(offset=SIDE))
    assert report.clean and report.pairs == 1


def test_disjoint_cubes_do_not_raise():
    assert mesh(two_cubes(offset=SIDE * 2))["material_tags"] == [
        "s0", "s1"
    ]


def test_tangent_spheres_do_not_raise():
    """Curved contact at a single point -- no shared volume, no error."""
    assert check(two_spheres(offset=2 * RADIUS)).clean


def test_single_solid_does_not_raise():
    asm = cq.Assembly()
    asm.add(cq.Workplane().box(SIDE, SIDE, SIDE).val(), name="only")
    report = check(asm)
    assert report.clean and report.pairs == 0


def test_solids_sharing_one_name_are_not_a_pair():
    """Solids inside one child all take its name and cannot be told apart.

    An intersection between them is indistinguishable from legitimate internal
    structure at this level, so it is left to the mesh-level checks rather than
    reported as a self-overlap.
    """
    compound = cq.Workplane().box(SIDE, SIDE, SIDE).val().fuse(
        cq.Workplane().transformed(offset=(SIDE * 3, 0, 0))
        .box(SIDE, SIDE, SIDE).val()
    )
    asm = cq.Assembly()
    asm.add(compound, name="one_child")
    report = check(asm)
    assert report.clean and report.pairs == 0


def test_nested_assembly_names_do_not_raise():
    """Origins are assembly paths; only the trailing component is compared."""
    inner = cq.Assembly()
    inner.add(cq.Workplane().box(SIDE, SIDE, SIDE).val(), name="left")
    inner.add(
        cq.Workplane().transformed(offset=(SIDE, 0, 0)).box(SIDE, SIDE, SIDE).val(),
        name="right",
    )
    outer = cq.Assembly()
    outer.add(inner, name="pair")
    assert mesh(outer)["material_tags"] == ["left", "right"]


# ---------------------------------------------------------------------------
# Always on while meshing
# ---------------------------------------------------------------------------

def test_raises_even_with_check_disabled():
    """``check`` gates advisory mesh warnings; an overlap is an error.

    """
    with pytest.raises(OverlappingSolidsError):
        mesh_assembly(
            two_cubes(offset=SIDE / 2),
            solid_config=[SolidConfig("s0", tolerance=0.5),
                          SolidConfig("s1", tolerance=0.5)],
            imprint="partial",
            check=False,
        )


@pytest.mark.parametrize("check_mesh", [True, False])
@pytest.mark.parametrize("imprint", ["partial", None, False])
@pytest.mark.parametrize("assembly,shared", [
    (two_cubes(SIDE / 2), "500"),
    (two_cubes(SIDE * 0.98), "20"),
    # Meshes in one place do not cross.
    (two_cubes(0.0), "1,000"),
    (two_spheres(RADIUS), "164"),
    (two_spheres(0.0), "524"),
], ids=["half", "layer", "same cube", "spheres", "same sphere"])
def test_every_overlap_is_found_however_it_is_meshed(assembly, shared, imprint, check_mesh):
    says = f" and .* overlap by {shared} cm³"
    if imprint is False:
        [overlap] = mesh(assembly, imprint=imprint, check=check_mesh)["overlaps"]
        assert re.search(says, str(overlap))
        assert overlap.depth > 0
        return
    with pytest.raises(OverlappingSolidsError, match=says):
        mesh(assembly, imprint=imprint, check=check_mesh)


@pytest.mark.parametrize("inner", [
    cq.Workplane().box(4, 4, 4), cq.Workplane().sphere(2),
    cq.Workplane().box(4, 4, 4).translate((3, 0, 0)),
], ids=["box", "sphere", "flush"])
def test_a_solid_left_inside_another_raises(inner):
    asm = cq.Assembly()
    asm.add(cq.Workplane().box(SIDE, SIDE, SIDE), name="outer").add(inner, name="inner")
    with pytest.raises(OverlappingSolidsError, match="100.0% of 'inner'"):
        mesh(asm)


def test_clean_assembly_is_unaffected_by_the_check():
    """End to end: a touching pair still meshes, and both solids come through."""
    result = mesh_assembly(
        two_cubes(offset=SIDE),
        solid_config=[SolidConfig("s0", tolerance=0.5),
                      SolidConfig("s1", tolerance=0.5)],
        imprint="partial",
    )
    assert len(result["triangles_by_solid_by_face"]) == 2
    assert result["vertices"]


def test_a_clean_report_says_so():
    report = check(two_cubes(offset=SIDE))
    assert str(report) == (
        "Checked 1 of 1 solid pair(s) whose bounding boxes overlap.\n"
        "None of the checked pairs overlap."
    )


def test_max_seconds_leaves_pairs_unchecked_and_says_so():
    """A bounded run is not a clean bill: the pairs it did not reach are
    counted, and the report says so."""
    report = check(two_cubes(offset=SIDE / 2), max_seconds=0.0)
    assert (report.overlaps, report.unchecked, report.pairs) == ([], 1, 1)
    assert not report.clean
    assert "1 pair(s) were not reached within max_seconds." in str(report)


def test_solids_limits_the_check_to_pairs_with_those_solids():
    """To look at one suspect, or split a long check across runs."""
    asm = cq.Assembly()
    asm.add(cq.Workplane().box(SIDE, SIDE, SIDE).val(), name="middle")
    asm.add(
        cq.Workplane().transformed(offset=(SIDE * 0.98, 0, 0)).box(SIDE, SIDE, SIDE).val(),
        name="slightly",
    )
    asm.add(
        cq.Workplane().transformed(offset=(0, SIDE / 2, 0)).box(SIDE, SIDE, SIDE).val(),
        name="half",
    )
    report = check(asm, solids=["half"])
    assert report.pairs == 2
    assert sorted((o.name_a, o.name_b) for o in report.overlaps) == [
        ("middle", "half"), ("slightly", "half")
    ]
    with pytest.raises(ValueError, match="No solid named 'nope'"):
        check(asm, solids=["nope"])


def test_progress_prints_each_overlap_as_it_is_found(capsys):
    """On a run of hours, what has been found so far is worth seeing early."""
    check_cad_overlaps(two_cubes(offset=SIDE / 2))
    out = capsys.readouterr().out
    assert "Checking 1 solid pair(s) whose bounding boxes overlap..." in out
    assert "  found: 's0' and 's1' overlap by 500 cm³" in out


@pytest.mark.parametrize("label,build", [
    ("planar contact, irrational size", lambda: (
        cq.Workplane().box(math.pi, math.pi, math.pi).val(),
        cq.Workplane().transformed(offset=(math.pi, 0, 0))
        .box(math.pi, math.pi, math.pi).val())),
    ("contact rotated off-axis", lambda: (
        cq.Workplane().box(math.pi, math.pi, math.pi).val()
        .rotate((0, 0, 0), (1, 2, 3), 37.123456789),
        cq.Workplane().transformed(offset=(math.pi, 0, 0))
        .box(math.pi, math.pi, math.pi).val()
        .rotate((0, 0, 0), (1, 2, 3), 37.123456789))),
    ("tangent cylinders", lambda: (
        cq.Workplane().circle(2.5).extrude(10).val(),
        cq.Workplane().transformed(offset=(5.0, 0, 0)).circle(2.5).extrude(10).val())),
    ("tangent spheres", lambda: (
        cq.Workplane().sphere(3.0).val(),
        cq.Workplane().transformed(offset=(6.0, 0, 0)).sphere(3.0).val())),
    ("filleted face contact", lambda: (
        cq.Workplane().box(10, 10, 10).edges("|Z").fillet(1.0).val(),
        cq.Workplane().transformed(offset=(10, 0, 0)).box(10, 10, 10)
        .edges("|Z").fillet(1.0).val())),
])
def test_non_overlapping_contacts_report_exactly_zero(label, build):
    """Contact reports zero shared volume, not a small number.

    The volume two touching solids share is worked out as exactly none: for
    planar contact at irrational coordinates, contact rotated off-axis by a
    non-round angle, tangency of cylinders and of spheres, and filleted contact.
    """
    a, b = build()
    asm = cq.Assembly().add(a, name="a").add(b, name="b")
    assert CadModel(step_of_assembly(asm)[0], None).shared_region(1, 2) is None, label
