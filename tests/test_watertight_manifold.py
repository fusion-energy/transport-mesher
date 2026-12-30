"""Closed-2-manifold invariant on synthetic geometry.

Every solid's combined surface mesh must be watertight (no open edges)
and manifold (every edge shared by exactly 2 triangles). This is the
structural invariant behind DAGMC's "no lost particles": every
production leak chased in 2026-06 (the GEOUNED gauntlet's
FWTBM1/SCDR defects) manifested as open or >2-shared edges first.

The geometries are chosen to exercise the paths where those bugs
lived, without any external CAD:
- plate with holes  -> multi-wire faces (the BRepTools::OuterWire path)
- nested cylinders  -> imprinted shared faces + thin-gap discretization
- touching cuboids  -> shared planar face, sense bookkeeping
- sphere / torus    -> periodic faces, seam stitching
"""
from collections import Counter

import cadquery as cq
import pytest

from transport_mesher.cad import SolidConfig, mesh_assembly


def _solid_edge_census(faces_dict):
    """(n_open, n_overshared) over one solid's combined face buckets."""
    ec = Counter()
    for tris in faces_dict.values():
        for t in tris:
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                ec[(min(a, b), max(a, b))] += 1
    n_open = sum(1 for c in ec.values() if c == 1)
    n_over = sum(1 for c in ec.values() if c > 2)
    return n_open, n_over


def _assert_watertight(result, what):
    # Shared faces are SINGLE-STORAGE at emission: stored on one owning
    # solid, blanked ([]) on the others (the h5m layer reconstitutes
    # them via surface senses). Resolve each face id globally before
    # judging a solid's closure.
    by_fid = {}
    for faces in result["triangles_by_solid_by_face"].values():
        for fid, tris in faces.items():
            if tris:
                by_fid[fid] = tris
    for sid, faces in result["triangles_by_solid_by_face"].items():
        resolved = {fid: by_fid.get(fid, []) for fid in faces}
        n_open, n_over = _solid_edge_census(resolved)
        assert n_open == 0, f"{what} solid {sid}: {n_open} open edges"
        assert n_over == 0, f"{what} solid {sid}: {n_over} non-manifold edges"


def _mesh(assembly, names, tolerance=0.1):
    return mesh_assembly(
        assembly,
        solid_config=[SolidConfig(n, tolerance=tolerance, angular_tolerance=0.1)
                      for n in names],
        imprint="partial",
        check=False,
    )


def test_plate_with_holes_watertight():
    # Multi-wire faces: 3 through-holes -> each plate face has 4 wires.
    # Exercises outer-wire identification (a GEOUNED FWTBM1 failure
    # class: treating a hole wire as the outer boundary emitted
    # zero-triangle faces).
    plate = (cq.Workplane("XY").box(60, 30, 4)
             .faces(">Z").workplane()
             .pushPoints([(-18, 0), (0, 0), (18, 0)])
             .hole(8))
    asm = cq.Assembly()
    asm.add(plate.val(), name="s0")
    _assert_watertight(_mesh(asm, ["s0"]), "plate-with-holes")


def test_nested_cylinders_watertight():
    # Imprinted nested shells: inner solid cylinder inside a hollow
    # shell -> shared curved faces after imprint.
    inner = cq.Workplane().cylinder(10, 3).val()
    shell = (cq.Workplane().cylinder(10, 5)
             .cut(cq.Workplane().cylinder(10, 3))).val()
    asm = cq.Assembly()
    asm.add(inner, name="s0")
    asm.add(shell, name="s1")
    _assert_watertight(_mesh(asm, ["s0", "s1"]), "nested-cylinders")


def test_touching_cuboids_watertight():
    a = cq.Workplane().box(10, 10, 10).val()
    b = cq.Workplane().transformed(offset=(10, 0, 0)).box(10, 10, 10).val()
    asm = cq.Assembly()
    asm.add(a, name="s0")
    asm.add(b, name="s1")
    _assert_watertight(_mesh(asm, ["s0", "s1"]), "touching-cuboids")


@pytest.mark.parametrize("maker,name", [
    (lambda: cq.Workplane().sphere(5).val(), "sphere"),
    (lambda: cq.Solid.makeTorus(8, 2), "torus"),
])
def test_periodic_solids_watertight(maker, name):
    asm = cq.Assembly()
    asm.add(maker(), name="s0")
    _assert_watertight(_mesh(asm, ["s0"]), name)
