"""Faces with a pole or a seam are meshed closed.

A sphere's pole, a cone's apex, a cylinder's seam and a torus's two seams are
where a face's parameters run out or wrap round. Their faces are triangulated
with a grid of interior points at the spacing the surface's curvature needs.
"""
from collections import Counter

import cadquery as cq
import pytest
from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert

from transport_mesher.cad import mesh_assembly

_SHAPES = {
    "sphere": lambda: cq.Workplane().sphere(10),
    "cone": lambda: cq.Workplane().add(cq.Solid.makeCone(5, 0, 10)),
    "cylinder": lambda: cq.Workplane().cylinder(20, 5),
    "torus": lambda: cq.Workplane().add(cq.Solid.makeTorus(10, 2)),
    "torus_sector": lambda: cq.Workplane("XZ").center(10, 0).circle(2).revolve(90, (-10, 0, 0), (-10, 1, 0)),
}


def _edge_uses(result):
    uses = Counter()
    for faces in result["triangles_by_solid_by_face"].values():
        for tris in faces.values():
            for t in tris:
                for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                    uses[(min(a, b), max(a, b))] += 1
    return uses


@pytest.mark.parametrize("name", sorted(_SHAPES))
def test_meshed_closed(name):
    result = mesh_assembly(
        cq.Assembly().add(_SHAPES[name]()), material_tags=["m"], check=False
    )
    uses = _edge_uses(result)
    assert uses, f"{name}: no triangles"
    assert set(uses.values()) == {2}, f"{name}: {Counter(uses.values())}"


@pytest.mark.parametrize("radius,height", [(5, 10), (3, 8), (5, 20)])
def test_bspline_cylinder_closes(radius, height):
    """Its seamed side is meshed beside grid faces, with segments of the rims
    that refinement must not split on one side only."""
    solid = cq.Solid.makeCylinder(radius, height)
    bspline = cq.Shape.cast(BRepBuilderAPI_NurbsConvert(solid.wrapped).Shape())
    result = mesh_assembly(
        cq.Assembly().add(cq.Workplane().add(bspline)), material_tags=["m"],
        tolerance=0.01, angular_tolerance=0.2, check=False,
    )
    assert set(_edge_uses(result).values()) == {2}


def _tet_volume(tet_data):
    v = tet_data["vertices"]
    total = 0.0
    for a, b, c, d in tet_data["tetrahedra"]:
        p, q, r = ([v[x][k] - v[a][k] for k in range(3)] for x in (b, c, d))
        total += abs(p[0] * (q[1] * r[2] - q[2] * r[1])
                     - p[1] * (q[0] * r[2] - q[2] * r[0])
                     + p[2] * (q[0] * r[1] - q[1] * r[0])) / 6.0
    return total


@pytest.mark.parametrize("name", sorted(_SHAPES))
def test_tet_faces_closed_and_filled(name):
    """A solid meshed with tetrahedra lays its curved faces out on the
    volume grid (rows with their own steps, seams meeting every row, poles
    fanned to the row beside them), closes, and its tetrahedra fill it."""
    shape = _SHAPES[name]()
    result = mesh_assembly(
        cq.Assembly().add(shape), material_tags=["m"], tet_volumes=["m"],
        target_edge_length=2.0, check=False,
    )
    uses = _edge_uses(result)
    assert set(uses.values()) == {2}, f"{name}: {Counter(uses.values())}"
    exact = shape.val().Volume()
    measured = _tet_volume(result["tet_data"][1])
    assert abs(measured - exact) / exact < 0.01, (name, measured, exact)
