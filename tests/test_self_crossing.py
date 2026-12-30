"""A solid is meshed again when its surface mesh crosses itself.

A wall thinner than the sag of its facets, meshed at a loose angular
tolerance, can come out with its two faces cut through each other over a
strip. The mesh is still a closed manifold and it has no fold, so neither the
topology nor the fold check sees it. DAGMC loses particles in the strip, or
scores them in the wrong cell.

The wall here is a hollow sphere of radius 10 whose wall is 0.1 thick. The
inner sphere's axis is tilted 30 degrees from the outer one's, so the facets
of the two faces do not line up and a chord of the outer face sags through
the inner one. At angular tolerance 0.35 it crosses; at 0.175 it is sound.
The chordal tolerance, 1.0, is larger than the sag at either, so it is the
angular tolerance that sets the facets.
"""
import math
import re

import pytest

cq = pytest.importorskip("cadquery")

from transport_mesher import find_solid_self_intersections  # noqa: E402
from transport_mesher.cad import MeshFidelityError, SolidConfig, mesh_assembly  # noqa: E402
from transport_mesher.transport_check import (  # noqa: E402
    assess_mesh,
    check_mesh_coarseness,
    check_mesh_topology,
    check_self_intersections,
)

RADIUS = 10.0
THICKNESS = 0.1
TILT = 30.0
COARSE = dict(tolerance=1.0, angular_tolerance=0.35)


def _thin_wall():
    outer = cq.Solid.makeSphere(RADIUS, angleDegrees1=-90, angleDegrees2=90)
    tilt = math.radians(TILT)
    inner = cq.Solid.makeSphere(
        RADIUS - THICKNESS, cq.Vector(0, 0, 0),
        cq.Vector(math.sin(tilt), 0, math.cos(tilt)),
        angleDegrees1=-90, angleDegrees2=90)
    assembly = cq.Assembly()
    assembly.add(cq.Workplane().add(outer.cut(inner)), name="wall")
    return assembly


def _configs(**kw):
    return [SolidConfig("wall", **{**COARSE, **kw})]


def _crossings(result):
    return check_self_intersections(
        result["vertices"], result["triangles_by_solid_by_face"])


def _plain(angular_tolerance):
    """The wall's faces as `CadModel` lays them out in one pass: a check of the check."""
    vertices, triangles = [], []
    for radius, tilt, inward in ((RADIUS, 0.0, False), (RADIUS - THICKNESS, TILT, True)):
        n = math.ceil(2 * math.pi / angular_tolerance)
        rows, start = n // 2, len(vertices)
        t = math.radians(tilt)
        for i in range(rows + 1):
            for j in range(n):
                a, b = math.pi * i / rows, 2 * math.pi * j / n
                x, y, z = (radius * math.sin(a) * math.cos(b),
                           radius * math.sin(a) * math.sin(b), radius * math.cos(a))
                vertices.append([x * math.cos(t) + z * math.sin(t), y,
                                 z * math.cos(t) - x * math.sin(t)])
        for i in range(rows):
            for j in range(n):
                p, q = start + i * n + j, start + i * n + (j + 1) % n
                for tri in ([p, p + n, q], [q, p + n, q + n]):
                    triangles.append(tri[::-1] if inward else tri)
    return vertices, {1: {1: triangles}}


def test_a_coarse_thin_wall_crosses_and_is_reported():
    vertices, faces = _plain(COARSE["angular_tolerance"])
    report = check_self_intersections(vertices, faces)
    assert not report["clean"]
    [crossing] = report["solids"].values()
    assert crossing["pairs"] > 0
    assert 0 < crossing["max_depth"] < RADIUS
    assert len(crossing["points"]) > 0
    assessment = assess_mesh(vertices, faces)
    assert not assessment["no_self_intersections"]
    assert any("crosses itself" in w for w in assessment["warnings"])


@pytest.mark.parametrize("angular_tolerance", [0.7, 0.35])
def test_a_crossing_wall_is_meshed_again_until_it_does_not_cross(angular_tolerance):
    result = mesh_assembly(
        _thin_wall(), solid_config=_configs(angular_tolerance=angular_tolerance), check=False)
    assert _crossings(result)["clean"]
    verts, faces = result["vertices"], result["triangles_by_solid_by_face"]
    assert check_mesh_topology(verts, faces)["clean"]
    assert not check_mesh_coarseness(verts, faces)["too_coarse"]


def test_a_crossing_left_after_refining_is_refused_unless_not_imprinted(capsys):
    """A wall 200 times thinner than it is wide, meshed at 1 rad, still crosses after two
    rounds, and the error says which solid and what to do."""
    outer = cq.Solid.makeSphere(RADIUS, angleDegrees1=-90, angleDegrees2=90)
    inner = cq.Solid.makeSphere(RADIUS - 0.001, cq.Vector(0, 0, 0), cq.Vector(1, 0, 1),
                                angleDegrees1=-90, angleDegrees2=90)
    assembly = cq.Assembly().add(cq.Workplane().add(outer.cut(inner)), name="wall")
    says = r"solid 1 \W+wall\W+: its surface crosses itself.*angular_tolerance"
    config = _configs(angular_tolerance=1.0)
    with pytest.raises(MeshFidelityError, match=says):
        mesh_assembly(assembly, solid_config=config)
    assert mesh_assembly(assembly, solid_config=config, check=False)["imprinted"]
    capsys.readouterr()
    result = mesh_assembly(assembly, solid_config=config, imprint=False)
    assert not result["imprinted"]
    assert not _crossings(result)["clean"]
    assert re.search(says, capsys.readouterr().out)


def _box(apex):
    """A closed box whose top is a fan around a centre vertex at *apex*."""
    vertices = [
        [0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
        [0, 0, 1], [10, 0, 1], [10, 10, 1], [0, 10, 1], [5, 5, apex],
    ]
    triangles = [
        [0, 2, 1], [0, 3, 2], [4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ]
    return vertices, triangles


def test_the_binding_finds_a_crossing():
    vertices, triangles = _box(-0.5)
    [(solid, pairs, depth, points)] = find_solid_self_intersections(
        vertices, [(3, triangles)])
    assert solid == 3 and pairs == 4
    assert 0.1 < depth <= 0.5
    assert all(abs(p[2]) < 1e-9 for p in points)


@pytest.mark.parametrize("apex", [0.5, 0.0])
def test_the_binding_passes_sound_and_touching_walls(apex):
    vertices, triangles = _box(apex)
    assert find_solid_self_intersections(vertices, [(1, triangles)]) == []


def test_the_binding_rejects_bad_input():
    vertices, triangles = _box(0.5)
    with pytest.raises(ValueError, match="indexes past"):
        find_solid_self_intersections(vertices, [(1, triangles + [[0, 1, 99]])])
    with pytest.raises(ValueError, match="rel_tol"):
        find_solid_self_intersections(vertices, [(1, triangles)], -1.0)
