"""Faces that curve only between their two parameters, not along either.

The side of a bar lofted between a square and the same square turned about its axis is a
hyperbolic paraboloid: straight lines run along it both ways, and its four edges are straight. A
mesh sized by the curvature along those lines, or by the edges, has two flat triangles for it.
"""
import math

import pytest

cq = pytest.importorskip("cadquery")

from transport_mesher import surface_enclosed_volume  # noqa: E402
from transport_mesher.cad import mesh_assembly  # noqa: E402

WIDTH, HEIGHT, ANGLE = 10.0, 30.0, 40.0


def twisted_bar():
    half, turn = WIDTH / 2, math.radians(ANGLE)
    square = [(-half, -half), (half, -half), (half, half), (-half, half)]
    turned = [
        (math.cos(turn) * x - math.sin(turn) * y, math.sin(turn) * x + math.cos(turn) * y)
        for x, y in square
    ]
    return (
        cq.Workplane("XY").polyline(square).close()
        .workplane(offset=HEIGHT).polyline(turned).close()
        .loft(ruled=True)
    )


def distance_from_side(x, y, z):
    """How far outside the bar's nearest side a point is, in the plane at its height."""
    turn, half = math.radians(ANGLE), WIDTH / 2
    t = z / HEIGHT
    # Halfway up its turn the square is smaller, as its corners go straight across.
    c, s = 1 - t + t * math.cos(turn), t * math.sin(turn)
    size = math.hypot(c, s)
    a, b = (c * x + s * y) / size, (-s * x + c * y) / size
    return max(abs(a), abs(b)) - half * size


@pytest.mark.parametrize("tolerance", [0.5, 0.1, 0.01])
def test_a_twisted_face_is_within_the_tolerance(tolerance):
    assembly = cq.Assembly().add(twisted_bar())
    mesh = mesh_assembly(
        assembly, material_tags=["bar"], tolerance=tolerance, angular_tolerance=0.5
    )
    points = mesh["vertices"]
    triangles = [t for face in mesh["triangles_by_solid_by_face"][1].values() for t in face]

    volume = WIDTH ** 2 * HEIGHT * (1 - (1 - math.cos(math.radians(ANGLE))) / 3)
    sides = 4 * WIDTH * HEIGHT
    assert abs(surface_enclosed_volume(points, triangles)) == pytest.approx(
        volume, abs=tolerance * sides
    )

    for triangle in triangles:
        corners = [points[i] for i in triangle]
        if len({round(p[2], 6) for p in corners}) == 1:
            continue  # On an end.
        middle = [sum(p[k] for p in corners) / 3 for k in range(3)]
        assert abs(distance_from_side(*middle)) <= tolerance
