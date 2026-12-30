"""Solids whose curved faces touch along a circle keep clear of each other.

An O-ring lies against the walls of its groove along a whole circle each, with nothing there for
the imprint to share. The ring's facets cut across the inner wall, and the wall's facets across
the ring, so the two meshes overlap by up to the sag of a facet unless one of them steps back.
"""
import math

import pytest

cq = pytest.importorskip("cadquery")

from transport_mesher import surface_enclosed_volume  # noqa: E402
from transport_mesher.cad import OverlappingSolidsError, mesh_assembly  # noqa: E402
from transport_mesher.transport_check import (  # noqa: E402
    check_mesh_topology,
    check_solid_overlaps,
)

RADIUS, SECTION = 6.0, 1.0


def _ring_and_flange(section=SECTION):
    """A ring of the given section in a groove that a ring of section 1 just fits."""
    groove = (
        cq.Workplane(origin=(0, 0, -SECTION))
        .circle(RADIUS + SECTION).circle(RADIUS - SECTION).extrude(2 * SECTION)
    )
    flange = cq.Workplane(origin=(0, 0, -3)).circle(9).extrude(3 + SECTION).cut(groove)
    ring = cq.Workplane().add(cq.Solid.makeTorus(RADIUS, section))
    return cq.Assembly().add(flange, name="flange").add(ring, name="ring")


@pytest.mark.parametrize("tolerance, angular_tolerance", [
    (0.1, 0.4), (0.1, 0.1), (0.05, 0.2), (0.02, 0.2), (0.01, 0.2), (0.005, 0.1)])
def test_a_ring_in_a_groove_does_not_overlap_it(tolerance, angular_tolerance):
    result = mesh_assembly(
        _ring_and_flange(), material_tags=["flange", "ring"], tolerance=tolerance,
        angular_tolerance=angular_tolerance, check=False)
    vertices, faces = result["vertices"], result["triangles_by_solid_by_face"]
    assert check_solid_overlaps(vertices, faces)["overlaps"] == []
    assert check_mesh_topology(vertices, faces)["clean"]

    # The rest of the ring makes up the volume of what stepped back.
    ring = [t for face in faces[2].values() for t in face]
    volume = 2 * math.pi ** 2 * RADIUS * SECTION ** 2
    assert surface_enclosed_volume(vertices, ring) == pytest.approx(volume, rel=1e-9)
    # No vertex is further from the ring's surface than the tolerance.
    for v in {v for t in ring for v in t}:
        x, y, z = vertices[v]
        off = math.hypot(math.hypot(x, y) - RADIUS, z) - SECTION
        assert abs(off) <= tolerance * (1 + 1e-9)


def test_a_ring_too_thick_for_its_groove_is_still_refused():
    """Within the tolerance of fitting, but its CAD overlaps the flange."""
    with pytest.raises(OverlappingSolidsError):
        mesh_assembly(
            _ring_and_flange(section=1.01), material_tags=["flange", "ring"], tolerance=0.1,
            angular_tolerance=0.2)
