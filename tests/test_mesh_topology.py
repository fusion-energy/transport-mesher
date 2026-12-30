"""``check_mesh_topology`` finds a surface that does not close, and very thin solids do close."""
import math

import pytest

from transport_mesher import surface_enclosed_volume
from transport_mesher.transport_check import assess_mesh, check_mesh_topology

# A unit cube with vertex x + 2y + 4z at (x, y, z), its triangles facing out.
CORNERS = [[x, y, z] for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0)]
CUBE = {
    "-z": [[0, 2, 3], [0, 3, 1]],
    "+z": [[4, 5, 7], [4, 7, 6]],
    "-y": [[0, 1, 5], [0, 5, 4]],
    "+y": [[2, 6, 7], [2, 7, 3]],
    "-x": [[0, 4, 6], [0, 6, 2]],
    "+x": [[1, 3, 7], [1, 7, 5]],
}
# A square inside the cube.
SHEET_CORNERS = [[0.2, 0.2, 0.5], [0.8, 0.2, 0.5], [0.8, 0.8, 0.5], [0.2, 0.8, 0.5]]
SHEET = [[8, 9, 10], [8, 10, 11]]


def _turned(triangles):
    return [[a, c, b] for a, b, c in triangles]


def _faults(vertices, faces, solid=1):
    """The counts that are not zero, having checked that ``clean`` agrees with them."""
    report = check_mesh_topology(vertices, faces)
    counts = dict(report["solids"][solid])
    clean = counts.pop("clean")
    faults = {name: n for name, n in counts.items() if n}
    assert clean == (not faults)
    assert not (report["clean"] and faults)
    return faults


def test_a_closed_cube_is_clean():
    assert _faults(CORNERS, {1: CUBE}) == {}


def test_a_missing_face_leaves_its_rim_open():
    faces = {name: t for name, t in CUBE.items() if name != "+z"}
    assert _faults(CORNERS, {1: faces}) == {"open_edges": 4}


def test_a_sheet_inside_a_solid_leaves_its_rim_open():
    assert _faults(CORNERS + SHEET_CORNERS, {1: {**CUBE, "sheet": SHEET}}) == {"open_edges": 4}


def test_a_face_turned_inside_out_is_found():
    faces = {1: {**CUBE, "+z": _turned(CUBE["+z"])}}
    assert _faults(CORNERS, faces) == {"wrong_way_edges": 4}
    assessment = assess_mesh(CORNERS, faces)
    assert not assessment["manifold"]
    assert any("4 between facets turned opposite ways" in w for w in assessment["warnings"])


@pytest.mark.parametrize("turned", [False, True])
def test_a_shared_face_faces_out_of_the_solid_it_is_given_under(turned):
    """A second cube on top of the first, which holds the triangles of the face between them."""
    up = {name: [[v + 4 for v in t] for t in triangles] for name, triangles in CUBE.items()}
    vertices = CORNERS + [[x, y, 2.0] for x, y, _ in CORNERS[:4]]
    second = {f"second {name}": t for name, t in up.items() if name != "-z"}
    shared = _turned(CUBE["+z"]) if turned else CUBE["+z"]
    faces = {1: {**CUBE, "+z": shared}, 2: {**second, "+z": []}}
    expected = {"wrong_way_edges": 4} if turned else {}
    assert _faults(vertices, faces, 1) == expected
    assert _faults(vertices, faces, 2) == expected


@pytest.mark.parametrize("thickness", [1e-2, 1e-4, 1e-6])
@pytest.mark.parametrize("shape", ["plate", "disc"])
def test_a_paper_thin_solid_keeps_both_sides(shape, thickness):
    """Solids 10 across, down to ten million times thinner than they are wide."""
    cq = pytest.importorskip("cadquery")
    from transport_mesher.cad import mesh_assembly

    if shape == "plate":
        solid, volume = cq.Workplane().box(10, 10, thickness), 100 * thickness
    else:
        solid, volume = cq.Workplane().circle(5).extrude(thickness), 25 * math.pi * thickness
    result = mesh_assembly(
        cq.Assembly().add(solid, name="thin"), material_tags=["thin"], tolerance=0.01,
        check=False)
    faces = result["triangles_by_solid_by_face"]
    assert check_mesh_topology(result["vertices"], faces)["clean"]
    triangles = [t for face in faces[1].values() for t in face]
    assert surface_enclosed_volume(result["vertices"], triangles) == pytest.approx(
        volume, rel=1e-3)
