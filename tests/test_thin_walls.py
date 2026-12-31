"""``max_edge_to_thickness``: no flat tetrahedra in walls much thinner than the edge length."""
import numpy as np
import pytest

cq = pytest.importorskip("cadquery")

from transport_mesher.cad import SolidConfig, mesh_assembly  # noqa: E402

TARGET = 4.0


def _mesh(*shapes, **options):
    assembly = cq.Assembly()
    tags = [f"part_{i}" for i in range(len(shapes))]
    for tag, shape in zip(tags, shapes):
        assembly.add(shape, name=tag)
    options = {"material_tags": tags, "tet_volumes": tags, "target_edge_length": TARGET,
               "tolerance": 0.05, **options}
    return mesh_assembly(assembly, **options)


def _tets(result, solid=1):
    data = result["tet_data"][solid]
    return np.asarray(data["vertices"])[np.asarray(data["tetrahedra"])]


def _least_dihedral(tets):
    """The least dihedral angle of each tet, in degrees."""
    least = np.full(len(tets), 180.0)
    for i, j, k, m in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2),
                       (1, 2, 0, 3), (1, 3, 0, 2), (2, 3, 0, 1)):
        edge = tets[:, j] - tets[:, i]
        edge /= np.linalg.norm(edge, axis=1)[:, None]
        sides = []
        for corner in (k, m):
            side = tets[:, corner] - tets[:, i]
            side = side - (side * edge).sum(axis=1)[:, None] * edge
            sides.append(side / np.linalg.norm(side, axis=1)[:, None])
        cosine = np.clip((sides[0] * sides[1]).sum(axis=1), -1, 1)
        least = np.minimum(least, np.degrees(np.arccos(cosine)))
    return least


def _volume(tets):
    a, b, c = (tets[:, i] - tets[:, 0] for i in (1, 2, 3))
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6


def _flat(tets):
    return (_least_dihedral(tets) < 10).mean()


def _hollow_box(wall):
    inside = 40 - 2 * wall
    return cq.Workplane().box(40, 40, 40).cut(cq.Workplane().box(inside, inside, inside))


SHAPES = {
    "plate": cq.Workplane().box(40, 40, 0.4),
    "hollow box": _hollow_box(0.4),
    "pipe": cq.Workplane().circle(10).circle(9.6).extrude(40),
}


@pytest.mark.parametrize("name", SHAPES)
def test_a_thin_wall_has_no_flat_tets(name):
    plain = _tets(_mesh(SHAPES[name]))
    finer = _tets(_mesh(SHAPES[name], max_edge_to_thickness=4))
    assert _flat(plain) > 0.25
    assert _flat(finer) < 0.01
    assert _volume(finer) == pytest.approx(SHAPES[name].val().Volume(), rel=1e-6)


def test_a_thick_solid_is_meshed_the_same():
    box = cq.Workplane().box(20, 20, 20)
    plain, finer = _mesh(box), _mesh(box, max_edge_to_thickness=4)
    assert np.array_equal(_tets(plain), _tets(finer))


def test_a_thin_solid_and_a_thick_one_still_meet(capsys):
    """The thick solid takes the shorter edges of the wall on it, and keeps its own elsewhere."""
    block = cq.Workplane().box(20, 20, 20)
    coat = cq.Workplane(origin=(0, 0, 10.2)).box(20, 20, 0.4)
    result = _mesh(block, coat, solid_config=[
        SolidConfig("part_0", tolerance=0.05, target_edge_length=TARGET),
        SolidConfig("part_1", tolerance=0.05, target_edge_length=TARGET, max_edge_to_thickness=4),
    ], material_tags=None, tet_volumes=None)
    assert "WARNING" not in capsys.readouterr().out
    faces = []
    for solid in (1, 2):
        data = result["tet_data"][solid]
        vertices = np.asarray(data["vertices"])
        on = {i for i, z in enumerate(vertices[:, 2]) if abs(z - 10) < 1e-9}
        faces.append({
            frozenset(tuple(vertices[v]) for v in tet if v in on)
            for tet in np.asarray(data["tetrahedra"]).tolist() if sum(v in on for v in tet) == 3
        })
    assert faces[0] == faces[1] and len(faces[0]) > 100
    assert _flat(_tets(result, 1)) < 0.01 and _flat(_tets(result, 2)) < 0.01


@pytest.mark.parametrize("height", [10, 4, 1])
@pytest.mark.parametrize("ratio", [3, 4, 5, 8])
def test_a_solid_that_tapers_to_an_edge_is_meshed(height, ratio):
    """No wall is thin enough to stop a solid being meshed that is without this option."""
    wedge = cq.Workplane("XZ").polyline([(0, 0), (40, 0), (40, height)]).close().extrude(40)
    tets = _tets(_mesh(wedge, max_edge_to_thickness=ratio))
    assert _volume(tets) == pytest.approx(wedge.val().Volume(), rel=1e-6)


@pytest.mark.parametrize("ratio", [0, 0.5, -1, float("nan")])
def test_edges_shorter_than_the_wall_is_thick_are_refused(ratio):
    with pytest.raises(ValueError, match="max_edge_to_thickness"):
        _mesh(SHAPES["plate"], max_edge_to_thickness=ratio)
