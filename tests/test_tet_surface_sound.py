"""Tet-meshed solids have a closed surface of sound triangles on every face."""
from collections import Counter
import numpy as np
import pytest

from transport_mesher.cad import mesh_assembly


def _tri_area(verts, t):
    a, b, c = (np.asarray(verts[i]) for i in t)
    return 0.5 * float(np.linalg.norm(np.cross(b - a, c - a)))


def _edge_counts(tris):
    ec = Counter()
    for t in tris:
        for i in range(3):
            a, b = t[i], t[(i + 1) % 3]
            ec[(min(a, b), max(a, b))] += 1
    return ec


def _duplicate_tris(tris):
    keys = [tuple(sorted(t)) for t in tris]
    return sum(1 for v in Counter(keys).values() if v > 1)


def _zero_area_count(verts, tris, eps=1e-12):
    return sum(1 for t in tris if _tri_area(verts, t) < eps)


def _open_edge_count(tris):
    return sum(1 for c in _edge_counts(tris).values() if c == 1)


def _assembly_results():
    """Mesh a small zoo subset once for the assembly-level invariant tests."""
    import model_benchmark_zoo as zoo

    out = {}
    for name, tel in [
        ("Cuboid", 1.0),
        ("Sphere", 1.5),
        ("Cylinder", 1.0),
        ("Capsule", 1.5),
        ("Ogive", 1.5),
    ]:
        r = mesh_assembly(
            getattr(zoo, name)().cadquery_assembly(),
            material_tags=["mat_0"],
            tet_volumes=["mat_0"],
            target_edge_length=tel,
        )
        out[name] = r
    return out


@pytest.fixture(scope="module")
def assembly_results():
    return _assembly_results()


@pytest.mark.parametrize("name", ["Cuboid", "Sphere", "Cylinder", "Capsule", "Ogive"])
def test_every_face_has_triangles(assembly_results, name):
    """Tet-meshed solids must have a non-empty triangulation on every face."""
    result = assembly_results[name]
    for sid, faces in result["triangles_by_solid_by_face"].items():
        for fid, tris in faces.items():
            assert len(tris) > 0, f"{name} solid {sid} face {fid}: 0 triangles"


@pytest.mark.parametrize("name", ["Cuboid", "Sphere", "Cylinder", "Capsule", "Ogive"])
def test_no_duplicate_tris_per_face(assembly_results, name):
    """No face should contain duplicate triangles (sorted-tuple equality)."""
    result = assembly_results[name]
    for sid, faces in result["triangles_by_solid_by_face"].items():
        for fid, tris in faces.items():
            dups = _duplicate_tris(tris)
            assert dups == 0, f"{name} solid {sid} face {fid}: {dups} duplicate tris"


@pytest.mark.parametrize("name", ["Cuboid", "Sphere", "Cylinder", "Capsule", "Ogive"])
def test_no_zero_area_tris(assembly_results, name):
    """No surface triangle should be degenerate."""
    result = assembly_results[name]
    verts = result["vertices"]
    for sid, faces in result["triangles_by_solid_by_face"].items():
        for fid, tris in faces.items():
            n_degen = _zero_area_count(verts, tris)
            assert n_degen == 0, (
                f"{name} solid {sid} face {fid}: {n_degen} zero-area tris"
            )


@pytest.mark.parametrize("name", ["Cuboid", "Sphere", "Cylinder", "Capsule", "Ogive"])
def test_combined_surface_is_closed(assembly_results, name):
    """The union of all face tris for a solid should have zero open edges."""
    result = assembly_results[name]
    for sid, faces in result["triangles_by_solid_by_face"].items():
        all_tris = []
        for ft in faces.values():
            all_tris.extend(ft)
        n_open = _open_edge_count(all_tris)
        assert n_open == 0, f"{name} solid {sid}: {n_open} open edges"


@pytest.mark.parametrize("model", ["Sphere", "Hemisphere", "ThinWalledSphere"])
def test_a_sphere_filled_with_tets_has_even_triangles(model):
    """The rows of a sphere's grid shrink towards its poles, which left thin
    triangles there and flat tets on them."""
    import model_benchmark_zoo as zoo

    assembly = getattr(zoo, model)().cadquery_assembly()
    volume = sum(s.Volume() for part, *_ in assembly for s in part.Solids())
    size = 0.12 * volume ** (1 / 3)
    result = mesh_assembly(
        assembly, material_tags=["m"], tolerance=size / 10, tet_volumes=["m"],
        target_edge_length=size,
    )
    corners = np.asarray(result["vertices"])[
        np.concatenate([t for t in result["triangles_by_solid_by_face"][1].values() if t])
    ]
    area = np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    ) / 2
    sides = ((corners - np.roll(corners, 1, axis=1)) ** 2).sum((1, 2))
    # 1 for an equilateral triangle, 0 for a flat one.
    assert np.percentile(4 * 3**0.5 * area / sides, 10) > 0.7


def _tet_quality(result):
    """The quality of every tet: 1 for a regular one, 0 for a flat one."""
    found = []
    for solid in result["tet_data"].values():
        a, b, c, d = np.asarray(solid["vertices"])[np.asarray(solid["tetrahedra"])].transpose(1, 0, 2)
        volume = np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))) / 6
        edges = [b - a, c - a, d - a, c - b, d - b, d - c]
        found.append(12 * (3 * volume) ** (2 / 3) / sum((e**2).sum(1) for e in edges))
    return np.concatenate(found)


@pytest.mark.parametrize("name", ["Cylinder", "TruncatedCone", "ConcentricCylinders", "TwoAnnularSectorsPartialArc"])
def test_the_surface_is_made_of_faces_of_the_tets(name):
    """The triangles given back are those the tets split the surface into."""
    zoo = pytest.importorskip("model_benchmark_zoo")
    assembly = getattr(zoo, name)().cadquery_assembly()
    tags = [f"m{i}" for i in range(len(assembly.children))] or ["m0"]
    volume = sum(child.obj.val().Volume() for child in assembly.children)
    size = 0.12 * volume ** (1 / 3)
    result = mesh_assembly(assembly, material_tags=tags, tolerance=size / 10, angular_tolerance=0.2,
                           tet_volumes=tags, target_edge_length=size)
    corners = np.asarray(result["vertices"])
    given = {
        frozenset(map(tuple, corners[list(triangle)]))
        for faces in result["triangles_by_solid_by_face"].values()
        for triangles in faces.values()
        for triangle in triangles
    }
    of_tets = set()
    for solid in result["tet_data"].values():
        points = [tuple(p) for p in np.asarray(solid["vertices"])]
        for tet in solid["tetrahedra"]:
            of_tets.update(frozenset(points[v] for v in tet if v != left) for left in tet)
    assert given <= of_tets


def test_a_cylinder_is_not_given_more_rows_than_its_tets_need():
    """Rows as close as the wall's facets are wide make small, thin tets against it."""
    zoo = pytest.importorskip("model_benchmark_zoo")
    assembly = zoo.Cylinder().cadquery_assembly()
    size = 0.12 * assembly.children[0].obj.val().Volume() ** (1 / 3)
    result = mesh_assembly(assembly, material_tags=["m"], tolerance=size / 10, angular_tolerance=0.2,
                           tet_volumes=["m"], target_edge_length=size)
    assert np.percentile(_tet_quality(result), 1) > 0.44


@pytest.mark.parametrize("name", ["Wedge", "SteppedCorner"])
def test_flat_faces_are_filled_evenly(name):
    """A square grid of right-angled triangles left worse tets on flat faces."""
    zoo = pytest.importorskip("model_benchmark_zoo")
    assembly = getattr(zoo, name)().cadquery_assembly()
    size = 0.12 * assembly.children[0].obj.val().Volume() ** (1 / 3)
    result = mesh_assembly(assembly, material_tags=["m"], tolerance=size / 10, angular_tolerance=0.2,
                           tet_volumes=["m"], target_edge_length=size)
    floor = {"Wedge": 0.52, "SteppedCorner": 0.6}[name]
    assert np.percentile(_tet_quality(result), 1) > floor
