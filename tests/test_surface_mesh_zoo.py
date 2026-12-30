"""Surface mesh tests using all model_benchmark_zoo geometries.

Tests that mesh_assembly produces watertight surfaces for every geometry.
"""

from collections import Counter

import pytest

from transport_mesher.cad import mesh_assembly


def _surface_open_edges(triangles):
    edges = Counter()
    for t in triangles:
        for i in range(3):
            a, b = t[i], t[(i + 1) % 3]
            edges[(min(a, b), max(a, b))] += 1
    return sum(1 for c in edges.values() if c == 1)


def _get_all_tris(result):
    all_tris = []
    for sid in result["triangles_by_solid_by_face"]:
        for fid_tris in result["triangles_by_solid_by_face"][sid].values():
            all_tris.extend(fid_tris)
    return all_tris


def _count_tris_per_solid(result):
    counts = {}
    for sid in result["triangles_by_solid_by_face"]:
        counts[sid] = sum(
            len(t) for t in result["triangles_by_solid_by_face"][sid].values()
        )
    return counts


# (class_name, n_solids)
MODELS = [
    # Single-body (33)
    ("AnnularSector", 1),
    ("BoxWithSphericalCavity", 1),
    ("Capsule", 1),
    ("ChamferedBox", 1),
    ("Circulartorus", 1),
    ("Cone", 1),
    ("Cuboid", 1),
    ("Cylinder", 1),
    ("CylindricalIntersection", 1),
    ("Ellipsoid", 1),
    ("EllipticCylinder", 1),
    ("Ellipticaltorus", 1),
    ("Hemisphere", 1),
    ("HexagonalPrism", 1),
    ("Hyperboloid", 1),
    ("LShaped", 1),
    ("Ogive", 1),
    ("Paraboloid", 1),
    ("Pipe", 1),
    ("PipeElbow", 1),
    ("Pyramid", 1),
    ("Sphere", 1),
    ("SphereWithCylindricalHole", 1),
    ("SphereWithMultipleHoles", 1),
    ("SteppedCylinder", 2),
    ("Tetrahedral", 1),
    ("ThinPlate", 1),
    ("ThinWalledCylinder", 1),
    ("ThinWalledSphere", 1),
    ("ToroidalSector", 1),
    ("TruncatedCone", 1),
    ("Wedge", 1),
    # Multi-body (22)
    ("BlanketModule", 3),
    ("CladdedPlate", 3),
    ("ConcentricCylinders", 3),
    ("CrossJunction", 3),
    ("CubicLattice", 9),
    ("CylinderInBox", 2),
    ("DivertorMonoblock", 2),
    ("EccentricNestedCylinders", 2),
    ("FuelPinCell", 3),
    ("HexagonalLatticeCell", 2),
    ("NestedCylinder", 2),
    ("NestedSphere", 2),
    ("Nestedtorus", 4),
    ("Oktavian", 2),
    ("OverlappingSpheres", 2),
    ("PebbleBedCell", 4),
    ("SimpleTokamak", 2),
    ("SphereInBox", 2),
    ("TJunction", 2),
    ("ThinGap", 2),
    ("ThreeTouchingCuboids", 3),
    ("TwoTetrahedrons", 2),
    ("TwoTouchingCuboids", 2),
]


def _make_tags(n):
    return [f"mat_{i}" for i in range(n)]


@pytest.mark.parametrize(
    "class_name,n_solids",
    MODELS,
    ids=[m[0] for m in MODELS],
)
def test_surface_watertight(class_name, n_solids):
    import model_benchmark_zoo as zoo

    cls = getattr(zoo, class_name)
    obj = cls()
    tags = _make_tags(n_solids)
    result = mesh_assembly(obj.cadquery_assembly(), material_tags=tags)

    all_tris = _get_all_tris(result)
    assert len(all_tris) > 0, f"{class_name}: no triangles produced"

    open_edges = _surface_open_edges(all_tris)
    assert open_edges == 0, f"{class_name}: {open_edges} open edges"


def _owned_face_tris(result, fid):
    """Triangles for a face, pulled from whichever solid owns them.

    Shared faces are emitted once (under the first solid referencing
    them) and left empty under the others: the DAGMC single-storage
    convention, also relied on by vertices_to_h5m and the
    two-touching-cuboids integration test. To inspect a solid's full
    boundary we must pull each face's triangles from its owner.
    """
    for faces in result["triangles_by_solid_by_face"].values():
        tris = faces.get(fid)
        if tris:
            return tris
    return []


def _solid_open_nonmanifold(result, sid):
    """(open, non-manifold) edge counts for a solid's full boundary."""
    edges = Counter()
    for fid in result["triangles_by_solid_by_face"][sid]:
        for t in _owned_face_tris(result, fid):
            for i in range(3):
                a, b = t[i], t[(i + 1) % 3]
                edges[(min(a, b), max(a, b))] += 1
    open_e = sum(1 for c in edges.values() if c == 1)
    nm_e = sum(1 for c in edges.values() if c > 2)
    return open_e, nm_e


@pytest.mark.parametrize(
    "class_name,n_solids",
    MODELS,
    ids=[m[0] for m in MODELS],
)
def test_each_solid_is_closed_manifold(class_name, n_solids):
    """Every solid must be bounded by a watertight, manifold surface.

    This is the correct per-solid invariant: a fully-enclosed inner
    solid (e.g. NestedCylinder's core, Nestedtorus' innermost shell)
    has all-shared faces whose triangles are stored under the outer
    solid (DAGMC single-storage). Asserting each solid's *own* dict is
    non-empty would wrongly flag those, instead we pull each face's
    triangles from their owner and check the assembled boundary is a
    closed 2-manifold (0 open edges, 0 non-manifold edges).
    """
    import model_benchmark_zoo as zoo

    cls = getattr(zoo, class_name)
    obj = cls()
    tags = _make_tags(n_solids)
    result = mesh_assembly(obj.cadquery_assembly(), material_tags=tags)

    for sid in range(1, n_solids + 1):
        assert sid in result["triangles_by_solid_by_face"], (
            f"{class_name}: solid {sid} missing from output"
        )
        # Every face the solid references must resolve to triangles
        # somewhere (the solid is fully described).
        for fid in result["triangles_by_solid_by_face"][sid]:
            assert _owned_face_tris(result, fid), (
                f"{class_name}: solid {sid} face {fid} has no triangles "
                f"under any solid"
            )
        open_e, nm_e = _solid_open_nonmanifold(result, sid)
        assert open_e == 0 and nm_e == 0, (
            f"{class_name}: solid {sid} boundary not closed manifold "
            f"({open_e} open, {nm_e} non-manifold edges)"
        )
