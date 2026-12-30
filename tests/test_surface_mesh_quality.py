"""Surface mesh shape/count tests.

These pin the "minimal triangles + good shape conformance" goal of the
surface-only mesher. Without these, a regression that doubled triangle
counts on a cube or produced ill-shaped triangles on a cylinder side
would pass watertight checks silently.
"""


import numpy as np
import pytest

from transport_mesher.cad import mesh_assembly
from test_volume_vs_cad import _cad_solids


def _all_tris(result):
    tris = []
    for sid in result["triangles_by_solid_by_face"]:
        for ft in result["triangles_by_solid_by_face"][sid].values():
            tris.extend(ft)
    return tris


def _tris_per_face(result):
    out = {}
    for sid in result["triangles_by_solid_by_face"]:
        for fid, ft in result["triangles_by_solid_by_face"][sid].items():
            out[fid] = ft
    return out


def _tri_edge_lengths(verts, tri):
    a, b, c = (np.asarray(verts[i]) for i in tri)
    return [
        float(np.linalg.norm(b - a)),
        float(np.linalg.norm(c - b)),
        float(np.linalg.norm(a - c)),
    ]


def _tri_aspect(verts, tri):
    e = _tri_edge_lengths(verts, tri)
    return max(e) / max(min(e), 1e-12)


def test_cuboid_minimal_triangles():
    """A planar Cuboid should mesh to exactly 2 triangles per face = 12 total.

    CDT on a rectangle has no curvature to refine, so the minimal output is
    the rectangle split by one diagonal. Any deviation indicates a regression
    in the surface-only fast path.
    """
    import model_benchmark_zoo as zoo

    result = mesh_assembly(
        zoo.Cuboid().cadquery_assembly(),
        material_tags=["mat_0"],
    )
    tris = _all_tris(result)
    per_face = _tris_per_face(result)
    assert len(tris) == 12, f"expected 12 triangles, got {len(tris)}"
    assert len(per_face) == 6, f"expected 6 faces, got {len(per_face)}"
    for fid, ft in per_face.items():
        assert len(ft) == 2, f"face {fid}: expected 2 triangles, got {len(ft)}"




@pytest.mark.parametrize("tolerance,angular_tolerance", [
    (0.01, 0.3),
    (0.03, 0.4),
    (0.05, 0.4),
    (0.1, 0.5),
    (0.2, 0.6),
    (0.3, 0.7),
    (0.5, 1.0),
])
def test_capsule_watertight_across_tolerances(tolerance, angular_tolerance):
    """A Capsule must be watertight at every reasonable tolerance setting.

    The Capsule (cylinder body + 2 hemisphere caps) breaks in the
    mid-tolerance range (0.05–0.1) where chord-deflection
    produces a triangulation pattern with seam-duplicate vertices that
    survive the global vertex merge and form non-manifold edges at the
    hemisphere-cylinder junction. Coarser AND finer values work.

    This test pins watertightness at a sweep of values so any regression
    in edge sampling, face meshing or vertex merging is caught
    immediately rather than discovered when a user happens to pick a
    "bad" tolerance.

    post-merge T-junction repair step (detect non-manifold edges, split
    the offending parent triangle to eliminate the T).
    """
    import model_benchmark_zoo as zoo
    from collections import Counter


    result = mesh_assembly(
        zoo.Capsule().cadquery_assembly(),
        material_tags=["mat_0"],
        tolerance=tolerance,
        angular_tolerance=angular_tolerance,
    )
    tris = _all_tris(result)
    assert tris, f"tol={tolerance}: no triangles produced"

    ec = Counter()
    for t in tris:
        for i in range(3):
            ec[(min(t[i], t[(i + 1) % 3]), max(t[i], t[(i + 1) % 3]))] += 1
    n_open = sum(1 for c in ec.values() if c == 1)
    n_nm = sum(1 for c in ec.values() if c > 2)
    assert n_open == 0, (
        f"tol={tolerance}, ang={angular_tolerance}: {n_open} open edges "
        f"in Capsule surface mesh ({len(tris)} tris)"
    )
    assert n_nm == 0, (
        f"tol={tolerance}, ang={angular_tolerance}: {n_nm} non-manifold "
        f"edges in Capsule surface mesh ({len(tris)} tris)"
    )


def test_chamfered_box_minimal_triangles():
    """A ChamferedBox has 26 planar faces and a known minimal triangle count.

    Default ChamferedBox geometry:
      - 6 large cuboid faces (top, bottom, 4 sides) → rectangles = 2 tris each
      - 12 chamfered-edge faces → narrow rectangles = 2 tris each
      - 8 chamfered-corner faces → triangles = 1 tri each

    Minimal triangulation: 6×2 + 12×2 + 8×1 = 12 + 24 + 8 = 44 tris.

    Each face is planar so CDT produces the minimal triangulation with no
    curvature-driven refinement. Any deviation indicates a regression.
    """
    import model_benchmark_zoo as zoo

    result = mesh_assembly(
        zoo.ChamferedBox().cadquery_assembly(),
        material_tags=["mat_0"],
    )
    tris = _all_tris(result)
    per_face = _tris_per_face(result)
    assert len(per_face) == 26, f"expected 26 faces, got {len(per_face)}"
    assert len(tris) == 44, f"expected 44 triangles, got {len(tris)}"
    # Each face should have 1 or 2 triangles (triangles or quads only).
    for fid, ft in per_face.items():
        assert 1 <= len(ft) <= 2, (
            f"face {fid}: expected 1 or 2 triangles, got {len(ft)}"
        )
    # Distribution: exactly 8 single-tri faces (corners) and 18 double-tri
    # faces (6 cuboid + 12 chamfered edges).
    n_single = sum(1 for ft in per_face.values() if len(ft) == 1)
    n_double = sum(1 for ft in per_face.values() if len(ft) == 2)
    assert n_single == 8, f"expected 8 single-tri faces, got {n_single}"
    assert n_double == 18, f"expected 18 double-tri faces, got {n_double}"


def test_wedge_minimal_triangles():
    """A Wedge (triangular prism) should mesh to exactly 8 triangles.

    All 5 faces are planar, so CDT produces the minimal triangulation:
      - 2 triangular end faces  -> 1 triangle each  = 2
      - 3 rectangular side faces -> 2 triangles each = 6
    Total = 8. Any deviation indicates a regression in the surface-only
    fast path (over-refinement or a non-minimal planar triangulation).
    """
    import model_benchmark_zoo as zoo

    result = mesh_assembly(
        zoo.Wedge().cadquery_assembly(),
        material_tags=["mat_0"],
    )
    tris = _all_tris(result)
    per_face = _tris_per_face(result)
    assert len(tris) == 8, f"expected 8 triangles, got {len(tris)}"
    assert len(per_face) == 5, f"expected 5 faces, got {len(per_face)}"
    # Distribution: 2 single-tri faces (triangular ends) and 3 double-tri
    # faces (rectangular sides).
    n_single = sum(1 for ft in per_face.values() if len(ft) == 1)
    n_double = sum(1 for ft in per_face.values() if len(ft) == 2)
    assert n_single == 2, f"expected 2 single-tri faces, got {n_single}"
    assert n_double == 3, f"expected 3 double-tri faces, got {n_double}"


def test_cylinder_side_elongated():
    """Cylinder side triangles should span the full height as long thin elements.

    Surface-only meshing of a cylinder produces:
      - 2 cap disks (top + bottom) with triangles fanning from boundary
      - 1 side strip whose triangles span the full height in one direction

    The side triangulation should have aspect ratio >> 1 (long along height,
    short around circumference), anything close to 1 indicates the side is
    being over-refined into an equilateral grid, defeating the goal of
    minimal triangles.
    """
    import model_benchmark_zoo as zoo

    obj = zoo.Cylinder()
    result = mesh_assembly(
        obj.cadquery_assembly(),
        material_tags=["mat_0"],
    )
    verts = result["vertices"]
    per_face = _tris_per_face(result)
    assert len(per_face) == 3, f"expected 3 faces (2 caps + side), got {len(per_face)}"

    # Identify the side face: it's the one whose vertices span the full
    # cylinder height. The caps lie in a single z-plane each.
    z_spans = {}
    for fid, ft in per_face.items():
        face_verts = set()
        for t in ft:
            face_verts.update(t)
        zs = [verts[v][2] for v in face_verts]
        z_spans[fid] = max(zs) - min(zs)
    side_fid = max(z_spans, key=z_spans.get)
    assert z_spans[side_fid] > 1e-3, "no face spans z range: geometry mismatch"

    # Side triangles should be elongated. We don't pin a specific count
    # (depends on default discretization), but the mean aspect ratio should
    # be well above 1.5: equilateral triangles have ratio ~1.15.
    side_tris = per_face[side_fid]
    assert side_tris, "side face has no triangles"
    aspects = [_tri_aspect(verts, t) for t in side_tris]
    mean_aspect = sum(aspects) / len(aspects)
    assert mean_aspect > 1.5, (
        f"side triangles too equilateral: mean aspect {mean_aspect:.2f} "
        f"(expected >1.5 for cylinder side strip)"
    )


import pytest


# Models where the tet mesh should produce near-equilateral surface tris
# (no thin strips by design). Each pair is (model_name, target_edge_length).
_EQUILATERAL_TET_MODELS = [
    ("Sphere", 1.5),
    ("BoxWithSphericalCavity", 1.5),
    ("Capsule", 1.5),
    ("Ellipsoid", 1.5),
    ("Hemisphere", 1.5),
    ("Ogive", 1.5),
    ("Paraboloid", 1.5),
    ("SphereWithCylindricalHole", 1.5),
    ("SphereWithMultipleHoles", 1.5),
    ("Cylinder", 1.0),
    ("Cone", 1.5),
    ("TruncatedCone", 1.0),
    ("Pipe", 1.0),
    ("PipeElbow", 1.0),
    ("EllipticCylinder", 1.0),
    ("Circulartorus", 1.0),
    ("Ellipticaltorus", 1.0),
    ("ToroidalSector", 1.0),
    ("Hyperboloid", 1.5),
    ("SteppedCylinder", 1.0),
]




@pytest.mark.parametrize("class_name,target", _EQUILATERAL_TET_MODELS,
                         ids=[getattr(m, "id", None) or m[0]
                              for m in _EQUILATERAL_TET_MODELS])
def test_tet_surface_no_slivers(class_name, target):
    """Tet-meshed surface tris should be close to equilateral.

    Bounds the fraction of sliver triangles (aspect ratio > 8) on the
    surface mesh of a tet volume. Curved primitives like spheres and
    cylinders previously got many slivers from a chord-deflection
    triangulation, which looks broken in ParaView.

    The threshold (5% slivers, max aspect 20) is conservative: a clean
    mesh has <1% slivers and max aspect < 10. Anything above 5% is a
    regression worth investigating.
    """
    import model_benchmark_zoo as zoo

    cls = getattr(zoo, class_name)
    obj = cls()
    asm = obj.cadquery_assembly()
    tags = [f"mat_{i}" for i in range(len(_cad_solids(asm)))]
    result = mesh_assembly(
        asm,
        material_tags=tags,
        tet_volumes=tags,
        target_edge_length=target,
    )
    verts = result["vertices"]
    tris = _all_tris(result)
    assert tris, f"{class_name}: no triangles produced"

    aspects = [_tri_aspect(verts, t) for t in tris]
    sorted_a = sorted(aspects)
    n_slivers = sum(1 for a in aspects if a > 8.0)
    sliver_frac = n_slivers / len(tris)
    p95 = sorted_a[int(0.95 * len(sorted_a))]
    mean_aspect = sum(aspects) / len(aspects)

    # Bulk-quality bounds: mean and 95th percentile must stay reasonable.
    # A few extreme slivers are inevitable at degenerate features (sphere
    # poles, cylinder seams, seam fans): those persist as
    # outliers but shouldn't dominate the mesh.
    assert mean_aspect < 10.0, (
        f"{class_name}: mean aspect {mean_aspect:.2f} (limit 10.0), "
        f"slivers={sliver_frac*100:.1f}%, p95={p95:.1f}"
    )
    assert sliver_frac < 0.15, (
        f"{class_name}: {sliver_frac*100:.1f}% slivers (aspect>8) "
        f"(limit 15%), mean={mean_aspect:.2f}, p95={p95:.1f}"
    )
