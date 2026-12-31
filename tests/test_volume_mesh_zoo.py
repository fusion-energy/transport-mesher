"""Volume mesh quality tests using all model_benchmark_zoo geometries.

Each model is tet-meshed and checked for:
- Presence of tetrahedra
- Mean tet edge length within 50% of target (or of _EDGE_SCALE, for solids
  thinner than the target)
- No edge longer than 8x target
- No degenerate tets
- Watertight surface (0 open edges)

Multi-body models are parameterised so that volumes are meshed incrementally:
first 1 volume, then 2, then 3, ... up to all volumes.
"""

from collections import Counter

import numpy as np
import pytest

from transport_mesher.cad import mesh_assembly

# These tet checks were written against a fine surface mesh, so they keep the
# previous defaults rather than the coarser 0.5 cm / 0.2 rad ones.
SURFACE_TOLERANCE = 0.03
SURFACE_ANGULAR_TOLERANCE = 0.4


# ---- helpers ----------------------------------------------------------------


def _tet_volumes(verts, tets):
    """Volume of each tet."""
    p = np.asarray(verts, float).reshape(-1, 3)[np.asarray(tets).reshape(-1, 4)]
    return np.abs(np.linalg.det(p[:, 1:] - p[:, :1])) / 6


def _tet_edge_lengths(vertices, tetrahedra):
    """The six edge lengths of each tet, one tet after another."""
    p = np.asarray(vertices, float).reshape(-1, 3)[np.asarray(tetrahedra).reshape(-1, 4)]
    i, j = np.triu_indices(4, 1)
    return np.linalg.norm(p[:, i] - p[:, j], axis=2).ravel()


def _surface_open_edges(triangles):
    edges = Counter()
    for t in triangles:
        for i in range(3):
            a, b = t[i], t[(i + 1) % 3]
            edges[(min(a, b), max(a, b))] += 1
    return sum(1 for c in edges.values() if c == 1)


def _make_tags(n):
    return [f"mat_{i}" for i in range(n)]


# ---- model registry ---------------------------------------------------------

# (class_name, n_solids, target_edge_length)
_SINGLE_BODY = [
    ("AnnularSector", 1, 1.0),
    ("BoxWithSphericalCavity", 1, 1.5),
    ("Capsule", 1, 1.5),
    ("ChamferedBox", 1, 1.0),
    ("Circulartorus", 1, 1.0),
    ("Cone", 1, 1.5),
    ("Cuboid", 1, 1.0),
    ("Cylinder", 1, 1.0),
    ("CylindricalIntersection", 1, 1.0),
    ("Ellipsoid", 1, 1.5),
    ("EllipticCylinder", 1, 1.0),
    ("Ellipticaltorus", 1, 1.0),
    ("Hemisphere", 1, 1.5),
    ("HexagonalPrism", 1, 1.0),
    ("Hyperboloid", 1, 1.5),
    ("LShaped", 1, 1.0),
    ("Ogive", 1, 1.5),
    ("Paraboloid", 1, 1.5),
    ("Pipe", 1, 1.0),
    ("PipeElbow", 1, 1.0),
    ("Pyramid", 1, 1.0),
    ("Sphere", 1, 1.5),
    ("SphereWithCylindricalHole", 1, 1.5),
    ("SphereWithMultipleHoles", 1, 1.5),
    ("Tetrahedral", 1, 1.0),
    ("ThinPlate", 1, 0.5),
    # wall_thickness=0.2: target must fit across the wall.
    ("ThinWalledCylinder", 1, 0.1),
    # wall_thickness=0.5 (r 4.5..5), same constraint: the old 1.5 target was
    # geometrically unsatisfiable (isotropic tets in a 0.5 shell cannot have
    # mean edge >= 0.75, the assert floor; measured mean 0.685).
    ("ThinWalledSphere", 1, 0.4),
    ("ToroidalSector", 1, 1.0),
    ("TruncatedCone", 1, 1.0),
    ("Wedge", 1, 1.0),
]

_MULTI_BODY = [
    ("BlanketModule", 3, 1.5),
    ("CladdedPlate", 3, 1.0),
    ("ConcentricCylinders", 3, 1.0),
    ("CrossJunction", 3, 1.0),
    ("CubicLattice", 9, 1.0),
    ("CylinderInBox", 2, 1.0),
    ("DivertorMonoblock", 2, 1.0),
    ("EccentricNestedCylinders", 2, 1.0),
    ("FuelPinCell", 3, 1.0),
    ("HexagonalLatticeCell", 2, 1.0),
    ("NestedCylinder", 2, 1.0),
    ("NestedSphere", 2, 1.5),
    ("Nestedtorus", 4, 1.5),
    ("Oktavian", 2, 1.5),
    ("OverlappingSpheres", 2, 1.5),
    ("PebbleBedCell", 4, 1.5),
    # SimpleTokamak is ~1200 units across (every other zoo model is ~10): at
    # target 1.5 the BCC lattice implies ~141M interior points (~850M tets):
    # infeasible (it ground >1.5h before the mesher learned to refuse).
    # Target 30 ≈ the size used on large models → ~36k points, a real test.
    ("SimpleTokamak", 2, 30.0),
    ("SphereInBox", 2, 1.5),
    ("SteppedCylinder", 2, 1.0),
    ("TJunction", 2, 1.0),
    ("ThinGap", 2, 0.5),
    ("ThreeTouchingCuboids", 3, 1.0),
    ("TwoTetrahedrons", 2, 1.0),
    ("TwoTouchingCuboids", 2, 1.0),
]


# Solids too thin, or curved too tightly, for tets of the target's size: the
# mean edge (by volume) is checked against this length instead. Nestedtorus is meshed at
# 1.5, but its core torus has minor radius 1 and its shells are 1 thick, so
# its tets have edges near 1 once the thin parts are meshed well
# (mesh_improve's vertex insertion): its core comes to 0.72 on average.
_EDGE_SCALE = {"Nestedtorus": 1.0}
# The same for one solid of a model. Oktavian's steel shell is 0.2 thick, and edges
# in a thin wall are made shorter, to at most 6 times its thickness.
_EDGE_SCALE_OF_SOLID = {("Oktavian", 2): 0.8}


def _build_params():
    params = []
    ids = []
    for name, n_solids, tel in _SINGLE_BODY:
        params.append((name, n_solids, 1, tel))
        ids.append(name)
    for name, n_solids, tel in _MULTI_BODY:
        for k in range(1, n_solids + 1):
            params.append((name, n_solids, k, tel))
            ids.append(f"{name}_{k}vol")
    return params, ids


_PARAMS, _IDS = _build_params()


# ---- tests ------------------------------------------------------------------


@pytest.mark.parametrize(
    "class_name,n_solids,n_vols,target",
    _PARAMS,
    ids=_IDS,
)
def test_volume_mesh(class_name, n_solids, n_vols, target):
    import model_benchmark_zoo as zoo

    # No xfails here, and nothing in this suite needs one. Both cases that had
    # them pass: OverlappingSpheres was xfailed for "known geometry issues" that
    # were never measured, and SimpleTokamak for one degenerate sliver tet in
    # its ~500k-tet result that earlier work has since cleared -- measured
    # at min|vol| 1.016e-12 against the 1e-12 assertion below, so it clears by
    # only 1.6% and is worth watching rather than assuming.

    cls = getattr(zoo, class_name)
    obj = cls()
    tags = _make_tags(n_solids)
    tet_vol_tags = tags[:n_vols]

    result = mesh_assembly(
        obj.cadquery_assembly(),
        material_tags=tags,
        tet_volumes=tet_vol_tags,
        tolerance=SURFACE_TOLERANCE,
        angular_tolerance=SURFACE_ANGULAR_TOLERANCE,
        target_edge_length=target,
    )

    # Surface watertight check
    all_tris = []
    for sid in result["triangles_by_solid_by_face"]:
        for fid_tris in result["triangles_by_solid_by_face"][sid].values():
            all_tris.extend(fid_tris)
    open_edges = _surface_open_edges(all_tris)
    assert open_edges == 0, f"{class_name}: {open_edges} open edges"

    # Per-volume tet quality checks
    tet_data = result.get("tet_data", {})
    assert len(tet_data) > 0, f"{class_name}: no tet data"

    for sid, td in tet_data.items():
        tets = td["tetrahedra"]
        verts = td["vertices"]
        assert len(tets) > 0, f"{class_name} solid {sid}: no tets"

        el = _tet_edge_lengths(verts, tets)
        # Weighted by volume: a surface that bends too tightly for the target
        # has many small tets behind it, which fill little of the solid.
        weight = _tet_volumes(verts, tets)
        mean = np.average(el.reshape(len(tets), -1).mean(axis=1), weights=weight)
        mx = el.max()

        scale = _EDGE_SCALE_OF_SOLID.get(
            (class_name, int(sid)), _EDGE_SCALE.get(class_name, target)
        )
        assert abs(mean - scale) / scale < 0.5, (
            f"{class_name} solid {sid}: mean edge {mean:.3f} vs {scale}"
        )
        assert mx < target * 8.0, (
            f"{class_name} solid {sid}: max edge {mx:.3f}"
        )

        # No degenerate tets
        varr = np.array(verts)
        degen = 0
        for t in tets:
            v0, v1, v2, v3 = varr[t[0]], varr[t[1]], varr[t[2]], varr[t[3]]
            vol = abs(np.dot(v1 - v0, np.cross(v2 - v0, v3 - v0))) / 6.0
            if vol < 1e-12:
                degen += 1
        assert degen == 0, f"{class_name} solid {sid}: {degen} degenerate tets"

        # Boundary mesh must not contain duplicate vertex positions.
        # Each face's mesh historically carried its own copy of shared-edge
        # verts, and the volume mesher received the concatenated per-face
        # mesh without an intermediate vertex merge: leaving 50-150
        # coincident-position pairs and a handful of degenerate boundary
        # triangles. Watertight surface checks (count==1 edges) hide this
        # because the duplicate vert pairs each pair with their own
        # adjacent tris. The check below catches it directly.
        bv = np.array(td["boundary_vertices"])
        if len(bv) > 0:
            keys = [tuple(round(float(p[j]), 6) for j in range(3)) for p in bv]
            from collections import Counter
            dup_count = sum(c for c in Counter(keys).values() if c > 1)
            assert dup_count == 0, (
                f"{class_name} solid {sid}: {dup_count} duplicate vert "
                f"positions in boundary mesh ({len(bv)} verts total)"
            )
