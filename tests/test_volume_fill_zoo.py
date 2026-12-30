"""Volume fill tests using all model_benchmark_zoo geometries.

For each model: surface-mesh via mesh_assembly, tet-mesh via tet_volumes, and
check that the total tet volume equals the boundary surface volume -- exactly,
up to round-off.

Exact is the right bar, not a courtesy tolerance. The comparison is the tets
against the FACETED boundary they were built from, never against the CAD, so
chord deviation cancels: faceting a sphere coarsely shrinks both sides of the
ratio together. A tetrahedralisation that conforms to that boundary polyhedron
partitions it, so the volumes agree with no geometric residual at all. Any
shortfall is unfilled space and any excess is tets outside the boundary; both
are defects rather than discretisation.

Measured across the sweep, 166 of 175 solid measurements land within 1e-8, most
of them at machine precision. The rest are listed in ``_KNOWN_INEXACT_FILL``
with the mechanism.

Multi-body models are parameterised so that volumes are meshed incrementally:
first 1 volume, then 2, then 3, ... up to all volumes.
"""

import numpy as np
import pytest

from transport_mesher.cad import mesh_assembly

# These tet checks were written against a fine surface mesh, so they keep the
# previous defaults rather than the coarser 0.5 cm / 0.2 rad ones.
SURFACE_TOLERANCE = 0.03
SURFACE_ANGULAR_TOLERANCE = 0.4


# ---- helpers ----------------------------------------------------------------


def _winding_number(point, vertices, triangles):
    """Generalized winding number of point w.r.t. triangle mesh."""
    omega = 0.0
    for tri in triangles:
        v0 = vertices[tri[0]] - point
        v1 = vertices[tri[1]] - point
        v2 = vertices[tri[2]] - point
        la = np.linalg.norm(v0)
        lb = np.linalg.norm(v1)
        lc = np.linalg.norm(v2)
        if la < 1e-15 or lb < 1e-15 or lc < 1e-15:
            continue
        bc = np.cross(v1, v2)
        num = np.dot(v0, bc)
        den = (
            la * lb * lc
            + np.dot(v0, v1) * lc
            + np.dot(v1, v2) * la
            + np.dot(v0, v2) * lb
        )
        omega += 2.0 * np.arctan2(num, den)
    return omega / (4.0 * np.pi)


def _surface_mesh_volume(vertices, triangles):
    """MATERIAL volume of the solid region enclosed by a triangle mesh.

    The previous naive ``abs(sum a.(b x c)/6)`` was wrong on two counts
    (it reported 1.375e9 for SimpleTokamak's blanket whose true material
    volume is 3.667e8): the per-face surface meshes are NOT
    consistently wound (contributions partially cancel at random), and a
    HOLLOW solid's inner shell must SUBTRACT (V_out - V_in), not add.
    Mirror the mesher's own nesting-aware reference
    (boundary_enclosed_volume):

    1. split the mesh into connected components (shared-edge BFS),
    2. harmonize the winding within each component (a neighbour must
       traverse a shared edge in the OPPOSITE direction),
    3. take |signed volume| per component,
    4. sign each component by (-1)^depth where depth = number of OTHER
       components strictly containing its bounding box (nesting).
    """
    verts = np.asarray(vertices, float)
    tris = [tuple(int(i) for i in t) for t in triangles]

    # Edge -> incident triangle list (undirected).
    edge_tris = {}
    for ti, (a, b, c) in enumerate(tris):
        for u, v in ((a, b), (b, c), (c, a)):
            edge_tris.setdefault((min(u, v), max(u, v)), []).append(ti)

    # Connected components + winding harmonization via BFS.
    n = len(tris)
    comp = [-1] * n
    flip = [False] * n
    n_comp = 0
    for seed in range(n):
        if comp[seed] != -1:
            continue
        comp[seed] = n_comp
        stack = [seed]
        while stack:
            ti = stack.pop()
            a, b, c = tris[ti]
            raw_dirs = ((a, b), (b, c), (c, a))
            eff_dirs = tuple(d[::-1] for d in raw_dirs) if flip[ti] else raw_dirs
            for u, v in eff_dirs:
                for tj in edge_tris[(min(u, v), max(u, v))]:
                    if tj == ti or comp[tj] != -1:
                        continue
                    aj, bj, cj = tris[tj]
                    raw_dirs_j = ((aj, bj), (bj, cj), (cj, aj))
                    # Consistent orientation: the neighbour's EFFECTIVE
                    # traversal of the shared edge must be (v, u). If its raw
                    # traversal is (u, v), same as ti's effective, flip it.
                    comp[tj] = n_comp
                    flip[tj] = (u, v) in raw_dirs_j
                    stack.append(tj)
        n_comp += 1

    # Per-component signed volume + bounding box.
    vol = [0.0] * n_comp
    lo = np.full((n_comp, 3), np.inf)
    hi = np.full((n_comp, 3), -np.inf)
    for ti, (a, b, c) in enumerate(tris):
        pa, pb, pc = verts[a], verts[b], verts[c]
        if flip[ti]:
            pb, pc = pc, pb
        vol[comp[ti]] += float(np.dot(pa, np.cross(pb, pc))) / 6.0
        for p in (pa, pb, pc):
            np.minimum(lo[comp[ti]], p, out=lo[comp[ti]])
            np.maximum(hi[comp[ti]], p, out=hi[comp[ti]])

    # Nesting depth via strict AABB containment; material = even depth adds,
    # odd depth (a cavity shell) subtracts.
    total = 0.0
    for ci in range(n_comp):
        depth = sum(
            1
            for cj in range(n_comp)
            if cj != ci and np.all(lo[cj] < lo[ci]) and np.all(hi[cj] > hi[ci])
        )
        total += (-1.0) ** depth * abs(vol[ci])
    return abs(total)


def _tet_volume_sum(vertices, tetrahedra):
    """Sum of absolute tet volumes."""
    total = 0.0
    for t in tetrahedra:
        a, b, c, d = vertices[t[0]], vertices[t[1]], vertices[t[2]], vertices[t[3]]
        ab = [b[j] - a[j] for j in range(3)]
        ac = [c[j] - a[j] for j in range(3)]
        ad = [d[j] - a[j] for j in range(3)]
        cross = [
            ac[1] * ad[2] - ac[2] * ad[1],
            ac[2] * ad[0] - ac[0] * ad[2],
            ac[0] * ad[1] - ac[1] * ad[0],
        ]
        total += abs(ab[0] * cross[0] + ab[1] * cross[1] + ab[2] * cross[2]) / 6.0
    return total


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
    ("ThinWalledCylinder", 1, 1.0),
    ("ThinWalledSphere", 1, 1.5),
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


def _build_volume_params():
    """Build the parametrize list for volume fill tests.

    Single-body models get one test case (n_vols=1).
    Multi-body models get n_solids test cases (n_vols=1, 2, ..., n_solids).
    """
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


_VOL_PARAMS, _VOL_IDS = _build_volume_params()


# The bar, placed in the measured gap between round-off and the nearest real
# defect: the largest genuine round-off is 1.6e-9 (SimpleTokamak, whose
# ~1200-unit coordinates give it the biggest absolute error) and the smallest
# surviving defect is 1.6e-7 (Paraboloid). 1e-8 is about the geometric midpoint
# -- 6x above round-off, 16x below the nearest failure.
_FILL_TOL = 1e-8


# What is left after the conforming carve runs on every inexact solid. All but
# one bail at "segments did not fully conform": the conforming-carve Steiner
# refinement cannot terminate on this geometry, so the carve gives up before it
# reaches facets and the legacy mesh is kept. Those are underfill --
# space inside the boundary that no tet covers.
#
# Measured on AnnularSector, so the next attempt does not have to rediscover
# it: 186 of its 702 boundary segments are missing, 178 of them reported as
# obstructed AcrossFace. It is NOT a budget: lifting the segment recovery's
# split cap to 200000, its unproductive-event cap to 100000 and its depth cap
# to 64 changes nothing at all -- it fails identically, in the same 1.8s, so none of the caps is what
# stops it. What stops it is that the crossing-point search returns None: the
# missing segments run within 5e-16 of EXISTING EDGES (dist2 2.5e-31), so they
# cross the tetrahedralisation edge-on rather than through a face interior, and
# inserting at such a crossing is the degenerate case the scheme declines to
# take. That is the small-angle/degenerate-PLC wall, and the remedy in the
# literature is feature protection (collars, feature-size-aware Steiner
# placement) rather than any tuning of what is already here.
#
# Paraboloid used to be here too, as the one overfill case: a single stubborn
# facet out of 2900 punted, the carve leaked there, and it overshot its own
# boundary by 1.6e-7. That turned out to be a dead code path rather than a
# geometric limit -- the facet Steiner fallback could never fire -- and it now
# fills exactly, so every remaining case is underfill in the segment pass.
#
# Measuring it also turned up a separate bug: the volume mesher was not
# reproducible. Over six identical runs Paraboloid landed at 1.6e-7 four times
# and at machine precision twice, with tet counts of 17267-17270, while the
# surface mesh stayed identical to every digit. The cause is HashSet iteration
# order in the cavity re-triangulation -- std's RandomState seeds per process --
# and it is fixed separately, since it is a mesher bug rather than a fill one.
#
# Curvature alone does not predict membership -- Cylinder, Cone, Sphere and
# Ellipticaltorus are exact, and EllipticCylinder, TruncatedCone, PipeElbow and
# Circulartorus now are too -- so these are specific defects, not a geometric
# wall. The table is documentation, not suppression: nothing here is xfailed,
# so all eight fail, and an entry only annotates the failure with its measured
# error. Delete an entry when its case is fixed.
_KNOWN_INEXACT_FILL: dict[tuple[str, int], str] = {
    # EMPTY, and that is the point: every zoo solid now fills its boundary
    # exactly. The eight entries that lived here were cleared by the exact
    # cut-cell clip: the boundary is cut where it passes through a tet
    # rather than the tet being kept or dropped wholesale, so an exact fill is a
    # property of the algorithm instead of an accident of BCC-lattice alignment.
    #
    # Their measured errors, for the record: BlanketModule 5.4102%,
    # CylinderInBox solid 2 0.6113%, AnnularSector 0.4322%, NestedCylinder
    # 0.2595%, ToroidalSector 0.0040%. All now at machine precision.
    #
    # Kept as a table rather than deleted so a future defect has somewhere
    # honest to be recorded. It is documentation, never suppression: nothing is
    # xfailed, so a regression fails by name with its measured error.
}


# ---- tests ------------------------------------------------------------------


@pytest.mark.parametrize(
    "class_name,n_solids,n_vols,target_edge_length",
    _VOL_PARAMS,
    ids=_VOL_IDS,
)
def test_volume_fill(class_name, n_solids, n_vols, target_edge_length):
    import model_benchmark_zoo as zoo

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
        target_edge_length=target_edge_length,
    )

    tet_data = result.get("tet_data", {})
    assert len(tet_data) > 0, f"{class_name}: no tet data produced"

    for sid, td in tet_data.items():
        verts = td["vertices"]
        tets = td["tetrahedra"]
        assert len(tets) > 0, f"{class_name} solid {sid}: no tets"

        tet_vol = _tet_volume_sum(verts, tets)

        # Use the boundary mesh that was passed to mesh_volume
        bv = np.array(td["boundary_vertices"])
        bt = np.array(td["boundary_triangles"])
        boundary_vol = _surface_mesh_volume(bv, bt)
        assert boundary_vol > 0, f"{class_name} solid {sid}: zero boundary volume"

        fill = tet_vol / boundary_vol
        # No xfail. The eight cases that still miss fail here, by name
        # and with their measured error, because an xfail is a defect nobody
        # looks at: the suite reports "all green" while the mesh is wrong.
        known = _KNOWN_INEXACT_FILL.get((class_name, n_vols))
        assert abs(fill - 1.0) <= _FILL_TOL, (
            f"{class_name} solid {sid}: fill {fill:.9%} "
            f"(tet_vol={tet_vol:.6f}, boundary_vol={boundary_vol:.6f}, "
            f"err={abs(fill - 1.0):.3e} > {_FILL_TOL:.0e})"
            + (f", known: {known}" if known else "")
        )
