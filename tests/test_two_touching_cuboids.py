"""TwoTouchingCuboids integration test.

Meshes two touching cuboids with imprinting:
  - Solid 1 (large, 10x10x10): tet mesh with target_edge_length=2.0
  - Solid 2 (small, 4x4x4): surface-only mesh with tolerance=0.1

Tests:
  - Watertightness (nm=0, bdy=0 per solid including shared face)
  - Equilateral quality on tet-meshed faces
  - Gradient: non-shared surface-only faces are coarser than shared faces
  - Triangle counts are reasonable
"""

import math
from collections import Counter

import cadquery as cq
import pytest

from transport_mesher.cad import SolidConfig, mesh_assembly


@pytest.fixture(scope="module")
def two_cubes_result(tmp_path_factory):
    # Build the geometry the suite's expectations are tuned to (a 10 cm cube
    # with a 4 cm cube centred on its +x face) and round-trip it through a
    # STEP file so the named-solid importStep path is still what gets
    # exercised. (Previously read a machine-local .stp: unusable on CI.)
    big = cq.Workplane().box(10, 10, 10)
    small = cq.Workplane("YZ", origin=(5 + 2, 0, 0)).box(4, 4, 4)
    gen = cq.Assembly()
    gen.add(big, name="big_cuboid")
    gen.add(small, name="small_cuboid")
    stp = str(tmp_path_factory.mktemp("ttc") / "TwoTouchingCuboids.stp")
    gen.save(stp, "STEP")
    assembly = cq.Assembly()
    assembly = assembly.importStep(stp)
    solid_names = [
        name
        for name, child in assembly.objects.items()
        if (child.obj if hasattr(child, "obj") else child) is not None
    ]
    return mesh_assembly(
        assembly,
        solid_config=[
            SolidConfig(solid_names[0], target_edge_length=2.0),
            SolidConfig(solid_names[1], tolerance=0.1, angular_tolerance=0.1),
        ],
        imprint="partial",
    )


def _edge_counts(faces, include_empty_from=None, all_faces=None):
    """Count edge references across all faces of a solid.

    If include_empty_from is a solid id and all_faces is the full dict,
    empty (shared) faces are filled from the first solid that has them.
    """
    ec = Counter()
    for fid, tris in faces.items():
        actual = tris
        if not actual and include_empty_from is not None and all_faces is not None:
            for sid2, faces2 in all_faces.items():
                if fid in faces2 and faces2[fid]:
                    actual = faces2[fid]
                    break
        for t in actual:
            for k in range(3):
                e = (min(t[k], t[(k + 1) % 3]), max(t[k], t[(k + 1) % 3]))
                ec[e] += 1
    return ec


def _face_info(result, sid, fid):
    """Return (n_tris, verts_set, coord_ranges) for a face."""
    tris = result["triangles_by_solid_by_face"][sid].get(fid, [])
    if not tris:
        # Check if another solid has this face's triangles (shared)
        for sid2, faces2 in result["triangles_by_solid_by_face"].items():
            if fid in faces2 and faces2[fid]:
                tris = faces2[fid]
                break
    verts = set()
    for t in tris:
        verts.update(t)
    xs = [result["vertices"][v][0] for v in verts] if verts else [0]
    ys = [result["vertices"][v][1] for v in verts] if verts else [0]
    zs = [result["vertices"][v][2] for v in verts] if verts else [0]
    return len(tris), verts, (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


def _tri_edge_ratio(v0, v1, v2):
    """Shortest/longest edge ratio (1.0 = equilateral)."""
    edges = [
        math.dist(v0, v1),
        math.dist(v1, v2),
        math.dist(v2, v0),
    ]
    return min(edges) / max(edges) if max(edges) > 0 else 0


def _face_quality(result, sid, fid):
    """Return (min_ratio, median_ratio, n_bad) for a face."""
    verts = result["vertices"]
    tris = result["triangles_by_solid_by_face"][sid].get(fid, [])
    ratios = []
    for t in tris:
        ratios.append(_tri_edge_ratio(verts[t[0]], verts[t[1]], verts[t[2]]))
    if not ratios:
        return 0, 0, 0
    ratios.sort()
    n_bad = sum(1 for r in ratios if r < 0.5)
    return ratios[0], ratios[len(ratios) // 2], n_bad


# ---- Watertightness ----


def test_no_nonmanifold_edges(two_cubes_result):
    """Both solids must have zero non-manifold edges."""
    r = two_cubes_result
    for sid, faces in r["triangles_by_solid_by_face"].items():
        ec = _edge_counts(
            faces,
            include_empty_from=sid,
            all_faces=r["triangles_by_solid_by_face"],
        )
        nm = sum(1 for c in ec.values() if c > 2)
        assert nm == 0, f"solid {sid} has {nm} non-manifold edges"


def test_no_boundary_edges(two_cubes_result):
    """Both solids must be watertight (bdy=0) when shared face is included."""
    r = two_cubes_result
    for sid, faces in r["triangles_by_solid_by_face"].items():
        ec = _edge_counts(
            faces,
            include_empty_from=sid,
            all_faces=r["triangles_by_solid_by_face"],
        )
        bdy = sum(1 for c in ec.values() if c == 1)
        assert bdy == 0, f"solid {sid} has {bdy} boundary edges"


# ---- Equilateral quality on tet-meshed solid ----


def test_tet_faces_equilateral(two_cubes_result):
    """Faces of solid 1 (tet-meshed) should have good equilateral quality.

    Faces 1, 4, 5, 6, 7 (non-frame, non-shared) should have zero bad
    triangles (edge ratio < 0.5) and median ratio > 0.7.
    """
    r = two_cubes_result
    faces = r["triangles_by_solid_by_face"][1]
    for fid in faces:
        n_tris, verts_set, (xmin, xmax, ymin, ymax, zmin, zmax) = _face_info(r, 1, fid)
        if n_tris == 0:
            continue
        # Skip the frame (the +x face with the imprinted hole: bridging an
        # annulus forces elongated triangles) and the small shared face.
        # Frame detection is STRUCTURAL: a face with a hole has two boundary
        # loops. (The old heuristic also required n_tris > 40, tuned to a
        # finer mesher era, today's coarse 12-triangle frame slipped past
        # the skip and failed the quality bar it was never meant to meet.)
        from collections import Counter

        ec = Counter()
        for t in faces[fid]:
            for i in range(3):
                a, b = t[i], t[(i + 1) % 3]
                ec[(min(a, b), max(a, b))] += 1
        bdy = {e for e, c in ec.items() if c == 1}
        # Count boundary loops by following vertex adjacency.
        adj = {}
        for a, b in bdy:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
        loops = 0
        unvisited = set(adj)
        while unvisited:
            loops += 1
            stack = [next(iter(unvisited))]
            while stack:
                vtx = stack.pop()
                if vtx not in unvisited:
                    continue
                unvisited.discard(vtx)
                stack.extend(adj[vtx])
        xr, yr, zr = xmax - xmin, ymax - ymin, zmax - zmin
        is_frame = loops >= 2
        is_shared = n_tris <= 20 and max(xr, yr, zr) < 5
        if is_frame or is_shared:
            continue

        min_r, med_r, n_bad = _face_quality(r, 1, fid)
        assert n_bad == 0, f"face {fid}: {n_bad} triangles with edge ratio < 0.5"
        assert med_r > 0.7, f"face {fid}: median edge ratio {med_r:.3f} < 0.7"


# ---- Gradient: surface-only faces should be coarse ----


def test_surface_only_nonshared_faces_coarse(two_cubes_result):
    """Non-shared surface-only faces should have few triangles (gradient effect)."""
    r = two_cubes_result
    faces = r["triangles_by_solid_by_face"][2]
    for fid, tris in faces.items():
        if not tris:
            continue  # shared face
        assert len(tris) <= 10, (
            f"surface-only face {fid}: {len(tris)} tris (expected <=10 from gradient)"
        )


def test_surface_only_total_tris(two_cubes_result):
    """Total surface-only triangle count should be much less than tet solid."""
    r = two_cubes_result
    tet_tris = sum(
        len(t)
        for t in r["triangles_by_solid_by_face"][1].values()
    )
    surface_only_tris = sum(
        len(t)
        for t in r["triangles_by_solid_by_face"][2].values()
    )
    assert surface_only_tris < tet_tris * 0.2, (
        f"surface-only ({surface_only_tris}) should be much less than tet solid ({tet_tris})"
    )


def test_far_face_minimal(two_cubes_result):
    """The face of solid 2 furthest from the shared face should be very coarse."""
    r = two_cubes_result
    faces = r["triangles_by_solid_by_face"][2]
    # Find the face at x=9 (far face of small cuboid)
    for fid, tris in faces.items():
        if not tris:
            continue
        vset = set()
        for t in tris:
            vset.update(t)
        xs = [r["vertices"][v][0] for v in vset]
        if max(xs) - min(xs) < 0.01 and min(xs) > 8:
            assert len(tris) <= 4, (
                f"far face {fid}: {len(tris)} tris (expected <=4)"
            )


# ---- Tet mesh exists ----


def test_tet_mesh_generated(two_cubes_result):
    """Volume mesh should be generated for solid 1."""
    r = two_cubes_result
    assert "tet_data" in r, "no tet_data in result"
    assert len(r["tet_data"]) > 0, "tet_data is empty"
    for sid, td in r["tet_data"].items():
        assert len(td["tetrahedra"]) > 100, (
            f"solid {sid}: only {len(td['tetrahedra'])} tets"
        )
