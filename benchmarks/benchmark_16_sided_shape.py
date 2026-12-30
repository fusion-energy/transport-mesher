"""
CDT benchmark: 16-sided prism (hexadecagon).

Demonstrates transport-mesher's CDT mesher producing minimal triangles for a
planar-faced shape.  A regular 16-sided polygon (hexadecagon) extruded
into a prism has 18 planar faces (16 sides + top + bottom).  transport-mesher's
CDT should produce exactly 2 triangles per face = 32 for the sides,
plus a fan on top and bottom.

Requirements:
    pip install cadquery transport-mesher
"""

import math
import time

import cadquery as cq
import transport_mesher
from transport_mesher.cad import mesh_shape

# ---------------------------------------------------------------------------
#  Configuration
# ---------------------------------------------------------------------------

transport_mesher.set_thread_count(16)


# ---------------------------------------------------------------------------
#  Build geometry: regular 16-sided polygon extruded into a prism
# ---------------------------------------------------------------------------

def build_hexadecagon_prism():
    points = [
        (5 * math.cos(2 * math.pi * i / 16), 5 * math.sin(2 * math.pi * i / 16))
        for i in range(16)
    ]
    shape = cq.Workplane("XY").polyline(points).close().extrude(10)
    return shape


# ---------------------------------------------------------------------------
#  Watertight check
# ---------------------------------------------------------------------------

def check_watertight(result):
    """Verify mesh is watertight: every edge shared by exactly 2 triangles."""
    from collections import Counter
    edge_count = Counter()
    for faces in result["triangles_by_solid_by_face"].values():
        for face_tris in faces.values():
            for t in face_tris:
                for k in range(3):
                    a, b = t[k], t[(k + 1) % 3]
                    edge_count[(min(a, b), max(a, b))] += 1
    boundary = sum(1 for c in edge_count.values() if c == 1)
    non_manifold = sum(1 for c in edge_count.values() if c > 2)
    return boundary == 0 and non_manifold == 0, boundary, non_manifold


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("  BENCHMARK: 16-sided prism (hexadecagon)")
    print("  Tests CDT minimal-triangle output on planar faces")
    print("  Expected: ~2 tris per rectangular side face = 32 for sides")
    print("           + 14 tris each for top/bottom 16-gon = 28")
    print("           = ~60 total triangles")
    print("=" * 70)
    print()

    shape = build_hexadecagon_prism()
    # Extract the CadQuery solid for mesh_shape
    solid = shape.val()

    # --- transport-mesher ---
    print("Meshing with transport-mesher (CDT, 16 threads) ...")
    t0 = time.time()
    result = mesh_shape(solid, "iron")
    mesher_time = time.time() - t0
    mesher_tris = sum(
        len(t) for faces in result["triangles_by_solid_by_face"].values()
        for t in faces.values()
    )

    # Count per-face triangles
    face_tri_counts = {}
    for faces in result["triangles_by_solid_by_face"].values():
        for fid, ftris in faces.items():
            face_tri_counts[fid] = len(ftris)

    watertight, bdy, nm = check_watertight(result)
    print(f"  mesher: {mesher_tris:,} triangles across {len(face_tri_counts)} faces, {mesher_time:.3f}s")
    print(f"  Per-face triangle counts: {sorted(face_tri_counts.values())}")
    print(f"  Watertight: {watertight} (boundary edges: {bdy}, non-manifold: {nm})")
