"""
Parallel + CDT benchmark: 16 hexadecagon prisms in a 4x4 grid.

Combines both advantages of transport-mesher:
  1. CDT produces minimal triangles per planar face (2 per quad face)
  2. DAG scheduler meshes all 16 solids in parallel (16 threads)

Each prism is a regular 16-sided polygon extruded into a prism,
arranged in a 4x4 grid with spacing 15.

Requirements:
    pip install cadquery transport-mesher
"""

import math
import time

import cadquery as cq
import transport_mesher
from transport_mesher.cad import mesh_assembly

# ---------------------------------------------------------------------------
#  Configuration
# ---------------------------------------------------------------------------

transport_mesher.set_thread_count(16)


# ---------------------------------------------------------------------------
#  Build assembly: 16 hexadecagon prisms in a 4x4 grid
# ---------------------------------------------------------------------------

def make_prism(x_offset, y_offset):
    """Create a single 16-sided prism at the given offset."""
    points = [
        (5 * math.cos(2 * math.pi * i / 16), 5 * math.sin(2 * math.pi * i / 16))
        for i in range(16)
    ]
    return cq.Workplane("XY").polyline(points).close().extrude(10).translate(
        (x_offset, y_offset, 0)
    )


def build_assembly():
    assembly = cq.Assembly()
    for i in range(4):
        for j in range(4):
            prism = make_prism(i * 15, j * 15)
            assembly.add(prism, name=f"prism_{i}_{j}")
    return assembly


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
    print("  BENCHMARK: 16x16 assembly (16 hexadecagon prisms, 4x4 grid)")
    print("  Tests parallel meshing + CDT minimal triangles")
    print("  transport-mesher: 16 threads, DAG scheduler, CDT on planar faces")
    print("=" * 70)
    print()

    assembly = build_assembly()
    tags = ["iron"] * 16

    # --- transport-mesher ---
    print("Meshing with transport-mesher (16 threads, CDT) ...")
    t0 = time.time()
    result = mesh_assembly(assembly, material_tags=tags)
    mesher_time = time.time() - t0
    mesher_tris = sum(
        len(t) for faces in result["triangles_by_solid_by_face"].values()
        for t in faces.values()
    )

    watertight, bdy, nm = check_watertight(result)
    n_solids = len(result["triangles_by_solid_by_face"])
    total_faces = sum(
        len(faces) for faces in result["triangles_by_solid_by_face"].values()
    )
    avg_tris_per_face = mesher_tris / total_faces if total_faces > 0 else 0

    print(f"  mesher: {mesher_tris:,} triangles, {n_solids} solids, {total_faces} faces, {mesher_time:.2f}s")
    print(f"  Average tris/face: {avg_tris_per_face:.1f}")
    print(f"  Watertight: {watertight} (boundary edges: {bdy}, non-manifold: {nm})")
