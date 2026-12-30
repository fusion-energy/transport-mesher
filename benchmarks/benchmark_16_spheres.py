"""
Parallel meshing benchmark: 16 spheres in a 4x4 grid.

Times transport-mesher's DAG-scheduler parallel meshing on an assembly
with 16 independent solids.  Each sphere has radius=5,
spaced 15 apart, tagged as "iron".

transport-mesher meshes all 16 solids in parallel using its DAG scheduler (16 threads).

Requirements:
    pip install cadquery transport-mesher
"""

import time

import cadquery as cq
import transport_mesher
from transport_mesher.cad import mesh_assembly

# ---------------------------------------------------------------------------
#  Configuration
# ---------------------------------------------------------------------------

transport_mesher.set_thread_count(16)


# ---------------------------------------------------------------------------
#  Build assembly: 16 spheres in a 4x4 grid
# ---------------------------------------------------------------------------

def build_assembly():
    assembly = cq.Assembly()
    for i in range(4):
        for j in range(4):
            s = cq.Workplane().sphere(5).translate((i * 15, j * 15, 0))
            assembly.add(s, name=f"sphere_{i}_{j}")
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
    print("  BENCHMARK: 16 spheres (4x4 grid)")
    print("  transport-mesher: 16 threads, DAG scheduler")
    print("=" * 70)
    print()

    assembly = build_assembly()
    tags = ["iron"] * 16

    # --- transport-mesher ---
    print("Meshing with transport-mesher (16 threads) ...")
    t0 = time.time()
    result = mesh_assembly(assembly, material_tags=tags)
    mesher_time = time.time() - t0
    mesher_tris = sum(
        len(t) for faces in result["triangles_by_solid_by_face"].values()
        for t in faces.values()
    )

    watertight, bdy, nm = check_watertight(result)
    print(f"  mesher: {mesher_tris:,} triangles, {mesher_time:.2f}s")
    print(f"  Watertight: {watertight} (boundary edges: {bdy}, non-manifold: {nm})")
