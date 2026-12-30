"""Volume meshing benchmark: times mesh_volume on various geometries and sizes.

Tests the raw Rust mesh_volume function via Python bindings on:
- Small cube (5x5x5, h=1.5)
- Medium cube (10x10x10, h=1.0)
- UV sphere (r=5, h=1.0)
- Large cube (10x10x10, h=0.5)
"""

import math
import time

from transport_mesher import VolumeInput, mesh_volume


def unit_cube(scale=1.0):
    verts = [
        [0, 0, 0], [scale, 0, 0], [scale, scale, 0], [0, scale, 0],
        [0, 0, scale], [scale, 0, scale], [scale, scale, scale], [0, scale, scale],
    ]
    tris = [
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ]
    return verts, tris


def uv_sphere(radius, n_lat=16, n_lon=32):
    verts = []
    tris = []
    verts.append([0.0, 0.0, radius])
    for i in range(1, n_lat):
        phi = math.pi * i / n_lat
        for j in range(n_lon):
            theta = 2 * math.pi * j / n_lon
            verts.append([
                radius * math.sin(phi) * math.cos(theta),
                radius * math.sin(phi) * math.sin(theta),
                radius * math.cos(phi),
            ])
    bottom = len(verts)
    verts.append([0.0, 0.0, -radius])
    for j in range(n_lon):
        tris.append([0, 1 + j, 1 + (j + 1) % n_lon])
    for i in range(n_lat - 2):
        for j in range(n_lon):
            c = 1 + i * n_lon + j
            cn = 1 + i * n_lon + (j + 1) % n_lon
            b = 1 + (i + 1) * n_lon + j
            bn = 1 + (i + 1) * n_lon + (j + 1) % n_lon
            tris.append([c, b, cn])
            tris.append([cn, b, bn])
    last = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        tris.append([last + j, bottom, last + (j + 1) % n_lon])
    return verts, tris


def run_case(name, verts, tris, target_edge_length, repeats=3):
    inp = VolumeInput(
        boundary_vertices=verts,
        boundary_triangles=tris,
        target_edge_length=target_edge_length,
    )
    times = []
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = mesh_volume(inp)
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
    best = min(times)
    median = sorted(times)[len(times) // 2]
    n_tets = len(result.tetrahedra)
    n_interior = len(result.interior_vertices)
    print(f"  {name:<30s}  tets={n_tets:>7,}  interior_verts={n_interior:>6,}  "
          f"best={best:.4f}s  median={median:.4f}s")
    return {"name": name, "tets": n_tets, "best": best, "median": median}


if __name__ == "__main__":
    print("=" * 80)
    print("  VOLUME MESH BENCHMARK")
    print("=" * 80)
    print()

    results = []

    # Small cube
    v, t = unit_cube(5.0)
    results.append(run_case("cube_5x5x5_h1.5", v, t, 1.5))

    # Medium cube
    v, t = unit_cube(10.0)
    results.append(run_case("cube_10x10x10_h1.0", v, t, 1.0))

    # Sphere
    v, t = uv_sphere(5.0, n_lat=16, n_lon=32)
    results.append(run_case("sphere_r5_h1.0", v, t, 1.0))

    # Large cube
    v, t = unit_cube(10.0)
    results.append(run_case("cube_10x10x10_h0.5", v, t, 0.5))

    print()
    print("-" * 80)
    print(f"{'Case':<30s}  {'Tets':>7s}  {'Best (s)':>10s}  {'Median (s)':>10s}")
    print("-" * 80)
    for r in results:
        print(f"{r['name']:<30s}  {r['tets']:>7,}  {r['best']:>10.4f}  {r['median']:>10.4f}")
    print("-" * 80)
