"""Mesh a STEP file inside Pyodide, given its path. Fails if anything is off.

Run by the Python of a ``pyodide venv`` that has the wheel installed.
"""
import math
import sys

from transport_mesher import set_thread_count, surface_enclosed_volume, tet_mesh_volume
from transport_mesher.cad import mesh_step

assert sys.platform == "emscripten", sys.platform
VOLUMES = {"rod": math.pi * 90, "tube": math.pi * 160, "lid": 288.0}


def mesh(**options):
    return mesh_step(sys.argv[1], tolerance=0.05, **options)


def near(a, b, within):
    assert abs(a / b - 1) < within, (a, b)


# Pyodide cannot start threads, so any count has to give the mesh "all" gives.
surface = mesh()
assert surface["material_tags"] == list(VOLUMES)
for threads in (1, 4):
    assert mesh(imprint_threads=threads, mesh_threads=threads) == surface, threads
set_thread_count(2)
assert mesh() == surface

# Apart, each solid has a closed surface of its own.
apart = mesh(imprint=False)
for faces, volume in zip(apart["triangles_by_solid_by_face"].values(), VOLUMES.values()):
    triangles = [t for face in faces.values() for t in face]
    near(abs(surface_enclosed_volume(apart["vertices"], triangles)), volume, 1e-3)

filled = mesh(tet_volumes=list(VOLUMES), target_edge_length=1.0)
for (name, volume), tets in zip(VOLUMES.items(), filled["tet_data"].values(), strict=True):
    tetrahedra = tets["tetrahedra"]
    near(tet_mesh_volume(tets.get("vertices", filled["vertices"]), tetrahedra), volume, 1e-3)
    print(f"{name}: {len(tetrahedra)} tets in Pyodide, Python {sys.version.split()[0]}")
