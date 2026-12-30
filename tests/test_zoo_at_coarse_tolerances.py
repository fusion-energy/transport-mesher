"""Every zoo model meshes cleanly at coarse tolerances.

The other zoo tests mesh at the default tolerances, so a bug that only shows
when the angular tolerance binds and the chordal one does not went unseen: the
Cone at 0.5 / 0.2 came back folded, with 19.5% too much area, while every test
passed. This meshes the whole zoo at
coarse settings and asks for what transport needs: no folds or
self-crossings, and the volume within 0.5% of the CAD.

The known failures are strict xfails, so fixing one fails this test until its
mark is removed.
"""
import contextlib
import inspect
import io

import numpy as np
import pytest

from transport_mesher.cad import mesh_assembly
from transport_mesher.transport_check import check_mesh_coarseness, check_self_intersections
from test_volume_vs_cad import _cad_solids, _solid_surfaces, _surface_mesh_volume

SETTINGS = [(0.5, 0.2), (0.1, 0.2)]

# Independent of the tolerance: each fails the same way at 0.03 / 0.4, 0.1 / 0.2,
# 0.5 / 0.1 and 0.5 / 0.2.
KNOWN = {
    "DihedralWedge": "one fold edge on its 8-triangle planar mesh",
    "NurbsCylinder": "volume 0.86% low",
    "NurbsTruncatedCone": "volume 0.79% low",
}


def _zoo_models():
    import model_benchmark_zoo as zoo

    return sorted(n for n, c in inspect.getmembers(zoo, inspect.isclass)
                  if hasattr(c, "cadquery_assembly"))


def _cases():
    for name in _zoo_models():
        for tol, ang in SETTINGS:
            marks = ([pytest.mark.xfail(strict=True, reason=KNOWN[name])]
                     if name in KNOWN else [])
            yield pytest.param(name, tol, ang, marks=marks, id=f"{name}-{tol}-{ang}")


@pytest.mark.parametrize("name,tolerance,angular_tolerance", list(_cases()))
def test_zoo_model_meshes_cleanly(name, tolerance, angular_tolerance):
    import model_benchmark_zoo as zoo

    asm = getattr(zoo, name)().cadquery_assembly()
    n = len(_cad_solids(asm))
    with contextlib.redirect_stdout(io.StringIO()):
        result = mesh_assembly(asm, material_tags=[f"mat_{i}" for i in range(n)],
                               tet_volumes=[], tolerance=tolerance,
                               angular_tolerance=angular_tolerance, check=False)
    faces = result["triangles_by_solid_by_face"]
    coarseness = check_mesh_coarseness(result["vertices"], faces)
    assert not coarseness["too_coarse"], coarseness
    assert check_self_intersections(result["vertices"], faces)["clean"]

    verts = np.asarray(result["vertices"], float)
    meshed = sum(abs(_surface_mesh_volume(verts, t))
                 for t in _solid_surfaces(result).values())
    cad = sum(c[1] for c in _cad_solids(asm))
    assert abs(meshed / cad - 1) < 0.005, f"volume {100 * (meshed / cad - 1):+.2f}%"
