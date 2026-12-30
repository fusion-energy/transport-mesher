"""Every zoo model comes out with closed solids that do not overlap.

DAGMC loses particles through a gap, and tracks them in the wrong material
where two solids overlap. 0.7.3 was released with one of each: a face laid out
on the grid left the B-spline cylinder open, and the move that makes a curved
face enclose its CAD volume pushed two touching spheres into each other.

The models are found by looking, so one added to the zoo is covered here too.
"""
import inspect
from collections import Counter

import model_benchmark_zoo as zoo
import pytest

from transport_mesher.cad import mesh_assembly
from transport_mesher.transport_check import check_solid_overlaps
from test_volume_vs_cad import _cad_solids

MODELS = sorted(name for name, cls in inspect.getmembers(zoo, inspect.isclass)
                if hasattr(cls, "cadquery_assembly"))


def _check(name, tolerance, filled):
    assembly = getattr(zoo, name)().cadquery_assembly()
    tags = [f"mat_{i}" for i in range(len(_cad_solids(assembly)))]
    size = assembly.toCompound().BoundingBox().DiagonalLength
    result = mesh_assembly(
        assembly, material_tags=tags, tolerance=tolerance or size / 1500,
        angular_tolerance=0.2, tet_volumes=tags if filled else [],
        target_edge_length=size / 14 if filled else None, check=False)
    faces = result["triangles_by_solid_by_face"]
    # A face two solids share is stored under the first of them only.
    owned = {fid: tris for by_face in faces.values()
             for fid, tris in by_face.items() if tris}
    for solid, by_face in faces.items():
        uses = Counter(tuple(sorted(edge)) for fid in by_face
                       for a, b, c in owned.get(fid, [])
                       for edge in ((a, b), (b, c), (c, a)))
        assert uses, f"solid {solid} has no surface"
        odd = sum(n % 2 for n in uses.values())
        assert not odd, f"solid {solid} has {odd} open edges"
    assert check_solid_overlaps(result["vertices"], faces)["overlaps"] == []


# 0.01 is what the zoo's own transport tests use; None scales with the model.
@pytest.mark.parametrize("tolerance", [0.01, None])
@pytest.mark.parametrize("name", MODELS)
def test_surface(name, tolerance):
    _check(name, tolerance, filled=False)


@pytest.mark.parametrize("name", [
    "TangentSpheres",
    "CylinderTangentToPlate",
    "CylinderTangentInBore",
])
def test_touching_solids_filled_with_tets(name):
    _check(name, None, filled=True)
