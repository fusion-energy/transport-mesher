"""Conformal volume-mesh test: the tet mesh covers the same volume as the
surface mesh.

For a combined surface+volume mesh, the tetrahedra must fill exactly the
region enclosed by the solid's surface triangulation, otherwise an
unstructured-mesh tally and a cell tally over the same solid would disagree.
We check this by comparing the summed tet volume to the divergence-theorem
volume of the surface mesh (needs no OpenMC).
"""
import numpy as np
import pytest

from transport_mesher import surface_enclosed_volume, tet_mesh_volume
from transport_mesher.cad import mesh_assembly


def _surface_volume(verts, tris):
    return surface_enclosed_volume(np.asarray(verts, float).tolist(), tris)


def _tet_volume(verts, tets):
    return tet_mesh_volume(np.asarray(verts, float).tolist(), np.asarray(tets).tolist())


# (class_name, target_edge_length)
_MODELS = [
    ("Cuboid", 2.0), ("Sphere", 2.0), ("Cylinder", 1.0), ("Cone", 1.5),
    ("Tetrahedral", 1.0), ("Wedge", 1.5), ("HexagonalPrism", 1.0),
    ("Ellipsoid", 1.5), ("TruncatedCone", 1.5),
]




@pytest.mark.parametrize("name,target", _MODELS, ids=[m[0] for m in _MODELS])
def test_tet_volume_matches_surface_volume(name, target):
    """Summed tet volume must equal the surface-enclosed volume (within 2%)."""
    import model_benchmark_zoo as zoo


    r = mesh_assembly(getattr(zoo, name)().cadquery_assembly(),
                      material_tags=["mat_0"], tet_volumes=["mat_0"],
                      target_edge_length=target, check=False)
    assert "tet_data" in r, f"{name}: no tet data produced"
    td = r["tet_data"][1]

    v_tet = _tet_volume(td["vertices"], td["tetrahedra"])

    surf_tris = []
    for faces in r["triangles_by_solid_by_face"].values():
        for ft in faces.values():
            surf_tris.extend(ft)
    v_surf = _surface_volume(r["vertices"], surf_tris)

    rel = abs(v_tet - v_surf) / v_surf
    assert rel < 0.02, (
        f"{name}: tet volume {v_tet:.3f} vs surface volume {v_surf:.3f} "
        f"(rel err {rel*100:.2f}%, limit 2%): volume mesh does not cover "
        f"the same region as the surface mesh"
    )
