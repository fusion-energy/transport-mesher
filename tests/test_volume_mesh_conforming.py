"""Tet meshes fill their boundary exactly, on solids that are hard to recover.

The boundary is recovered in a constrained Delaunay mesh of the solid and the
true interior carved out of it, so the summed tet volume is the volume the
boundary encloses, to round-off. Needs no OpenMC: pure meshing + arithmetic.
"""

import math

import numpy as np
import pytest

from transport_mesher.cad import mesh_assembly


def _tet_volume_sum(verts, tets):
    v = np.asarray(verts, dtype=float)
    total = 0.0
    for t in tets:
        a, b, c, d = v[t[0]], v[t[1]], v[t[2]], v[t[3]]
        total += abs(np.dot(b - a, np.cross(c - a, d - a))) / 6.0
    return total


def _boundary_volume(vertices, triangles):
    """Volume enclosed by the boundary triangle mesh.

    Reuses the fill suite's reference rather than the exported
    ``surface_enclosed_volume``: that one is the naive
    ``abs(sum a.(b x c)/6)``, which is wrong here because the per-face surface
    meshes are not consistently wound, so contributions partially cancel (it
    reports 145.4 for TruncatedCone against a true 406.17). The mesher's own
    nesting-aware ``boundary_enclosed_volume`` -- what the carve's volume gate
    validates against -- is not exposed to Python.
    """
    from test_volume_fill_zoo import _surface_mesh_volume

    return _surface_mesh_volume(np.asarray(vertices, dtype=float), triangles)



# (class_name, target_edge_length, analytical_volume). Keeping or dropping whole
# tets by where their centroids lie undershot these by 10 to 15%.
_CONFORMING_CASES = [
    ("Pipe", 2.5, math.pi * (5**2 - 4**2) * 20),
    ("ThinWalledCylinder", 2.5, math.pi * (5**2 - 4.8**2) * 20),
    ("Capsule", 2.5, math.pi * 5**2 * 10 + (4 / 3) * math.pi * 5**3),
]


@pytest.mark.parametrize(
    "class_name,target,expected_volume",
    _CONFORMING_CASES,
    ids=[c[0] for c in _CONFORMING_CASES],
)
def test_tet_volume_matches_the_closed_form(class_name, target, expected_volume):
    """The summed tet volume of a thin or curved wall is its closed form."""
    import model_benchmark_zoo as zoo

    result = mesh_assembly(
        getattr(zoo, class_name)().cadquery_assembly(),
        material_tags=["mat_0"],
        tet_volumes=["mat_0"],
        target_edge_length=target,
        check=False,
    )
    assert "tet_data" in result, f"{class_name}: no tet data produced"
    td = result["tet_data"][1]

    measured = _tet_volume_sum(td["vertices"], td["tetrahedra"])
    rel_err = abs(measured - expected_volume) / expected_volume

    # 1.5% bound: the conforming carve equals the boundary-enclosed volume (it is
    # a topological partition); the residual vs the ANALYTICAL volume is the
    # surface mesh's chordal deflection on the curved walls (~0.2-0.6%).
    assert rel_err < 0.015, (
        f"{class_name}: conforming tet-sum {measured:.3f} vs analytical "
        f"{expected_volume:.3f} (rel err {rel_err*100:.2f}%): conforming path "
        f"did not recover the boundary"
    )


# (class_name, target). Whole tets kept by their centroids were off by 7e-5 on
# the first and 1.6e-6 on the second. One facet of 2900 on Paraboloid is only
# recovered by adding a point: without it the fill overshot by 1.6e-7, small,
# but space claimed twice rather than a discretisation error.
_EXACT_CASES = [("TruncatedCone", 1.0), ("Circulartorus", 1.0), ("Paraboloid", 1.5)]


@pytest.mark.parametrize("class_name,target", _EXACT_CASES,
                         ids=[c[0] for c in _EXACT_CASES])
def test_tets_fill_their_boundary_to_round_off(class_name, target):
    """A sub-percent fill error is an error: it must not be kept.

    Compared against the mesh's own boundary rather than an analytical volume:
    the tets partition the boundary polyhedron exactly, so this is an equality
    up to round-off and needs no chordal-deflection allowance.
    """
    import model_benchmark_zoo as zoo

    result = mesh_assembly(
        getattr(zoo, class_name)().cadquery_assembly(),
        material_tags=["mat_0"],
        tet_volumes=["mat_0"],
        target_edge_length=target,
        check=False,
    )
    td = result["tet_data"][1]
    measured = _tet_volume_sum(td["vertices"], td["tetrahedra"])
    boundary = _boundary_volume(td["boundary_vertices"], td["boundary_triangles"])
    rel_err = abs(measured - boundary) / boundary
    assert rel_err < 1e-8, (
        f"{class_name}: tet-sum {measured:.6f} vs boundary {boundary:.6f} "
        f"(rel err {rel_err:.3e})"
    )
