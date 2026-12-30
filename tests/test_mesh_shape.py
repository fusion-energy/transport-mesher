"""mesh_shape meshes one CadQuery solid as mesh_assembly does an assembly."""
from collections import defaultdict

import cadquery as cq
import pytest

from transport_mesher.cad import mesh_assembly, mesh_shape


def _census(result):
    """(n_triangles, n_edges_not_shared_by_exactly_2_triangles)."""
    edges = defaultdict(int)
    n = 0
    for faces in result["triangles_by_solid_by_face"].values():
        for tris in faces.values():
            for t in tris:
                n += 1
                for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                    edges[(min(e), max(e))] += 1
    return n, sum(1 for c in edges.values() if c != 2)


_SHAPES = [
    ("box", lambda: cq.Workplane().box(2, 2, 2).val()),
    ("cylinder", lambda: cq.Workplane().cylinder(20, 1).val()),
    ("sphere", lambda: cq.Solid.makeSphere(5, angleDegrees1=-90, angleDegrees2=90)),
    ("torus", lambda: cq.Solid.makeTorus(10, 3)),
    ("cone", lambda: cq.Solid.makeCone(4, 0, 8)),
]


@pytest.mark.parametrize("tolerance,angular_tolerance", [(0.05, 0.3), (0.01, 0.2)])
@pytest.mark.parametrize("name,factory", _SHAPES, ids=[s[0] for s in _SHAPES])
def test_mesh_shape_closed_manifold(name, factory, tolerance, angular_tolerance):
    """Every routing path must produce a closed 2-manifold surface."""
    result = mesh_shape(
        factory(), "mat_0", tolerance=tolerance, angular_tolerance=angular_tolerance
    )
    n, bad = _census(result)
    assert n > 0, f"{name}: no triangles produced"
    assert bad == 0, f"{name}: {bad} edges not shared by exactly 2 triangles"
    assert result["material_tags"] == ["mat_0"]


def test_mesh_shape_torus_tracks_tolerance():
    """Doubly-periodic faces must refine with tolerance (they used to come
    out as a fixed ~50-triangle twisted shell from the cdt periodic path)."""
    torus = cq.Solid.makeTorus(10, 3)
    coarse, _ = _census(mesh_shape(torus, "m", tolerance=0.05, angular_tolerance=0.3))
    fine, _ = _census(mesh_shape(torus, "m", tolerance=0.01, angular_tolerance=0.2))
    assert coarse > 1000, f"torus mesh suspiciously coarse: {coarse} triangles"
    assert fine > coarse, f"tolerance had no effect: {coarse} -> {fine}"
