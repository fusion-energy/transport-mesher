"""Folds of zero thickness do not make auto-refine refine, and a face shared
with another solid is not a fold.

A fold is an edge where the two facets meet at nearly 180 degrees, the surface
doubling back. Across a thin wall that is coarseness: the facets lie on the
wall's two faces, which meet at the edge at a small angle, and a finer mesh
opens it out. When the two facets lie in one plane, facing opposite ways, the
surface folds flat onto itself, a sheet of zero thickness, and no tolerance
changes that.

A face two solids share is stored once, turned the way its owner faces, so for
the other solid it is inside out. Where it meets a face of that solid that
carries on smoothly, its facets and the neighbour's faced opposite ways and
were counted as folds. SimpleTokamak's centre column had 892, where the bands
it shares with the blanket meet its own bands. Refining for them took the mesh
from 1M to 2.1M triangles and 13.7GB for the same 892 folds, and a machine
without that much memory free refused to mesh it at all. The column's
triangles either side of those edges happen to lie in one plane, so they were
then counted as flat folds.
"""
import cadquery as cq
import numpy as np
import pytest

from transport_mesher import CadModel
from transport_mesher.cad import SolidConfig, mesh_assembly
from transport_mesher.cad._step import step_of_assembly
from transport_mesher.transport_check import assess_mesh, check_mesh_coarseness


def _two_facets(apex_z):
    """Facets (0,1,2) and (1,0,3) sharing the edge 0-1 along x. The second's
    far vertex sits at height apex_z above the first's plane, z = 0."""
    vertices = [[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, 1, apex_z]]
    return np.array(vertices, float), {1: {1: [[0, 1, 2], [1, 0, 3]]}}


def test_a_flat_fold_is_counted_apart():
    vertices, solids = _two_facets(0.0)
    report = check_mesh_coarseness(vertices, solids)
    assert report["solids"][1]["n_fold_edges"] == 0
    assert report["solids"][1]["n_flat_fold_edges"] == 1
    assert report["too_coarse"] is False


def test_a_sharp_fold_still_counts_as_coarse():
    # The facets meet at about 179.4 degrees: folded, but not flat.
    vertices, solids = _two_facets(0.01)
    report = check_mesh_coarseness(vertices, solids)
    assert report["solids"][1]["n_fold_edges"] == 1
    assert report["solids"][1]["n_flat_fold_edges"] == 0
    assert report["too_coarse"] is True


def test_a_flat_fold_is_reported_with_its_own_warning():
    vertices, solids = _two_facets(0.0)
    warnings = assess_mesh(vertices, solids)["warnings"]
    assert any("folds flat back onto itself" in w for w in warnings)
    assert not any("mesh looks too coarse" in w for w in warnings)


def test_a_face_shared_with_another_solid_is_not_a_fold():
    # A ball with a cap over its top half. The cap, added first, owns the face
    # they share, turned to face the ball; at the ball's equator that face
    # carries on smoothly into the ball's lower half. The ball read 63 folds
    # there at 177 degrees, and auto-refine meshed it a second time for them.
    ball = cq.Workplane().sphere(10)
    top = cq.Workplane().box(30, 30, 15, centered=(True, True, False))
    cap = cq.Workplane().sphere(12).cut(cq.Workplane().sphere(10)).intersect(top)
    asm = cq.Assembly().add(cap, name="cap").add(ball, name="ball")
    result = mesh_assembly(asm, material_tags=["cap", "ball"], tolerance=0.1,
                              check=False)
    report = check_mesh_coarseness(result["vertices"], result["triangles_by_solid_by_face"])
    for solid in report["solids"].values():
        assert solid["n_fold_edges"] == 0
        assert solid["n_flat_fold_edges"] == 0
    assert report["solids"][2]["max_dihedral"] < 30


def test_simple_tokamak_does_not_fold():
    import model_benchmark_zoo as zoo

    asm = zoo.SimpleTokamak().cadquery_assembly()
    configs = [SolidConfig(c.name, tolerance=2.0, angular_tolerance=0.5) for c in asm.children]
    result = mesh_assembly(asm, solid_config=configs, check=False)
    report = check_mesh_coarseness(result["vertices"], result["triangles_by_solid_by_face"])
    assert sum(s["n_flat_fold_edges"] for s in report["solids"].values()) == 0
    assert sum(s["n_fold_edges"] for s in report["solids"].values()) == 0


@pytest.mark.parametrize("spokes, angle", [(6, 60), (10, 36)])
def test_a_facet_of_no_thickness_is_not_a_fold(spokes, angle):
    # Where the spokes meet, corners round-off apart leave facets about 1e-11
    # thin, which face either way. They were counted as folds, so the flat
    # faces were meshed again three times over and the solid was called bad.
    arm = cq.Workplane().box(900, 40, 50, centered=(False, True, True))
    star = arm
    for i in range(1, spokes):
        star = star.union(arm.rotate((0, 0, 0), (0, 0, 1), i * angle))
    step, _ = step_of_assembly(cq.Assembly().add(star, name="star"))
    model = CadModel(step, "partial")
    mesh = model.mesh([0.5], [0.2], [None], check=True)
    assert mesh["folds_refined"] == 0
    assert mesh["problems"] == []
