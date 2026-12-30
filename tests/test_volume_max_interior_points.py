"""``mesh_assembly(max_interior_points=...)`` caps the size of a tet volume mesh.

The volume mesher estimates the interior point count from the enclosed volume
and the target edge length before building anything, and refuses a target that
implies more than the cap. The error has to name the argument, because raising
it is the only way past the cap.
"""
import cadquery as cq
import pytest

from transport_mesher.cad import mesh_assembly


def _cube_tets(**kwargs):
    # A 10-unit cube at target 2.0 implies ~160 interior points.
    asm = cq.Assembly()
    asm.add(cq.Workplane().box(10, 10, 10), name="cube")
    return mesh_assembly(
        asm,
        material_tags=["mat_0"],
        tet_volumes=["mat_0"],
        target_edge_length=2.0,
        check=False,
        **kwargs,
    )


def test_a_tiny_cap_is_refused_naming_the_argument():
    with pytest.raises(ValueError, match="max_interior_points"):
        _cube_tets(max_interior_points=10)


def test_a_cap_above_the_estimate_meshes_as_the_default_does():
    default = _cube_tets()["tet_data"][1]
    capped = _cube_tets(max_interior_points=1000)["tet_data"][1]
    assert len(default["tetrahedra"]) > 0
    assert len(capped["tetrahedra"]) == len(default["tetrahedra"])
