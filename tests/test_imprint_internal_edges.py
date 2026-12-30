"""Shared faces whose parametrisations differ must still mesh to the right volume.

When two solids share a spherical face whose poles or seam do not line up, one
copy of the face is kept, and the other solid's seam and poles must not cut it:
left in, a sphere inside a shell rotated 11 degrees once meshed to zero volume.
"""
import cadquery as cq
import numpy as np
import pytest

from transport_mesher.cad import mesh_assembly
from test_volume_fill_zoo import _surface_mesh_volume
from test_volume_vs_cad import (
    _CAD_DEVIATION,
    _cad_solids,
    _solid_surfaces,
    _tolerance,
)


def _rotated_nested_sphere(angle=11):
    """A sphere in a shell rotated about y, so the poles do not line up."""
    asm = cq.Assembly()
    asm.add(cq.Workplane().sphere(10), name="inner")
    asm.add(
        cq.Workplane()
        .sphere(15)
        .cut(cq.Workplane().sphere(10))
        .rotate((0, 0, 0), (0, 1, 0), angle),
        name="shell",
    )
    return asm


def _revolved_sphere_in_box():
    """A sphere revolved about x, in a cavity cut with sphere() (poles on z)."""
    r, w = 4, 12
    asm = cq.Assembly()
    asm.add(
        cq.Workplane("XY")
        .moveTo(-r, 0)
        .threePointArc((0, r), (r, 0))
        .close()
        .revolve(360, (-r, 0, 0), (r, 0, 0)),
        name="sphere",
    )
    asm.add(
        cq.Workplane("XY").box(w, w, w).cut(cq.Workplane().sphere(r)),
        name="box",
    )
    return asm


@pytest.mark.parametrize(
    "build,zoo_name,target_edge_length",
    [
        (_rotated_nested_sphere, "NestedSphere", 2.0),
        (_revolved_sphere_in_box, "SphereInBox", 1.0),
    ],
    ids=["rotated_nested_sphere", "revolved_sphere_in_box"],
)
def test_misaligned_shared_sphere_meshes_to_cad_volume(
    build, zoo_name, target_edge_length
):
    asm = build()
    cads = _cad_solids(asm)
    result = mesh_assembly(
        asm,
        material_tags=["mat_0", "mat_1"],
        tet_volumes=[],
        target_edge_length=target_edge_length,
        check=False,
    )
    verts = np.asarray(result["vertices"], float)
    surfaces = _solid_surfaces(result)
    assert sorted(surfaces) == [1, 2]

    failures = []
    for sid, tris in sorted(surfaces.items()):
        meshed = _surface_mesh_volume(verts, tris)
        cad = cads[sid - 1][1]
        dev = (meshed - cad) / cad
        tol = _tolerance(_CAD_DEVIATION[(zoo_name, sid)])
        if abs(dev) > tol:
            failures.append(
                f"solid {sid}: dev {dev:+.3e} exceeds {tol:.3e} "
                f"(meshed={meshed:.4f} cad={cad:.4f})"
            )
    assert not failures, "\n".join(failures)
