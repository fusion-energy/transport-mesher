"""Flat faces that the CAD stores as splines are meshed as flat ones."""

import cadquery as cq
import numpy as np
import pytest

from transport_mesher.cad import mesh_assembly


def _box(splines):
    box = cq.Workplane().box(10, 10, 10).val()
    if not splines:
        return box
    from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert

    return cq.Solid(BRepBuilderAPI_NurbsConvert(box.wrapped, True).Shape())


@pytest.mark.parametrize("splines", [False, True])
def test_a_box_is_meshed_alike_whatever_its_faces_are_stored_as(splines):
    def tets(shape):
        mesh = mesh_assembly(
            cq.Assembly().add(shape), material_tags=["box"], tet_volumes=["box"],
            target_edge_length=1.5,
        )
        return len(np.reshape(mesh["tet_data"][1]["tetrahedra"], (-1, 4)))

    assert tets(_box(splines)) == pytest.approx(tets(_box(False)), rel=0.1)
