"""Tets in tall, narrow columns, such as the centre column of a tokamak.

Its walls bend far more tightly than its tets are long, so the facets along them
are long strips a hundredth as wide. A grid laid on them, at the tets' size, gets
in the way of making the strips into triangles tets can stand on.
"""
import cadquery as cq
import numpy as np
import pytest

from transport_mesher.cad import mesh_assembly

HEIGHT = 98.0


def half_tube(inner, outer, height=HEIGHT):
    middle = (inner + outer) / 2
    return (
        cq.Workplane("XZ").center(middle, 0).rect(outer - inner, height)
        .revolve(180, (-middle, 0, 0), (-middle, 1, 0))
    )


def column(*solids):
    assembly = cq.Assembly()
    for i, solid in enumerate(solids):
        assembly.add(solid, name=f"s{i}")
    return assembly


def filled(assembly, count, size):
    tags = [f"s{i}" for i in range(count)]
    return mesh_assembly(assembly, material_tags=tags, tolerance=0.1, angular_tolerance=0.2,
                         tet_volumes=tags, target_edge_length=size)


def tet_volume(block):
    corners = np.array(block["vertices"]).reshape(-1, 3)[
        np.array(block["tetrahedra"]).reshape(-1, 4)
    ]
    return np.linalg.det(corners[:, 1:] - corners[:, :1]).sum() / 6


def triangles(mesh):
    return sum(len(t) for faces in mesh["triangles_by_solid_by_face"].values()
               for t in faces.values())


@pytest.mark.parametrize("size", [10.0, 20.0, 40.0])
def test_a_half_tube_fills_without_being_cut_to_bits(size):
    solid = half_tube(2, 6)
    mesh = filled(column(solid), 1, size)
    (block,) = mesh["tet_data"].values()
    assert tet_volume(block) == pytest.approx(solid.val().Volume(), rel=0.01)
    # A grid on the walls ends in 15,000 or more.
    assert triangles(mesh) < 7000


def test_a_column_beside_a_solid_that_needs_a_grid_fills():
    inner, outer = half_tube(2, 6), half_tube(6, 7.5)
    # What touches the outer wall leaves an outline on it, which needs points inside.
    blanket = half_tube(7.5, 20, 40)
    mesh = filled(column(inner, outer, blanket), 3, 20.0)
    for block, solid in zip(mesh["tet_data"].values(), (inner, outer, blanket)):
        assert tet_volume(block) == pytest.approx(solid.val().Volume(), rel=0.01)
    assert triangles(mesh) < 20000
