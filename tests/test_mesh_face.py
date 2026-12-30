"""``mesh_face`` on faces given as points in (u, v)."""

import math

import pytest

from transport_mesher import EdgeInput, FaceInput, mesh_face


def _polygon(corners):
    ends = corners[1:] + corners[:1]
    return [EdgeInput(i, [a, b]) for i, (a, b) in enumerate(zip(corners, ends))]


def test_coarse_square_is_two_triangles():
    out = mesh_face(FaceInput(7, _polygon([[0, 0], [1, 0], [1, 1], [0, 1]]), mode="coarse"))
    assert out.face_id == 7
    assert out.num_boundary_vertices == 4
    assert len(out.triangles) == 2
    assert len(out.interior_uv_vertices) == 0


def test_fine_square_gets_interior_points():
    out = mesh_face(FaceInput(
        1, _polygon([[0, 0], [10, 0], [10, 10], [0, 10]]), mode=("fine", 2.0)))
    assert len(out.triangles) > 2
    assert len(out.interior_uv_vertices) > 0


def test_curved_edge_keeps_its_points():
    n = 10
    arc = [[math.cos(math.pi * i / n), math.sin(math.pi * i / n)] for i in range(n + 1)]
    out = mesh_face(FaceInput(
        1, [EdgeInput(1, arc), EdgeInput(2, [arc[-1], arc[0]])], mode="coarse"))
    assert out.num_boundary_vertices == n + 1
    assert len(out.triangles) == n - 1


@pytest.mark.parametrize("flip", range(4))
def test_reversed_edge_is_read_backwards(flip):
    edges = _polygon([[0, 0], [1, 0], [1, 1], [0, 1]])
    points = edges[flip].uv_points
    edges[flip] = EdgeInput(flip, points[::-1], reversed=True)
    assert len(mesh_face(FaceInput(1, edges, mode="coarse")).triangles) == 2
