"""Tets of solids that touch meet face to face, whatever sizes are asked for."""
from collections import Counter

import cadquery as cq
import numpy as np
import pytest

from transport_mesher import CadModel, mesh_solids
from transport_mesher.cad._step import step_of_assembly


def _sphere_in_box():
    sphere = cq.Workplane().sphere(3)
    assembly = cq.Assembly()
    assembly.add(sphere, name="sphere")
    assembly.add(cq.Workplane().box(10, 10, 10).cut(sphere), name="box")
    return assembly


def _faces(points, cells, drop):
    """How many of `cells` use each face, as its sorted corners."""
    count = Counter()
    for cell in cells:
        for f in drop:
            count[tuple(sorted(tuple(points[cell[i]]) for i in f))] += 1
    return count


def _assert_tets_match_surface(assembly, sizes, tolerance):
    """Fill a surface that was meshed without being told the tet sizes, and
    check that each solid's tets are bounded by exactly its triangles."""
    model = CadModel(step_of_assembly(assembly)[0], "partial")
    n = len(model.names)
    mesh = model.mesh([tolerance] * n, [0.2] * n, [None] * n)
    faces = np.array(mesh["triangle_face_ids"])
    own = {
        s: [i + 1 for i, owners in enumerate(mesh["face_owners"]) if s in [o for o, _ in owners]]
        for s in range(1, n + 1)
    }
    fill = {s: (np.flatnonzero(np.isin(faces, own[s])).tolist(), sizes[s - 1]) for s in own}
    tets, surface, unmatched = mesh_solids(
        mesh["vertices"], mesh["triangles"], mesh["triangle_face_ids"], fill
    )
    assert unmatched == 0
    points = np.array(surface["vertices"]).tolist()
    triangles = np.array(surface["triangles"])
    parents = faces[np.array(surface["parents"])]
    for s in own:
        cells = np.array(tets[s]["tetrahedra"]).tolist()
        count = _faces(
            np.array(tets[s]["vertices"]).tolist(), cells,
            ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)),
        )
        bounding = {f for f, uses in count.items() if uses == 1}
        expected = _faces(points, triangles[np.isin(parents, own[s])].tolist(), ((0, 1, 2),))
        assert bounding == set(expected)


@pytest.mark.parametrize("sizes", [(1.04, 1.732), (1.0, 2.0), (2.0, 1.0)])
def test_a_sphere_in_a_box(sizes):
    """At the first sizes the two solids split a shared triangle differently."""
    _assert_tets_match_surface(_sphere_in_box(), sizes, 0.2)


@pytest.mark.parametrize("name,sizes", [
    # The steel splits one edge of a triangle, and the water another.
    ("Oktavian", (3.647, 3.647)),
    # Tets with a face split by the other solid, and an edge beside it too.
    ("Oktavian", (3.647, 2.188)),
    # A solid cuts across two flat triangles of a face it shares.
    ("FuelPinCell", (1.724, 1.724, 1.724)),
])
def test_solids_that_split_their_face_differently(name, sizes):
    """Neither solid's triangles of the shared face can be left as they are."""
    import model_benchmark_zoo as zoo

    assembly = getattr(zoo, name)().cadquery_assembly()
    _assert_tets_match_surface(assembly, sizes, sizes[0] / 10)


def test_a_facet_along_an_axis_is_on_the_surface():
    """Rounding put the centre of a facet at constant x outside the grid cell
    that listed it, and a sound mesh was refused."""
    import model_benchmark_zoo as zoo

    assembly = zoo.OverlappingSpheres().cadquery_assembly()
    _assert_tets_match_surface(assembly, (1.958, 1.958), 0.1958)
