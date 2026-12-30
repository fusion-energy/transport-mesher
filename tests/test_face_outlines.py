"""The outline of a face, as sampled, has to be one closed line that does not cross itself.

Otherwise the face's triangles do not fill it, and the solid's surface is open where
its neighbours' go on.
"""
from collections import Counter

import cadquery as cq
import numpy as np
import pytest

from transport_mesher import CadModel
from transport_mesher.cad._step import step_of_assembly


def open_edges(solids, tolerances):
    assembly = cq.Assembly()
    for i, solid in enumerate(solids):
        assembly.add(solid, name=f"s{i}")
    model = CadModel(step_of_assembly(assembly)[0], "partial")
    n = len(model.names)
    mesh = model.mesh(tolerances, [0.2] * n, [None] * n)
    faces = np.array(mesh["triangle_face_ids"])
    count = 0
    for solid in range(1, n + 1):
        own = [i + 1 for i, owners in enumerate(mesh["face_owners"])
               if solid in [s for s, _ in owners]]
        edges = Counter()
        for a, b, c in np.array(mesh["triangles"])[np.isin(faces, own)].tolist():
            edges.update(tuple(sorted(e)) for e in ((a, b), (b, c), (c, a)))
        count += sum(uses % 2 for uses in edges.values())
    return count


def half_ring(points):
    return cq.Workplane("XZ").polyline(points).close().revolve(180, (0, 0, 0), (0, 1, 0))


@pytest.mark.parametrize("fine", [0.1, 0.025, 0.01])
def test_circles_closer_together_than_their_chords_are_to_them(fine):
    # The upper ring leaves a circle 0.063 inside the rim of the lower one, whose chords come
    # 0.1 inside it. The circle is sampled at the upper ring's tolerance, the rim at the lower's.
    lower = half_ring([(68, 0), (72, 0), (72, 4), (68, 4)])
    upper = half_ring([(60, 4), (71.937, 4), (71.937, 9), (60, 9)])
    assert open_edges([lower, upper], [0.1, fine]) == 0
