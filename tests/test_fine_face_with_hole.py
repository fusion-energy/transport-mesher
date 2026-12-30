"""A unit square with a square hole meshed in fine mode.

At a target of 0.3 the long-edge split looped forever, and at 0.1 refinement
ran to its iteration cap. Each call runs in a subprocess with a time limit,
so a regression fails the test rather than hanging the suite.
"""

import subprocess
import sys
import textwrap

import pytest

SCRIPT = textwrap.dedent(
    """
    import sys
    from transport_mesher import EdgeInput, FaceInput, mesh_face, mesh_faces_parallel

    def wire(size=1.0, offset=0.0):
        v = [(offset, offset), (offset + size, offset),
             (offset + size, offset + size), (offset, offset + size)]
        return [EdgeInput(i, [v[(i + 1) % 4], v[i]], True) for i in range(4)]

    api, target = sys.argv[1], float(sys.argv[2])
    face = FaceInput(0, wire(), [wire(0.2, 0.4)], True, ("fine", target))
    out = mesh_face(face) if api == "single" else mesh_faces_parallel([face])[0]
    pts = list(out.boundary_uv_vertices) + list(out.interior_uv_vertices)
    area, longest, in_hole = 0.0, 0.0, 0
    for a, b, c in out.triangles:
        (ax, ay), (bx, by), (cx, cy) = pts[a], pts[b], pts[c]
        area += 0.5 * abs((bx - ax) * (cy - ay) - (cx - ax) * (by - ay))
        mx, my = (ax + bx + cx) / 3, (ay + by + cy) / 3
        in_hole += 0.4 < mx < 0.6 and 0.4 < my < 0.6
        for (px, py), (qx, qy) in (((ax, ay), (bx, by)), ((bx, by), (cx, cy)), ((cx, cy), (ax, ay))):
            longest = max(longest, ((px - qx) ** 2 + (py - qy) ** 2) ** 0.5)
    print(len(out.triangles), area, longest, in_hole)
    """
)


def _mesh(api, target):
    run = subprocess.run(
        [sys.executable, "-c", SCRIPT, api, str(target)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr
    triangles, area, longest, in_hole = run.stdout.split()
    return int(triangles), float(area), float(longest), int(in_hole)


@pytest.mark.parametrize("target", [0.5, 0.3, 0.1, 0.05])
def test_a_face_meshed_on_its_own_reaches_the_target(target):
    # The face stands alone, so refinement splits its boundary where it
    # needs to and the mesh reaches the target.
    triangles, area, longest, in_hole = _mesh("single", target)
    assert in_hole == 0
    assert area == pytest.approx(0.96, abs=1e-9)
    assert longest <= 1.5 * target


@pytest.mark.parametrize("target", [0.5, 0.3])
def test_a_batch_of_faces_finishes_and_keeps_its_boundary(target):
    # In a batch the boundary is shared with other faces and is not split on
    # purpose. At 0.3 the long-edge split looped forever.
    triangles, area, longest, in_hole = _mesh("batch", target)
    assert in_hole == 0
    assert area == pytest.approx(0.96, abs=1e-9)
