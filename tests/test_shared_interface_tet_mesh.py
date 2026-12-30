"""Two solids sharing a curved interface, both tet meshed.

A 30 mm box with a 10 mm sphere cut out of it, plus the sphere sitting in the
hole, so the two solids share the spherical interface. Both are given a
``target_edge_length``, so both get volume meshed.

WHAT THIS PINS. ``mesh_assembly`` used to abort on this geometry with a panic
out of the volume-mesh thread pool::

    orient_3d_sos: all projections degenerate => duplicate vertex

The immediate cause is that the ring reducer walked a PINCHED link polygon (the
same apex vertex at two positions of the cycle), whose polygon DP then formed a
"triangle" with a repeated vertex. That is a degenerate simplex, so the
orientation predicate correctly refused to invent a sign for it.
``ring_around`` now rejects a non-simple cycle, which is what its contract
already promised, and the reducer falls through to the next recovery strategy.

The pinch itself originates further upstream, in the coplanar-region rebuild:
its 2-D flip log can flip a diagonal out and later flip it back, and that
inverse pair replays as two COINCIDENT tets, leaving in-plane faces owned by
four tets instead of two. That is tracked separately; the guard here is what
keeps it from reaching a predicate that cannot sign it.

WHY NOTHING CAUGHT IT. The upstream corruption is exactly volume-neutral, since
every tet involved has zero volume, so the carve's volume gate and every
``test_volume_*`` suite stayed green. The tests below therefore assert the
STRUCTURE of the tet complex (no duplicate tets, no repeated vertex within a
tet, no zero-volume tets) as well as its volume. A volume-only check is
structurally blind to this class of defect.
"""

import numpy as np
import pytest

cq = pytest.importorskip("cadquery")

from transport_mesher.cad import SolidConfig, mesh_assembly  # noqa: E402


BOX_SIDE = 30.0
SPHERE_R = 10.0
SPHERE_X = 20.0
TARGET = 2.0


@pytest.fixture(scope="module")
def shared_interface_result():
    """Mesh the issue-157 assembly, with tets requested on BOTH solids.

    Requesting tets on only one solid does not reproduce the defect: it is the
    combination that drives the shared interface into the coplanar-region path.
    """
    box = cq.Workplane("XY").box(BOX_SIDE, BOX_SIDE, BOX_SIDE)
    sphere = cq.Workplane("XY").moveTo(SPHERE_X, 0).sphere(SPHERE_R)
    box_cut = box.cut(sphere)

    assembly = cq.Assembly()
    assembly.add(box_cut, name="box")
    assembly.add(sphere, name="sphere")

    result = mesh_assembly(
        assembly,
        solid_config=[
            SolidConfig(
                name="box",
                tolerance=0.01,
                angular_tolerance=0.2,
                target_edge_length=TARGET,
            ),
            SolidConfig(
                name="sphere",
                tolerance=0.01,
                angular_tolerance=0.2,
                target_edge_length=TARGET,
            ),
        ],
        imprint="partial",
    )
    cad_volume = {1: box_cut.val().Volume(), 2: sphere.val().Volume()}
    return result, cad_volume


def _tet_volumes(vertices, tetrahedra):
    v = np.asarray(vertices, dtype=float)
    t = np.asarray(tetrahedra, dtype=int)
    a, b, c, d = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]], v[t[:, 3]]
    return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6.0


def test_both_solids_are_tet_meshed(shared_interface_result):
    """The mesh completes at all. This alone is the issue-157 regression.

    Before the fix this raised ``pyo3_runtime.PanicException`` out of the
    volume-mesh thread pool.
    """
    result, _ = shared_interface_result
    tet_data = result["tet_data"]
    assert sorted(tet_data) == [1, 2]
    for sid, td in tet_data.items():
        assert len(td["tetrahedra"]) > 0, f"solid {sid}: no tets"


@pytest.mark.parametrize("sid", [1, 2])
def test_no_duplicate_tets(shared_interface_result, sid):
    """No two tets may share a vertex set.

    Two tets on the same four vertices are coincident, so the face between them
    is owned by four tets and the complex is no longer a valid simplicial
    complex. This is the direct signature of the replayed inverse-flip pair.
    """
    result, _ = shared_interface_result
    tets = [tuple(sorted(t)) for t in result["tet_data"][sid]["tetrahedra"]]
    duplicates = len(tets) - len(set(tets))
    assert duplicates == 0, f"solid {sid}: {duplicates} duplicate tets"


@pytest.mark.parametrize("sid", [1, 2])
def test_no_tet_has_a_repeated_vertex(shared_interface_result, sid):
    """A tet with a repeated vertex is what the orientation predicate choked on."""
    result, _ = shared_interface_result
    bad = [t for t in result["tet_data"][sid]["tetrahedra"] if len(set(t)) != 4]
    assert not bad, f"solid {sid}: {len(bad)} tets with a repeated vertex, e.g. {bad[0]}"


@pytest.mark.parametrize("sid", [1, 2])
def test_no_zero_volume_tets(shared_interface_result, sid):
    """The flat stack tets must never reach the output mesh."""
    result, _ = shared_interface_result
    td = result["tet_data"][sid]
    vols = np.abs(_tet_volumes(td["vertices"], td["tetrahedra"]))
    assert (vols > 1e-12).all(), f"solid {sid}: {(vols <= 1e-12).sum()} zero-volume tets"


@pytest.mark.parametrize("sid,tol", [(1, 0.01), (2, 0.01)])
def test_tet_volume_matches_cad(shared_interface_result, sid, tol):
    """The fill still matches the CAD volume.

    Rejecting a pinched ring makes the reducer decline that one edge removal and
    fall through, so this pins that the remaining recovery strategies still fill
    the solid rather than leaving a hole. The tolerance absorbs the
    chordal-deflection undershoot of a faceted sphere at this target.
    """
    result, cad_volume = shared_interface_result
    td = result["tet_data"][sid]
    measured = np.abs(_tet_volumes(td["vertices"], td["tetrahedra"])).sum()
    reference = cad_volume[sid]
    error = abs(measured - reference) / reference
    assert error < tol, (
        f"solid {sid}: tet volume {measured:.4f} vs CAD {reference:.4f} "
        f"({100 * error:.3f}% off)"
    )


def _faces_of_one_tet(td):
    """The faces only one tet has, as sorted corner coordinates."""
    v = np.asarray(td["vertices"])
    t = np.sort(np.asarray(td["tetrahedra"]), axis=1)
    faces = np.concatenate([t[:, [0, 1, 2]], t[:, [0, 1, 3]],
                            t[:, [0, 2, 3]], t[:, [1, 2, 3]]])
    faces, count = np.unique(faces, axis=0, return_counts=True)
    return {tuple(sorted(map(tuple, v[f].tolist()))) for f in faces[count == 1]}


def test_the_tets_of_both_solids_meet_on_the_shared_face(shared_interface_result):
    """Every tet face on the sphere is, bit for bit, a tet face of the box.

    Each solid's volume mesh may split its boundary's edges, so solids meshed on
    their own are left with hanging nodes between them.
    """
    result, _ = shared_interface_result
    box, sphere = (_faces_of_one_tet(result["tet_data"][sid]) for sid in (1, 2))
    # all of the sphere is in the box but the cap that sticks out of it
    on_box = {f for f in sphere if max(p[0] for p in f) <= BOX_SIDE / 2 + 1e-6}
    assert on_box
    assert on_box <= box
