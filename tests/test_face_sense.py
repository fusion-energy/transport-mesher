"""Explicit per-face sense (``face_sense``) regression tests.

``mesh_assembly`` surfaces, for every face, the owning solid(s) and whether the
face is reversed (``TopAbs_REVERSED``) within each: the forward/reverse volume
information a DAGMC ``GEOM_SENSE_2`` tag or an unstructured-mesh surface→volume
pairing is built from. These tests pin the contract and assert it agrees with
the dict-derived sense (the shared-face blanking in
``triangles_by_solid_by_face``).
"""
from collections import Counter

import cadquery as cq
import pytest

from transport_mesher.cad import mesh_assembly


@pytest.fixture(scope="module")
def two_cubes():
    # 10 cm cube with a 4 cm cube centred on its +x face; imprinting creates a
    # single shared interface face between the two solids.
    big = cq.Workplane().box(10, 10, 10)
    small = cq.Workplane("YZ", origin=(5 + 2, 0, 0)).box(4, 4, 4)
    asm = cq.Assembly()
    asm.add(big, name="big")
    asm.add(small, name="small")
    return mesh_assembly(
        asm, material_tags=["mat_a", "mat_b"],
        imprint="partial", check=False
    )


def test_face_sense_shape(two_cubes):
    """Every meshed face has at least one [solid_id, reversed] owner entry."""
    fs = two_cubes["face_sense"]
    assert fs, "no face_sense emitted"
    for fid, owners in fs.items():
        assert owners, f"face {fid} has no owning solid"
        for entry in owners:
            sid, rev = entry
            assert isinstance(sid, int)
            assert isinstance(rev, bool)


def test_every_meshed_face_has_sense(two_cubes):
    """Each face present in the triangle dict has a sense entry."""
    fs = two_cubes["face_sense"]
    meshed = {
        fid
        for faces in two_cubes["triangles_by_solid_by_face"].values()
        for fid in faces
    }
    missing = meshed - set(fs)
    assert not missing, f"faces missing from face_sense: {missing}"


def test_shared_faces_have_opposite_sense(two_cubes):
    """A shared (imprinted) face is forward in one volume and reverse in the
    other: the core invariant DAGMC/unstructured transport relies on."""
    fs = two_cubes["face_sense"]
    shared = {fid: owners for fid, owners in fs.items() if len(owners) > 1}
    assert shared, "expected at least one shared (imprinted) interface face"
    for fid, owners in shared.items():
        assert len(owners) == 2, f"face {fid} shared by != 2 solids: {owners}"
        revs = sorted(rev for _sid, rev in owners)
        assert revs == [False, True], (
            f"shared face {fid} sense is not opposite (must be forward in one "
            f"volume, reverse in the other): {owners}"
        )


def test_face_sense_matches_triangle_dict(two_cubes):
    """The faces flagged shared by face_sense are exactly the faces appearing
    under more than one solid in triangles_by_solid_by_face (the blanking
    convention): i.e. the explicit sense matches the dict-derived sense."""
    fs = two_cubes["face_sense"]
    appear = Counter()
    for faces in two_cubes["triangles_by_solid_by_face"].values():
        for fid in faces:
            appear[fid] += 1
    shared_in_dict = {fid for fid, c in appear.items() if c > 1}
    shared_in_sense = {fid for fid, owners in fs.items() if len(owners) > 1}
    assert shared_in_sense == shared_in_dict, (
        f"sense-shared {shared_in_sense} != dict-shared {shared_in_dict}"
    )
