"""Mesh determinism regression test.

``mesh_assembly`` is bit-reproducible run-to-run for a given input and version:
surface *and* tet meshing, regardless of thread count. This is what makes
a comparison of transport codes mesh-independent and lets downstream baselines
be exact. Lock it so a future change that reintroduces thread-order or
hash-iteration nondeterminism is caught immediately.
"""
import contextlib
import hashlib
import io

import numpy as np
import cadquery as cq
import pytest

from transport_mesher.cad import mesh_assembly


def _round_hash(a):
    arr = np.ascontiguousarray(np.round(np.asarray(a, dtype=float), 9))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _int_hash(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def _two_cubes():
    asm = cq.Assembly()
    asm.add(cq.Workplane().box(10, 10, 10), name="a")
    asm.add(cq.Workplane("YZ", origin=(7, 0, 0)).box(4, 4, 4), name="b")
    return asm


def _surface_fingerprint(r):
    tris = [
        tuple(t)
        for faces in r["triangles_by_solid_by_face"].values()
        for ft in faces.values()
        for t in ft
    ]
    return (_round_hash(r["vertices"]), hashlib.sha256(repr(tris).encode()).hexdigest())


def _tet_fingerprint(r):
    return tuple(
        (sid, _round_hash(r["tet_data"][sid]["vertices"]),
         _int_hash(r["tet_data"][sid]["tetrahedra"]))
        for sid in sorted(r["tet_data"])
    )


def test_surface_mesh_is_deterministic():
    """Two surface meshes of the same imprinted assembly are bit-identical."""
    with _quiet():
        r1 = mesh_assembly(_two_cubes(), material_tags=["a", "b"],
                           imprint="partial", check=False)
        r2 = mesh_assembly(_two_cubes(), material_tags=["a", "b"],
                           imprint="partial", check=False)
    assert _surface_fingerprint(r1) == _surface_fingerprint(r2), (
        "surface mesh (vertices/triangle emit order) is not bit-reproducible "
        "run-to-run: a thread-order or hash-iteration nondeterminism regression"
    )


@pytest.mark.parametrize("model", ["Cuboid", "Sphere"])
def test_tet_mesh_is_deterministic(model):
    """Two tet meshes of the same solid are bit-identical (verts + connectivity)."""
    import model_benchmark_zoo as zoo

    def run():
        with _quiet():
            return mesh_assembly(
                getattr(zoo, model)().cadquery_assembly(),
                material_tags=["m"], tet_volumes=["m"],
                target_edge_length=2.0, check=False,
            )

    assert _tet_fingerprint(run()) == _tet_fingerprint(run()), (
        f"{model}: tet mesh (vertices + connectivity) is not bit-reproducible "
        f"run-to-run"
    )


def test_conforming_carve_tet_mesh_is_deterministic():
    """The conforming carve must be reproducible too.

    ``Cuboid`` and ``Sphere`` above never reach ``recover_face_by_cavity``, so
    nothing covered the cavity re-triangulation -- and its ``HashSet`` iteration
    order leaked straight into the result. Paraboloid landed on three different
    tet counts (17267/17269/17270) over identical runs, sometimes filling its
    boundary exactly and sometimes leaking 1.6e-7, which also made the zoo fill
    sweep's totals wobble.
    """
    import model_benchmark_zoo as zoo

    def run():
        with _quiet():
            return mesh_assembly(
                zoo.Paraboloid().cadquery_assembly(),
                material_tags=["m"], tet_volumes=["m"],
                target_edge_length=1.5, check=False,
            )

    assert _tet_fingerprint(run()) == _tet_fingerprint(run()), (
        "conforming-carve tet mesh is not bit-reproducible run-to-run: the "
        "cavity re-triangulation is iterating a hash container again"
    )
