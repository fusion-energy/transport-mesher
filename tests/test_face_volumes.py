"""Curved faces meshed to the volume the CAD face encloses.

A chordal mesh inscribes a curved surface, so a coarse mesh of a curved solid
is several percent too small. mesh_assembly moves the vertices inside each
curved face and each curved edge off the surface, by no more than the
deflection, until the facets enclose the CAD volume, without adding a
triangle. These check that a coarse sphere and a coarse cylinder (whose curved
face has no vertex of its own, so only its edges can move) come out at their
CAD volume, that a surface two imprinted solids share stays conformal, and
that a tet-meshed solid's tets, built on its surface, come out at its volume
too.
"""

import cadquery as cq
import numpy as np
import pytest

from transport_mesher import CadModel
from transport_mesher.cad._step import step_of_assembly
from transport_mesher.cad import SolidConfig, _mesh as _mesh_module, mesh_assembly
from transport_mesher.transport_check import check_solid_overlaps

COARSE = dict(tolerance=0.3, angular_tolerance=0.5)


class _Plain:
    """A CadModel whose curved faces are left on the CAD surface."""

    def __init__(self, *args):
        self._model = CadModel(*args)

    def __getattr__(self, name):
        return getattr(self._model, name)

    def mesh(self, *args, **kwargs):
        return self._model.mesh(*args, **kwargs, preserve_face_volumes=False)


def _assembly(**parts):
    assembly = cq.Assembly()
    for name, shape in parts.items():
        assembly.add(shape, name=name)
    return assembly


def _mesh(parts, monkeypatch, preserve, **settings):
    if not preserve:
        monkeypatch.setattr(_mesh_module, "CadModel", _Plain)
    else:
        monkeypatch.setattr(_mesh_module, "CadModel", CadModel)
    configs = [SolidConfig(name, **settings) for name in parts]
    return mesh_assembly(_assembly(**parts), solid_config=configs, check=False)


def _solid_volumes(result):
    """{solid id: volume its triangles enclose}. A shared face is stored
    under one solid and counts against the other."""
    verts = np.asarray(result["vertices"], dtype=float)
    volumes = {}
    for owner, faces in result["triangles_by_solid_by_face"].items():
        for fid, tris in faces.items():
            if not len(tris):
                continue
            t = np.asarray(tris)
            v = np.einsum("ij,ij->", verts[t[:, 0]],
                          np.cross(verts[t[:, 1]], verts[t[:, 2]])) / 6.0
            for sid, _ in result["face_sense"][fid]:
                volumes[sid] = volumes.get(sid, 0.0) + (v if sid == owner else -v)
    return volumes


def _relative_errors(result, parts):
    volumes = _solid_volumes(result)
    cad = [shape.val().Volume(tol=1e-6) for shape in parts.values()]
    return {sid: volumes[sid] / cad[sid - 1] - 1.0 for sid in volumes}


def _all_triangles(result):
    return {
        sid: {fid: [list(t) for t in tris] for fid, tris in faces.items()}
        for sid, faces in result["triangles_by_solid_by_face"].items()
    }


@pytest.mark.parametrize(
    "solid",
    [cq.Workplane().sphere(10), cq.Workplane().cylinder(20, 5)],
    ids=["sphere", "cylinder"],
)
def test_coarse_mesh_encloses_cad_volume(solid, monkeypatch):
    """At a coarse 1% of the size and 0.5 rad, the plain mesh of a sphere is
    3.8% and of a cylinder 1% short; preserved, both are within 0.05%, on
    the same triangles."""
    parts = {"part": solid}
    plain = _mesh(parts, monkeypatch, False, **COARSE)
    kept = _mesh(parts, monkeypatch, True, **COARSE)

    before = abs(_relative_errors(plain, parts)[1])
    after = abs(_relative_errors(kept, parts)[1])
    assert before > 0.009
    assert after < 5e-4
    assert after < before / 20.0
    assert _all_triangles(kept) == _all_triangles(plain)


def test_no_vertex_moves_further_than_the_deflection(monkeypatch):
    """Every vertex stays within the chordal deflection of where it was
    meshed."""
    parts = {"part": cq.Workplane().sphere(10).cut(cq.Workplane().cylinder(30, 4))}
    plain = _mesh(parts, monkeypatch, False, **COARSE)
    kept = _mesh(parts, monkeypatch, True, **COARSE)
    assert len(kept["vertices"]) == len(plain["vertices"])
    moved = np.linalg.norm(
        np.asarray(kept["vertices"], dtype=float) - np.asarray(plain["vertices"], dtype=float),
        axis=1,
    )
    assert moved.max() > 0.01
    assert moved.max() <= COARSE["tolerance"] * (1.0 + 1e-9)


def _open_edges(result, sid):
    """Edges of solid *sid*'s triangles, by vertex index, not used twice."""
    fids = {fid for fid, entries in result["face_sense"].items()
            if any(s == sid for s, _ in entries)}
    uses = {}
    for faces in result["triangles_by_solid_by_face"].values():
        for fid, tris in faces.items():
            if fid not in fids:
                continue
            for tri in tris:
                for k in range(3):
                    a, b = tri[k], tri[(k + 1) % 3]
                    key = (min(a, b), max(a, b))
                    uses[key] = uses.get(key, 0) + 1
    return sum(1 for n in uses.values() if n != 2)


def test_shared_curved_face_stays_conformal(monkeypatch):
    """A sphere in a spherical shell, imprinted: the sphere they share is one
    set of vertices, so moving it fixes both solids, and each stays closed
    on the vertex indices of the other."""
    core = cq.Workplane().sphere(5)
    parts = {"core": core, "shell": cq.Workplane().sphere(10).cut(core)}
    plain = _mesh(parts, monkeypatch, False, **COARSE)
    kept = _mesh(parts, monkeypatch, True, **COARSE)

    shared = [fid for fid, entries in kept["face_sense"].items() if len(entries) == 2]
    assert shared, "the imprint should share the inner sphere"
    shared_verts = {
        v for faces in kept["triangles_by_solid_by_face"].values()
        for fid, tris in faces.items() if fid in shared for tri in tris for v in tri
    }
    assert any(kept["vertices"][v] != plain["vertices"][v] for v in shared_verts)

    for sid in (1, 2):
        assert _open_edges(kept, sid) == 0
    before = _relative_errors(plain, parts)
    after = _relative_errors(kept, parts)
    for sid in after:
        assert abs(before[sid]) > 0.03
        assert abs(after[sid]) < 1e-3


def _tet_volume(result):
    """The volume of solid 1's tetrahedra."""
    td = result["tet_data"][1]
    v = np.asarray(td["vertices"], dtype=float)
    t = np.asarray(td["tetrahedra"])
    a, b, c, d = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]], v[t[:, 3]]
    return np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))).sum() / 6.0


@pytest.mark.parametrize(
    "solid",
    [cq.Workplane().sphere(10), cq.Workplane().cylinder(20, 5),
     cq.Workplane().add(cq.Solid.makeTorus(10, 3))],
    ids=["sphere", "cylinder", "torus"],
)
def test_tet_meshed_solid_encloses_cad_volume(solid, monkeypatch):
    """A tet-meshed solid's volume mesh is built on its surface, so its
    curved faces are moved before it is meshed. Plain, the tets of a sphere,
    a cylinder and a torus are 0.13 to 0.53% short; kept, they and the
    surface returned with them are within 1e-5."""
    parts = {"part": solid}
    plain = _mesh(parts, monkeypatch, False, target_edge_length=4.0)
    kept = _mesh(parts, monkeypatch, True, target_edge_length=4.0)
    cad = solid.val().Volume(tol=1e-6)
    assert abs(_tet_volume(plain) / cad - 1.0) > 1e-3
    assert abs(_tet_volume(kept) / cad - 1.0) < 1e-5
    assert abs(_relative_errors(kept, parts)[1]) < 1e-5


def test_tet_face_moves_along_the_surface_normal(monkeypatch):
    """Inside a tet-meshed cylinder's curved face every vertex moves out
    along the surface's normal, all by one distance, so each ring of its
    grid stays in its plane: moved along the mesh's vertex normals, rings
    tilt, and the volume mesher fills them with flat tetrahedra. The cylinder
    is thin against its tets, as one that is not is given no grid."""
    parts = {"part": cq.Workplane().cylinder(20, 5)}
    kept = _mesh(parts, monkeypatch, True, target_edge_length=6.0)
    verts = np.asarray(kept["vertices"], dtype=float)
    used = np.unique([v for faces in kept["triangles_by_solid_by_face"].values()
                      for tris in faces.values() for tri in tris for v in tri])
    radius = np.hypot(verts[used, 0], verts[used, 1])
    side = np.abs(verts[used, 2]) < 10.0 - 1e-9
    assert side.sum() > 20
    assert radius[side].min() > 5.0 + 1e-3
    assert np.ptp(radius[side]) < 1e-9
    # The circles move out in their planes, so the flat ends keep their area.
    assert set(np.abs(verts[used, 2][~side])) == {10.0}
    assert radius[~side].max() <= 5.0 + SolidConfig("").tolerance


@pytest.mark.parametrize("filled", [(), ("first",), ("first", "second")])
@pytest.mark.parametrize("second_radius", [1, 4, 5])
def test_touching_spheres_are_not_pushed_into_each_other(second_radius, filled):
    """Spheres touching at a point, which both moves push the facets past. Only
    the vertices round the contact stay put, so both keep their CAD volume."""
    radii = {"first": 5, "second": second_radius}
    result = mesh_assembly(
        _assembly(
            first=cq.Workplane().sphere(5).translate((-5, 0, 0)),
            second=cq.Workplane().sphere(second_radius).translate((second_radius, 0, 0)),
        ),
        solid_config=[
            SolidConfig(name, tolerance=0.01, angular_tolerance=0.2,
                        target_edge_length=radii[name] / 5 if name in filled else None)
            for name in radii
        ],
        check=False,
    )
    assert check_solid_overlaps(
        result["vertices"], result["triangles_by_solid_by_face"]
    )["clean"]
    volumes = sorted(_solid_volumes(result).values())
    expected = sorted(4 / 3 * np.pi * r**3 for r in radii.values())
    assert volumes == pytest.approx(expected, rel=1e-6)


def test_a_coarse_cylinder_encloses_its_volume_to_nine_digits():
    """Its edges alone can move, and the arcs they are measured against are
    sampled: no part of the sampling's error may be left."""
    model = CadModel(step_of_assembly(_assembly(c=cq.Workplane().circle(4).extrude(20)))[0])
    mesh = model.mesh([0.1], [0.2], [None])
    p = np.array(mesh["vertices"])[np.array(mesh["triangles"])]
    volume = abs(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum()) / 6
    assert volume == pytest.approx(320 * np.pi, rel=2e-9)
