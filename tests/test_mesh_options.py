"""The options of mesh_assembly: checked before any geometry, and threads change no mesh."""
import inspect

import cadquery as cq
import numpy as np
import pytest

from transport_mesher import set_scoped_thread_count
from transport_mesher.cad import OverlappingSolidsError, SolidConfig, mesh_assembly, mesh_step
from transport_mesher.cad._mesh import _threads


def _assembly():
    """Nested spherical shells, a torus around them, a box cut by a cylinder
    and a lofted solid: shared curved faces, seams and poles, a solid touching
    two others, and B-spline faces for the CDT."""
    inner = cq.Workplane().sphere(10)
    shell = cq.Workplane().sphere(14).cut(inner)
    torus = cq.Workplane().add(cq.Solid.makeTorus(30, 6))
    box = cq.Workplane().box(20, 20, 20).translate((0, 0, 40))
    rod = cq.Workplane().cylinder(30, 4).translate((0, 0, 40))
    loft = (
        cq.Workplane().workplane(offset=-60).ellipse(12, 6)
        .workplane(offset=15).circle(8).loft()
    )
    asm = cq.Assembly()
    asm.add(inner, name="inner")
    asm.add(shell, name="shell")
    asm.add(torus, name="torus")
    asm.add(box.cut(rod), name="box")
    asm.add(rod.intersect(cq.Workplane().box(20, 20, 20).translate((0, 0, 40))), name="rod")
    asm.add(loft, name="loft")
    return asm


def _configs():
    return [
        SolidConfig(name, tolerance=0.2, angular_tolerance=0.3)
        for name in ("inner", "shell", "torus", "box", "rod", "loft")
    ]


def _mesh(threads, imprint_threads=1):
    result = mesh_assembly(
        _assembly(), solid_config=_configs(), imprint_threads=imprint_threads,
        mesh_threads=threads,
    )
    return result["vertices"], result["triangles_by_solid_by_face"]


def test_the_mesh_does_not_depend_on_the_thread_count():
    reference = _mesh(1)
    assert reference[0] and len(reference[1]) == 6
    for threads in (2, 4, 8, "all"):
        assert _mesh(threads, imprint_threads=threads) == reference, threads


@pytest.mark.parametrize("option", ["mesh_threads", "imprint_threads"])
@pytest.mark.parametrize("value", [0, -1, True, False, 1.0, 1.5, None, "some", "4", {}])
@pytest.mark.parametrize("entrypoint", [mesh_assembly, mesh_step])
def test_bad_threads_are_refused_before_the_cad_is_read(entrypoint, option, value):
    with pytest.raises(ValueError, match=f"{option} must be 'all' or a positive int"):
        entrypoint(cq.Assembly().add(cq.Workplane().box(1, 1, 1))
                   if entrypoint is mesh_assembly else b"", material_tags=[],
                   **{option: value})


def test_threads_take_int_likes():
    assert _threads(np.int64(4), "mesh_threads") == 4
    assert _threads("all", "mesh_threads") is None


@pytest.mark.parametrize("value", [True, "off", "none", 1, 4, {}])
def test_an_unknown_imprint_is_refused(value):
    with pytest.raises(ValueError, match="imprint must be 'partial', 'full', None or False"):
        mesh_assembly(_assembly(), solid_config=_configs(), imprint=value)


@pytest.mark.parametrize("entrypoint", [mesh_assembly, mesh_step])
def test_defaults(entrypoint):
    params = inspect.signature(entrypoint).parameters
    assert params["imprint"].default == "partial"
    for name in ("imprint_threads", "mesh_threads"):
        assert params[name].default == "all"
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY


def test_the_thread_limit_is_lifted_after_an_error():
    with pytest.raises(ValueError, match="'nope' not found"):
        mesh_assembly(_assembly(), solid_config=[SolidConfig("nope")], mesh_threads=2,
                      imprint_threads=2)
    assert set_scoped_thread_count(None) is None


def test_zero_threads_raise_in_rust_too():
    with pytest.raises(ValueError, match="threads must be at least 1"):
        set_scoped_thread_count(0)


@pytest.mark.parametrize("tolerance", [0.0, -1.0, float("nan"), float("inf")])
def test_a_tolerance_must_be_positive(tolerance):
    with pytest.raises(ValueError, match="tolerance"):
        mesh_assembly(cq.Assembly().add(cq.Workplane().box(1, 1, 1)), material_tags=["m"],
                      tolerance=tolerance)


def _boxes(size=10):
    asm = cq.Assembly()
    asm.add(cq.Workplane().box(10, 10, 10), name="left")
    asm.add(cq.Workplane().box(size, size, size).translate((5 + size / 2, 0, 0)), name="right")
    return asm


def _shared(result):
    return sum(len(owners) == 2 for owners in result["face_sense"].values())


@pytest.mark.parametrize("imprint", ["partial", "full", None])
def test_solids_that_touch_share_the_face_between_them(imprint):
    result = mesh_assembly(_boxes(), material_tags=["a", "b"], imprint=imprint)
    assert (len(result["face_sense"]), _shared(result)) == (11, 1)


@pytest.mark.parametrize("imprint", ["partial", None])
def test_a_face_touched_in_part_is_split(imprint):
    result = mesh_assembly(_boxes(4), material_tags=["a", "b"], imprint=imprint)
    assert (len(result["face_sense"]), _shared(result)) == (12, 1)


def test_imprint_false_shares_nothing():
    result = mesh_assembly(_boxes(), material_tags=["a", "b"], imprint=False)
    assert (len(result["face_sense"]), _shared(result)) == (12, 0)


def test_a_fine_solid_leaves_the_faces_of_its_neighbour_alone():
    """Of the solids that touch the fine one, only the thin shell round it is meshed finer."""
    def triangles(tolerance):
        result = mesh_assembly(_assembly(), solid_config=[
            SolidConfig(c.name, tolerance if c.name == "inner" else 0.5, 0.5)
            for c in _configs()], check=False)
        own = {f for f, owners in result["face_sense"].items() if len(owners) == 1}
        return {(s, f): len(t) for s, faces in result["triangles_by_solid_by_face"].items()
                for f, t in faces.items() if f in own and s > 2}
    assert triangles(0.01) == triangles(0.5)


def _overlapping_boxes():
    assembly = cq.Assembly()
    assembly.add(cq.Workplane().box(10, 10, 10), name="a")
    assembly.add(cq.Workplane().box(4, 4, 4).translate((6, 0, 0)), name="b")
    return assembly


@pytest.mark.parametrize("imprint", ["partial", "full", None])
def test_an_imprinted_mesh_refuses_overlapping_solids(imprint):
    with pytest.raises(OverlappingSolidsError):
        mesh_assembly(_overlapping_boxes(), material_tags=["a", "b"], imprint=imprint)


@pytest.mark.parametrize("filled", [None, ["a", "b"]])
def test_a_mesh_not_imprinted_keeps_overlapping_solids_whole(filled, capsys):
    result = mesh_assembly(_overlapping_boxes(), material_tags=["a", "b"], imprint=False,
                           tet_volumes=filled, target_edge_length=2.0 if filled else None)
    assert not result["imprinted"]
    [overlap] = result["overlaps"]
    assert {overlap.name_a, overlap.name_b} == {"a", "b"}
    assert overlap.shared == pytest.approx(16.0)
    assert overlap.solids == (1, 2)
    assert overlap.depth == pytest.approx(1.0, rel=0.05)
    assert "overlap by" in capsys.readouterr().out
    vertices = np.array(result["vertices"])
    for solid, volume in ((1, 1000.0), (2, 64.0)):
        corners = vertices[np.concatenate(
            [np.reshape(t, (-1, 3)) for t in result["triangles_by_solid_by_face"][solid].values()]
        ).astype(int)]
        found = np.einsum("ij,ij->", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) / 6
        assert found == pytest.approx(volume)


def test_a_gap_in_the_cad_is_told_from_a_contact():
    """b touches a, and c is 0.02 from b: closer than the contact tolerance, but apart."""
    assembly = cq.Assembly()
    for name, x in (("a", 0.0), ("b", 10.0), ("c", 20.02)):
        assembly.add(cq.Workplane().box(10, 10, 10).translate((x, 0, 0)), name=name)
    tags = ["a", "b", "c"]
    result = mesh_assembly(assembly, material_tags=tags, imprint=False, contact_tolerance=0.1)
    assert (result["contact_tolerance"], result["separated"]) == (0.1, [(2, 3)])
    result = mesh_assembly(assembly, material_tags=tags, imprint=False, contact_tolerance=0.01)
    assert result["separated"] == []
    assert mesh_assembly(assembly, material_tags=tags, imprint=False)["contact_tolerance"] == 1.0
    assert mesh_assembly(assembly, material_tags=tags)["contact_tolerance"] is None


def test_contact_tolerance_needs_a_mesh_that_is_not_imprinted():
    with pytest.raises(ValueError, match="needs imprint=False"):
        mesh_assembly(_boxes(), material_tags=["a", "b"], contact_tolerance=0.1)
    with pytest.raises(ValueError, match="non-negative"):
        mesh_assembly(_boxes(), material_tags=["a", "b"], imprint=False, contact_tolerance=-1.0)
