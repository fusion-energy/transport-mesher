"""Reading CAD from STEP, and writing CadQuery models to it whole.

CadQuery's STEP writer leaves out every face that has an offset curve for an
edge (https://github.com/Open-Cascade-SAS/OCCT/issues/1968), so the parts that
would lose faces are written as splines.
"""
import math
import subprocess
import sys

import cadquery as cq
import pytest

from transport_mesher import surface_enclosed_volume
from transport_mesher.cad import (
    OverlappingSolidsError,
    _step,
    mesh_assembly,
    mesh_shape,
    mesh_step,
)
from transport_mesher.transport_check import check_mesh_coarseness, check_mesh_topology


def _volumes(result):
    """The volume each solid's triangles enclose."""
    faces = {f: t for by_face in result["triangles_by_solid_by_face"].values()
             for f, t in by_face.items() if t}
    volumes = []
    for solid in result["triangles_by_solid_by_face"]:
        triangles = []
        for face, owners in result["face_sense"].items():
            for position, (owner, _) in enumerate(owners):
                if owner == solid:
                    triangles += [t if position == 0 else t[::-1] for t in faces[face]]
        volumes.append(surface_enclosed_volume(result["vertices"], triangles))
    return volumes


def _blade():
    """A prism of 9 faces whose outline is an offset spline, a curve STEP has no writer for."""
    points = [(0, 0), (10, 2), (14, 9), (6, 13), (-3, 7)]
    outline = cq.Workplane().spline(points, periodic=True).close()
    return outline.offset2D(-1).extrude(5)


def test_parts_with_offset_curves_keep_their_faces():
    blade = _blade()
    sub = cq.Assembly(name="sub").add(blade, name="again", loc=cq.Location((60, 0, 0)))
    assembly = cq.Assembly().add(cq.Workplane().box(1, 1, 1), name="box")
    assembly.add(blade, name="blade", loc=cq.Location((20, 0, 0)), color=cq.Color("red"))
    assembly.add(sub)
    result = mesh_assembly(assembly, material_tags=["box", "blade", "again"], tolerance=0.01)
    assert len(result["face_sense"]) == 6 + 9 + 9
    exact = blade.val().Volume()
    assert _volumes(result) == pytest.approx([1, exact, exact], rel=1e-3)
    # The assembly itself is left as it was.
    assert [part.name for part in assembly.children] == ["box", "blade", "sub"]
    assert assembly.children[1].obj is blade


def test_a_shape_with_offset_curves_keeps_its_faces():
    result = mesh_shape(_blade(), "blade", tolerance=0.01)
    assert len(result["face_sense"]) == 9
    assert _volumes(result) == pytest.approx([_blade().val().Volume()], rel=1e-3)


def test_a_part_made_into_splines_still_shares_its_contact_faces():
    hole = cq.Workplane().center(6, 6).circle(1.5).extrude(5)
    blade = _blade().cut(hole)
    frame = cq.Workplane().center(5, 6).rect(40, 40).extrude(5).cut(_blade())
    floor = cq.Workplane().center(5, 6).rect(40, 40).extrude(-1)
    assembly = cq.Assembly()
    # The pin and the floor have no offset curve, so they are written as they are.
    parts = {"blade": blade, "frame": frame, "pin": hole, "floor": floor}
    for name, part in parts.items():
        assembly.add(part, name=name)
    result = mesh_assembly(assembly, material_tags=list(parts))
    # Outside are three tops, and the four sides of the frame, and five faces of the floor.
    outside = sum(len(owners) == 1 for owners in result["face_sense"].values())
    assert outside == 3 + 4 + 5


def test_faces_lost_even_as_splines_are_refused_by_part(monkeypatch):
    blade = _blade()
    assembly = cq.Assembly().add(cq.Workplane().box(1, 1, 1), name="box")
    assembly.add(cq.Assembly(name="sub").add(blade, name="blade"))
    if _step._faces_in(_step._step_of(assembly.export)) == 6 + 9:
        pytest.skip("this cadquery writes offset curves")
    monkeypatch.setattr(cq.Shape, "toSplines", lambda shape, *_: shape)
    with pytest.raises(ValueError, match=r"loses faces of 'blade' \(9 of 9 faces\)$"):
        mesh_assembly(assembly, material_tags=["box", "blade"])


def test_a_shape_used_many_times_is_exported_once(monkeypatch):
    written = []
    monkeypatch.setattr(
        _step, "_step_of", lambda export, f=_step._step_of: written.append(1) or f(export))
    pin = cq.Workplane().circle(1).extrude(2)
    assembly = cq.Assembly()
    for k in range(3):
        assembly.add(pin, name=f"pin{k}", loc=cq.Location((5 * k, 0, 0)))
    result = mesh_assembly(assembly, material_tags=["m"] * 3)
    assert len(result["face_sense"]) == 9
    assert len(written) == 1


def test_a_step_file_meshes_as_its_assembly_does(tmp_path):
    assembly = cq.Assembly()
    assembly.add(cq.Workplane().box(10, 10, 10), name="left")
    assembly.add(cq.Workplane().sphere(3).translate((20, 0, 0)), name="ball")
    path = tmp_path / "model.step"
    assembly.export(str(path))
    expected = mesh_assembly(assembly, material_tags=["a", "b"])
    for step in (path, str(path), path.read_bytes()):
        assert mesh_step(step, material_tags=["a", "b"], length_unit="mm") == expected


def test_solids_are_tagged_with_their_step_names_by_default(tmp_path):
    path = tmp_path / "model.step"
    box = cq.Workplane().box(1, 1, 1)
    cq.Assembly().add(box, name="wall").add(box.translate((2, 0, 0)), name="blanket").export(
        str(path))
    assert mesh_step(path)["material_tags"] == ["wall", "blanket"]


def test_what_is_not_step_is_refused():
    with pytest.raises(ValueError, match="springrep"):
        mesh_step(b"not a step file", material_tags=[])


def test_meshing_a_step_file_needs_no_cad_package(tmp_path):
    """Neither CadQuery nor OpenCASCADE is imported, even where they are installed."""
    path = tmp_path / "box.step"
    cq.Assembly().add(cq.Workplane().box(1, 2, 3)).export(str(path))
    subprocess.run([sys.executable, "-c", f"""
import sys
sys.modules["cadquery"] = sys.modules["OCP"] = None
from transport_mesher.cad import mesh_step
result = mesh_step({str(path)!r}, material_tags=["m"])
assert len(result["face_sense"]) == 6
"""], check=True)


def _swept_band():
    """A 4 x 8 rectangle swept along a closed B-spline loop: four faces, each with a seam."""
    pts = [(100 * math.cos(t) * (1 + 0.1 * math.cos(2 * t)), 60 * math.sin(t), 0)
           for t in (2 * math.pi * k / 12 for k in range(12))]
    path = cq.Workplane("XY").spline(pts, periodic=True)
    plane = cq.Plane(origin=cq.Vector(*pts[0]), xDir=cq.Vector(0, 0, 1),
                     normal=path.val().tangentAt(0))
    return cq.Workplane(plane).rect(4, 8).sweep(path).val()


@pytest.mark.parametrize("tolerance", [0.02, 0.1, 0.5])
def test_a_band_swept_round_a_loop_is_closed_and_does_not_fold(tolerance):
    band = _swept_band()
    result = mesh_shape(band, "band", tolerance=tolerance)
    solids = result["triangles_by_solid_by_face"]
    assert check_mesh_topology(result["vertices"], solids)["clean"]
    assert check_mesh_coarseness(result["vertices"], solids)["solids"][1]["n_fold_edges"] == 0
    assert _volumes(result) == pytest.approx([band.Volume(tol=1e-7)], rel=5e-3)


def _wave_blocks(n, m):
    """Two blocks meeting on a sine wave, the lower's face a spline through `n` of its points
    and the upper's one through `m`, so that the two lie a little apart."""
    def block(points, y):
        xs = [100.0 * k / (points - 1) for k in range(points)]
        wave = [cq.Vector(x, 10.0 * math.sin(2 * math.pi * x / 100.0), 0) for x in xs]
        corners = [cq.Vector(100, y, 0), cq.Vector(0, y, 0)]
        profile = cq.Wire.assembleEdges([
            cq.Edge.makeSpline(wave), cq.Edge.makeLine(wave[-1], corners[0]),
            cq.Edge.makeLine(*corners), cq.Edge.makeLine(corners[1], wave[0])])
        return cq.Solid.extrudeLinear(cq.Face.makeFromWires(profile), cq.Vector(0, 0, 50))
    return cq.Assembly().add(block(n, -30), name="lower").add(block(m, 30), name="upper")


@pytest.mark.parametrize("points", [(60, 60), (300, 301), (100, 101)])
def test_blocks_with_their_own_fits_of_a_shared_face_share_one_surface(points):
    result = mesh_assembly(_wave_blocks(*points), material_tags=["a", "b"], tolerance=0.1,
                           angular_tolerance=0.1)
    assert len(result["face_sense"]) == 11
    assert _volumes(result) == pytest.approx([150000.0, 150000.0], rel=1e-3)


@pytest.mark.parametrize("unit, mm", [("mm", 1.0), ("cm", 10.0), ("m", 1000.0)])
def test_lengths_are_in_the_unit_asked_for(tmp_path, unit, mm):
    """The file is in millimetres. A mesh in another unit is the same mesh, scaled."""
    path = tmp_path / "model.step"
    assembly = cq.Assembly().add(cq.Workplane().sphere(30), name="ball")
    assembly.add(cq.Workplane().box(80, 80, 80).cut(cq.Workplane().sphere(30)), name="box")
    assembly.export(str(path))
    result = mesh_step(path, tolerance=1.0 / mm, length_unit=unit)
    in_mm = mesh_step(path, tolerance=1.0, length_unit="mm")
    # Rounding decides which way a square of the grid is cut, so only that may differ.
    counts = [[len(t) for by_face in r["triangles_by_solid_by_face"].values()
               for t in by_face.values()] for r in (result, in_mm)]
    assert counts[0] == counts[1]
    assert len(result["vertices"]) == len(in_mm["vertices"])
    for a, b in zip(result["vertices"], in_mm["vertices"]):
        assert [x * mm for x in a] == pytest.approx(b, abs=1e-6)
    ball = 4 / 3 * math.pi * 30**3
    assert [v * mm**3 for v in _volumes(result)] == pytest.approx([ball, 80**3 - ball], rel=1e-3)


def test_lengths_are_centimetres_by_default(tmp_path):
    path = tmp_path / "model.step"
    cq.Assembly().add(cq.Workplane().box(20, 20, 20), name="box").export(str(path))
    assert _volumes(mesh_step(path)) == pytest.approx([8.0])
    with pytest.raises(ValueError, match="length_unit"):
        mesh_step(path, length_unit="inch")


def test_solids_can_be_tagged_by_what_the_file_says_of_them(tmp_path):
    path = tmp_path / "model.step"
    parts = cq.Assembly().add(cq.Workplane().box(1, 1, 1), name="wall")
    parts.add(cq.Workplane().box(1, 1, 1), name="tile", loc=cq.Location((2, 0, 0)))
    parts.export(str(path))
    assert mesh_step(path, material_tags="step_names")["material_tags"] == ["wall", "tile"]
    assert len(mesh_step(path, material_tags="step_instances")["material_tags"]) == 2
    with pytest.raises(ValueError, match=r"solids \[1, 2\]"):
        mesh_step(path, material_tags="step_materials")
    with pytest.raises(ValueError, match="material_tags must be"):
        mesh_step(path, material_tags="names")


@pytest.mark.parametrize("unit, volume, depth", [
    ("mm", "1,000 mm³", "0.1 mm"), ("cm", "1 cm³", "0.01 cm"),
])
def test_overlaps_are_described_in_the_unit_asked_for(capsys, unit, volume, depth):
    """Two slabs 100 mm wide, one modelled 0.1 mm into the other."""
    assembly = cq.Assembly()
    assembly.add(cq.Workplane().box(100, 100, 50).translate((0, 0, -25)), name="under")
    assembly.add(cq.Workplane().box(100, 100, 10).translate((0, 0, 4.9)), name="over")
    step, _ = _step.step_of_assembly(assembly)
    with pytest.raises(OverlappingSolidsError) as error:
        mesh_step(step, length_unit=unit)
    assert f"overlap by {volume}" in str(error.value)
    assert f"about {depth} thick" in str(error.value)
    result = mesh_step(step, length_unit=unit, imprint=False)
    printed = capsys.readouterr().out
    assert f"overlap by {volume}" in printed
    assert f"max penetration {depth} ->" in printed
    assert result["overlaps"][0].unit == unit
