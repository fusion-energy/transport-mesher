"""The STEP text of CadQuery models, which is how the mesher reads them.

CadQuery writes the file itself, so nothing here imports it.
"""

import os
import tempfile


def _faces_in(step):
    """The number of faces in STEP text."""
    return step.count(b"ADVANCED_FACE(")


def _step_of(export):
    """The STEP text that *export*, a method of a cadquery assembly or shape, writes."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "assembly.step")
        export(path)
        with open(path, "rb") as f:
            return f.read()


def _splines_if_faces_are_lost(shape, name):
    """*shape*, or a copy of it as splines if STEP would leave out faces of it."""
    faces = len(shape.Faces())
    if _faces_in(_step_of(shape.exportStep)) >= faces:
        return shape
    shape = shape.toSplines(9, 1e-6)
    missing = faces - _faces_in(_step_of(shape.exportStep))
    if missing > 0:
        raise ValueError(
            f"CadQuery's STEP export loses faces of {name!r} ({missing} of {faces} faces)"
        )
    return shape


def step_of_assembly(assembly):
    """``(step, names)``: the STEP text of a CadQuery assembly with every face of its parts,
    and the name of the part each solid is from, in the file's order.

    CadQuery's STEP writer leaves out, without a word, every face with an offset curve for an
    edge (https://github.com/Open-Cascade-SAS/OCCT/issues/1968), so the parts that lose faces are
    written as splines.
    """
    parts = list(assembly)
    # A part's name is its path from the assembly, whose own name is often random.
    names = [
        name.split("/", 1)[-1]
        for shape, name, location, _ in parts for _ in shape.moved(location).Solids()
    ]
    step = _step_of(assembly.export)
    # CadQuery writes a shape once per color, however many parts share it.
    written = {
        (frozenset(shape.Faces()), color and color.toTuple()) for shape, _, _, color in parts
    }
    if _faces_in(step) >= sum(len(faces) for faces, _ in written):
        return step, names
    whole, splines = type(assembly)(), {}
    for number, (shape, name, location, color) in enumerate(parts):
        key = frozenset(shape.Faces())
        if key not in splines:
            splines[key] = _splines_if_faces_are_lost(shape, name.rsplit("/", 1)[-1])
        whole.add(splines[key], loc=location, name=str(number), color=color)
    return _step_of(whole.export), names


def step_of_shape(shape):
    """The STEP text of a CadQuery shape or workplane, with every face of it."""
    if hasattr(shape, "val"):
        shape = shape.val()
    return _step_of(_splines_if_faces_are_lost(shape, "the shape").exportStep)
