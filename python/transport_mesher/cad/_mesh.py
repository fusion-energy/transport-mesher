"""Meshing CAD: options in, ``vertices_to_h5m``-compatible output out."""

import contextlib
import operator
import os
import threading
from dataclasses import dataclass

import numpy as np

from transport_mesher import CadModel, mesh_solids, set_scoped_thread_count

from ._overlaps import CadOverlap, MeshFidelityError, find_overlaps, raise_for_overlaps
from ._step import step_of_assembly, step_of_shape

# Surface meshing tolerances when the caller sets none: the chordal deflection
# (cm) and the angular deflection (radians). Chosen on large imported B-spline
# models, where 0.5 / 0.2 kept the worst solid's volume within 0.2% and lost no
# particles; at an angular tolerance of 0.5 the two faces of a 0.7 cm wall
# crossed and particles were lost.
_DEFAULT_TOLERANCE = 0.5
_DEFAULT_ANGULAR_TOLERANCE = 0.2

# The cap on the estimated interior points of one tet volume mesh.
_MAX_INTERIOR_POINTS = 20_000_000

# Millimetres in each ``length_unit``, and what ``material_tags`` may take from a STEP file.
_UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0}
_STEP_TAGS = {"step_names": "names", "step_instances": "instances",
              "step_materials": "materials"}

# CadModel's name for each ``imprint``.
_IMPRINTS = {"partial": "partial", "full": "full", None: "off", False: None}


@dataclass
class SolidConfig:
    """Per-solid meshing configuration.

    Parameters
    ----------
    name : str
        Solid name: the name of its part in the CadQuery assembly, or of its
        product in the STEP file. Also used as the DAGMC material tag. Every
        solid of a part with several takes the part's configuration.
    tolerance : float
        Chordal deflection of the surface mesh (cm, default 0.5).
    angular_tolerance : float
        Angular deflection of the surface mesh (radians, default 0.2).
    target_edge_length : float or None
        If set, the solid is filled with tetrahedra of about this edge length,
        and no edge of its surface is made longer than it.
    max_edge_to_thickness : float or None
        Shorter tetrahedra in thin walls: no edge longer than about this many
        times the thickness of the wall it is on, down to a tenth of
        ``target_edge_length``. Tetrahedra much longer than their wall is thick
        are flat; at 4, few or none are. It takes more of them, about 16 times as
        many where it makes edges 4 times shorter. A solid that cannot be meshed
        so is meshed without, with a warning. None leaves every edge at
        ``target_edge_length``.
    """

    name: str
    tolerance: float = _DEFAULT_TOLERANCE
    angular_tolerance: float = _DEFAULT_ANGULAR_TOLERANCE
    target_edge_length: float | None = None
    max_edge_to_thickness: float | None = None


def _leaf(name):
    return name.rsplit("/", 1)[-1]


def _threads(value, name):
    """A thread count, or None for ``"all"``."""
    if isinstance(value, str) and value == "all":
        return None
    try:
        # operator.index takes numpy integers too; a bool is never a count.
        count = None if isinstance(value, bool) else operator.index(value)
    except TypeError:
        count = None
    if count is None or count < 1:
        raise ValueError(f"{name} must be 'all' or a positive int, got {value!r}")
    return count


# The scoped pool is process wide, so one caller at a time may change it.
_THREAD_LOCK = threading.RLock()


@contextlib.contextmanager
def _thread_limit(threads):
    """Run the Rust work inside on ``threads`` threads (None: as it was)."""
    if threads is None:
        yield
        return
    with _THREAD_LOCK:
        previous = set_scoped_thread_count(threads)
        try:
            yield
        finally:
            set_scoped_thread_count(previous)


def _imprint_mode(imprint):
    if imprint is not False and imprint not in ("partial", "full", None):
        raise ValueError(
            f"imprint must be 'partial', 'full', None or False, got {imprint!r}"
        )
    return _IMPRINTS[imprint]


def _configs(names, material_tags, solid_config, tolerance, angular_tolerance,
             tet_volumes, target_edge_length, max_edge_to_thickness):
    """One :class:`SolidConfig` per solid, named by its material tag."""
    if solid_config is None:
        if material_tags is None:
            raise ValueError("Either solid_config or material_tags must be provided")
        tags = list(material_tags)
        if len(tags) != len(names):
            raise ValueError(f"{len(tags)} material tags for {len(names)} solids")
        filled = set(tet_volumes or ())
        unknown = sorted(filled - set(tags))
        if unknown:
            raise ValueError(f"tet_volumes {unknown} are not material tags")
        return [
            SolidConfig(tag, tolerance, angular_tolerance,
                        target_edge_length if tag in filled else None,
                        max_edge_to_thickness if tag in filled else None)
            for tag in tags
        ]
    leaves = [_leaf(name) for name in names]
    of_solid = [None] * len(names)
    for config in solid_config:
        solids = [i for i, name in enumerate(names) if name == config.name]
        solids = solids or [i for i, leaf in enumerate(leaves) if leaf == config.name]
        if not solids:
            raise ValueError(
                f"SolidConfig name {config.name!r} not found. Available: {sorted(set(leaves))}"
            )
        for i in solids:
            of_solid[i] = config
    for i, leaf in enumerate(leaves):
        if of_solid[i] is None:
            print(f"  Warning: solid {leaf!r} not in solid_config, using defaults")
            of_solid[i] = SolidConfig(leaf)
    return of_solid


def _mesh_model(model, names, configs, check, max_interior_points, imprinted=True,
                contact_tolerance=None, unit="cm"):
    """Mesh ``model`` and lay the result out as ``vertices_to_h5m`` takes it.

    A mesh that is not ``imprinted`` is returned whatever overlaps or crosses in it.
    """
    tags = [config.name for config in configs]
    targets = [config.target_edge_length for config in configs]
    meshed = model.mesh(
        [config.tolerance for config in configs],
        [config.angular_tolerance for config in configs],
        targets,
        check=check,
        contact_tolerance=contact_tolerance,
    )
    overlaps = []
    if meshed["overlaps"]:
        volumes = model.volumes()
        overlaps = [
            CadOverlap(names[a - 1], names[b - 1], shared, volumes[a - 1], volumes[b - 1],
                       area, tuple(box), (a, b), depth, unit)
            for a, b, depth, (shared, area, box) in meshed["overlaps"]
        ]
        if imprinted:
            raise_for_overlaps(overlaps)
    if imprinted and meshed["crossing"]:
        raise MeshFidelityError(
            "\n  ".join(["The surface mesh crosses itself:", *meshed["crossing"]])
            + "\ncheck=False returns the mesh as it is."
        )
    for problem in [*meshed["problems"], *meshed["crossing"], *map(str, overlaps)]:
        print(f"  WARNING: {problem}")

    vertices, triangles = meshed["vertices"], meshed["triangles"]
    labels, owners = meshed["triangle_face_ids"], meshed["face_owners"]
    face_of = np.asarray(labels, dtype=np.int64)
    bounding = {solid: [] for solid in range(1, len(tags) + 1)}
    for face, bounded in enumerate(owners, 1):
        for solid, _ in bounded:
            bounding[solid].append(face)
    to_fill = {
        solid: (np.flatnonzero(np.isin(face_of, bounding[solid])).tolist(), target)
        for solid, target in enumerate(targets, 1)
        if target is not None
    }
    tet_data = None
    if to_fill:
        tet_data, surface, unmatched = mesh_solids(
            vertices, triangles, labels, to_fill, max_interior_points=max_interior_points,
            max_edge_to_thickness={
                solid: configs[solid - 1].max_edge_to_thickness for solid in to_fill
                if configs[solid - 1].max_edge_to_thickness is not None
            },
        )
        for solid in surface["thin_as_is"]:
            print(f"  WARNING: solid {tags[solid - 1]!r} could not be meshed with shorter edges in "
                  "its thin walls, so max_edge_to_thickness was not used for it")
        if unmatched:
            print(f"  WARNING: {unmatched} surface triangle(s) between solids are not a face "
                  "of the tets on both sides")
        # The surface as the tets split it, so that its triangles are their faces.
        vertices, triangles = surface["vertices"], surface["triangles"]
        face_of = face_of[np.asarray(surface["parents"], dtype=np.int64)]
    corners = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    order = np.argsort(face_of, kind="stable")
    ends = np.searchsorted(face_of[order], np.arange(1, len(owners) + 2))
    by_face, indices = {}, {}
    for face, bounded in enumerate(owners, 1):
        indices[face] = order[ends[face - 1]:ends[face]]
        # Pointing out of the first solid the face bounds.
        inward = bounded[0][1]
        by_face[face] = corners[indices[face]][:, [0, 2, 1] if inward else [0, 1, 2]].tolist()

    # A shared face's triangles are given once, under its first solid; the
    # other's entry is empty.
    triangles_by_solid_by_face = {solid: {} for solid in range(1, len(tags) + 1)}
    for face, bounded in enumerate(owners, 1):
        for position, (solid, _) in enumerate(bounded):
            triangles_by_solid_by_face[solid][face] = by_face[face] if position == 0 else []
    result = {
        "vertices": [list(vertex) for vertex in vertices],
        "triangles_by_solid_by_face": triangles_by_solid_by_face,
        "material_tags": tags,
        "face_sense": {
            face: [[solid, bool(reversed_)] for solid, reversed_ in bounded]
            for face, bounded in enumerate(owners, 1)
        },
        "imprinted": imprinted,
        "overlaps": overlaps,
        "contact_tolerance": meshed["contact_tolerance"],
        "separated": meshed["separated"],
    }
    if tet_data is not None:
        result["tet_data"] = tet_data
    if check:
        from transport_mesher.transport_check import assess_mesh

        for warning in assess_mesh(
            result["vertices"], triangles_by_solid_by_face, length_unit=unit
        )["warnings"]:
            print(f"  WARNING: {warning}")
    return result


def _names(model, names):
    """*names*, one for each solid of *model*, or the names in its STEP file if None."""
    if names is None:
        return [name or f"solid_{i}" for i, name in enumerate(model.names, 1)]
    if len(names) != len(model.names):
        raise ValueError(
            f"the assembly has {len(names)} solids and its STEP file {len(model.names)}"
        )
    return names


def _mesh_step(step, names, *, imprint, imprint_threads, mesh_threads, check,
               max_interior_points, contact_tolerance, by_name=False, unit_mm=1.0, unit="cm",
               **options):
    if contact_tolerance is not None and imprint is not False:
        raise ValueError("contact_tolerance needs imprint=False: imprinted solids share the "
                         "faces where they touch")
    step_tags = None
    if by_name and isinstance(options["material_tags"], str):
        step_tags = _STEP_TAGS.get(options["material_tags"])
        if step_tags is None:
            raise ValueError(f"material_tags must be a list or one of {sorted(_STEP_TAGS)}, "
                             f"got {options['material_tags']!r}")
        options["material_tags"] = None
    if not by_name and options["material_tags"] is None and options["solid_config"] is None:
        raise ValueError("Either solid_config or material_tags must be provided")
    mode = _imprint_mode(imprint)
    imprint_threads = _threads(imprint_threads, "imprint_threads")
    mesh_threads = _threads(mesh_threads, "mesh_threads")
    with _thread_limit(imprint_threads):
        try:
            model = CadModel(step, mode, unit_mm)
        except ValueError:
            # Solids that overlap can stop the imprint. Say which, if that is why.
            if mode is not None:
                model = CadModel(step, None, unit_mm)
                found = find_overlaps(model, _names(model, names), progress=False,
                                      unit=unit).overlaps
                if found:
                    raise_for_overlaps(found)
            raise
    if step_tags is not None:
        given = getattr(model, step_tags)
        missing = [i for i, tag in enumerate(given, 1) if tag is None]
        if missing:
            raise ValueError(f"the STEP file gives solids {missing} no name of that kind")
        options["material_tags"] = given
    names = _names(model, names)
    if by_name and options["material_tags"] is None and options["solid_config"] is None:
        options["material_tags"] = [_leaf(name) for name in names]
    configs = _configs(names, **options)
    with _thread_limit(mesh_threads):
        return _mesh_model(model, names, configs, check, max_interior_points,
                           imprinted=mode is not None,
                           contact_tolerance=contact_tolerance, unit=unit)


def mesh_step(
    step,
    material_tags: list[str] | str | None = None,
    tolerance: float = _DEFAULT_TOLERANCE,
    angular_tolerance: float = _DEFAULT_ANGULAR_TOLERANCE,
    tet_volumes: list[str] | None = None,
    target_edge_length: float | None = None,
    imprint="partial",
    solid_config: list[SolidConfig] | None = None,
    check: bool = True,
    *,
    imprint_threads="all",
    mesh_threads="all",
    max_interior_points: int = _MAX_INTERIOR_POINTS,
    max_edge_to_thickness: float | None = None,
    length_unit: str = "cm",
    contact_tolerance: float | None = None,
) -> dict:
    """Mesh a STEP file, given as a path or its bytes.

    The options and the result are those of :func:`mesh_assembly`, with these
    differences. ``length_unit`` (``"mm"``, ``"cm"`` or ``"m"``) is the unit of
    every length given and returned: centimetres by default, as DAGMC takes,
    whatever unit the file is in. ``material_tags`` may also be ``"step_names"``,
    ``"step_instances"`` or ``"step_materials"``, to tag each solid with the name
    of its product, of the assembly instance that places it, or of the material
    the file gives it. A :class:`SolidConfig` names a solid by its product. With
    neither, each solid is tagged with its product's name.
    """
    if length_unit not in _UNITS:
        raise ValueError(f"length_unit must be one of {sorted(_UNITS)}, got {length_unit!r}")
    if not isinstance(step, (bytes, bytearray)):
        with open(os.fspath(step), "rb") as f:
            step = f.read()
    return _mesh_step(
        bytes(step), None, by_name=True, unit_mm=_UNITS[length_unit], unit=length_unit,
        contact_tolerance=contact_tolerance, material_tags=material_tags, tolerance=tolerance,
        angular_tolerance=angular_tolerance, tet_volumes=tet_volumes,
        target_edge_length=target_edge_length, imprint=imprint, solid_config=solid_config,
        check=check, imprint_threads=imprint_threads, mesh_threads=mesh_threads,
        max_interior_points=max_interior_points, max_edge_to_thickness=max_edge_to_thickness,
    )


def mesh_assembly(
    assembly,
    material_tags: list[str] | None = None,
    tolerance: float = _DEFAULT_TOLERANCE,
    angular_tolerance: float = _DEFAULT_ANGULAR_TOLERANCE,
    tet_volumes: list[str] | None = None,
    target_edge_length: float | None = None,
    imprint="partial",
    solid_config: list[SolidConfig] | None = None,
    check: bool = True,
    *,
    imprint_threads="all",
    mesh_threads="all",
    max_interior_points: int = _MAX_INTERIOR_POINTS,
    max_edge_to_thickness: float | None = None,
    contact_tolerance: float | None = None,
) -> dict:
    """Mesh a CadQuery assembly into a watertight surface for DAGMC.

    CadQuery writes the assembly as STEP text, which is then read, imprinted
    and meshed without it. A face whose facets fold against the CAD is meshed
    again at half its tolerances, up to four times, as is a solid whose surface
    crosses itself, up to twice, and the vertices of curved faces are moved, by
    no more than the tolerance, so that every solid keeps its CAD volume.

    Parameters
    ----------
    assembly : cadquery.Assembly
        The assembly to mesh, drawn in cm.
    material_tags : list[str] or None
        One DAGMC material tag per solid, in order. Not needed with
        ``solid_config``.
    tolerance, angular_tolerance : float
        Chordal (cm) and angular (radians) deflection of the surface mesh.
    tet_volumes : list[str] or None
        Material tags of the solids to fill with tetrahedra.
    target_edge_length : float or None
        Edge length of those tetrahedra.
    imprint : {"partial", "full", None, False}
        ``"partial"`` makes solids share the faces where they touch, ``"full"``
        only the faces that coincide whole. ``None`` imprints as ``"partial"``
        does and refuses solids that overlap. ``False`` does not imprint: each
        solid has a surface of its own, for transport that tracks solids
        separately, and solids that overlap are meshed as they are.
    solid_config : list[SolidConfig] or None
        Settings per solid, in place of the five above.
    check : bool
        Compare the mesh with the CAD and print what is wrong with it. A surface
        that still crosses itself raises :class:`MeshFidelityError`, unless
        ``imprint`` is ``False``. Solids that overlap raise
        :class:`OverlappingSolidsError` whatever ``check`` is, unless ``imprint``
        is ``False``.
    imprint_threads, mesh_threads : int or "all", keyword-only
        Threads for the imprint and for the meshing. Pyodide has one thread,
        whatever these are.
    contact_tolerance : float or None, keyword-only
        With ``imprint=False``, the distance within which solids count as
        touching. None takes twice the largest deflection.
    max_interior_points : int, keyword-only
        The most interior points a solid's tet mesh may be estimated to need.
    max_edge_to_thickness : float or None, keyword-only
        Shorter tetrahedra in thin walls: no edge longer than about this many
        times the thickness of the wall it is on, down to a tenth of
        ``target_edge_length``. Tetrahedra much longer than their wall is thick
        are flat; at 4, few or none are. It takes more of them, about 16 times as
        many where it makes edges 4 times shorter. A solid that cannot be meshed
        so is meshed without, with a warning. None leaves every edge at
        ``target_edge_length``.

    Returns
    -------
    dict
        ``vertices``, ``triangles_by_solid_by_face`` (a shared face's triangles
        are under its first solid, its entry under the other is empty),
        ``material_tags``, ``face_sense`` (for each face, ``[solid, reversed]``
        for each solid it bounds), ``imprinted``, ``overlaps`` (a
        :class:`CadOverlap` for each pair of solids that share material, which
        only a mesh made with ``imprint=False`` can have), ``contact_tolerance`` and
        ``separated`` (for a mesh made so, the distance within which solids count
        as touching, and the pairs of 1-based solid ids that are closer than that
        but do not touch in the CAD) and, for solids filled with tetrahedra,
        ``tet_data``.
    """
    step, names = step_of_assembly(assembly)
    return _mesh_step(
        step, names, contact_tolerance=contact_tolerance, material_tags=material_tags,
        tolerance=tolerance,
        angular_tolerance=angular_tolerance, tet_volumes=tet_volumes,
        target_edge_length=target_edge_length, imprint=imprint, solid_config=solid_config,
        check=check, imprint_threads=imprint_threads, mesh_threads=mesh_threads,
        max_interior_points=max_interior_points, max_edge_to_thickness=max_edge_to_thickness,
    )


def mesh_shape(
    shape,
    material_tag: str,
    tolerance: float = _DEFAULT_TOLERANCE,
    angular_tolerance: float = _DEFAULT_ANGULAR_TOLERANCE,
) -> dict:
    """Mesh one CadQuery solid. Returns what :func:`mesh_assembly` does."""
    model = CadModel(step_of_shape(shape), None)
    if len(model.names) != 1:
        raise ValueError(
            f"mesh_shape takes one solid, got {len(model.names)}: use mesh_assembly"
        )
    config = SolidConfig(material_tag, tolerance, angular_tolerance)
    return _mesh_model(model, [material_tag], [config], True, _MAX_INTERIOR_POINTS)


def check_cad_overlaps(assembly, *, solids=None, max_seconds=None, progress=True):
    """Find every pair of solids in a CadQuery assembly that share volume, exactly.

    Intersects each pair of solids whose bounding boxes overlap and reports the
    material they share: how much, where, and whether it is a thin layer along
    a contact surface.

    Parameters
    ----------
    assembly : cadquery.Assembly
        As given to :func:`mesh_assembly`.
    solids : list[str] or None
        Names of solids to check, against every solid. None checks every pair.
    max_seconds : float or None
        Stop starting new pairs after this long and report the rest as
        unchecked.
    progress : bool
        Print each overlap as it is found, and a progress line about once a
        minute.

    Returns
    -------
    CadOverlapReport
        ``report.clean`` is true when every pair was checked and none overlaps;
        ``print(report)`` gives the details and what to do about them.
    """
    step, names = step_of_assembly(assembly)
    return find_overlaps(CadModel(step, None), names, solids=solids,
                         max_seconds=max_seconds, progress=progress)
