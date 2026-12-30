"""Solids that overlap in the CAD: finding them and saying so."""

import math
import time
from typing import NamedTuple


class OverlappingSolidsError(ValueError):
    """Raised when the input solids overlap in space.

    DAGMC requires every point to belong to exactly one volume, so material
    claimed by two solids is invalid regardless of how well it meshes. Meshing
    looks for solids whose finished surfaces overlap by more than their facets
    explain. :func:`check_cad_overlaps` checks every pair exactly.

    The fix is in the CAD (boolean-subtract the overlaps), not the mesher.
    """


class MeshFidelityError(ValueError):
    """Raised when a solid's surface mesh crosses itself after being meshed again finer.

    A particle in the crossing is lost or scored in the wrong solid.
    """


class CadOverlap(NamedTuple):
    """Two input solids that share material, and the shape of what they share.

    Lengths are in ``unit``. ``shared`` is a volume, ``volume_a`` and
    ``volume_b`` are the two solids' volumes, ``area`` is the surface area of the
    shared region and ``box`` its bounding box as
    ``(xmin, ymin, zmin, xmax, ymax, zmax)``. The last two tell
    a thin layer along a contact surface apart from one solid sunk into
    another. ``solids`` are their 1-based ids and ``depth`` how far one reaches
    into the other, where a mesh was made. ``str()`` gives one line describing it.
    """

    name_a: str
    name_b: str
    shared: float
    volume_a: float
    volume_b: float
    area: float = 0.0
    box: tuple = ()
    solids: tuple = ()
    depth: float = 0.0
    unit: str = "cm"

    @property
    def thickness(self):
        """Thickness of the shared region, estimated as 2 * volume / area
        (exact for a flat slab); 0 when the area is unknown."""
        return 2.0 * self.shared / self.area if self.area > 0.0 else 0.0

    @property
    def is_contact_layer(self):
        """Whether the shared region is a thin layer along a contact surface:
        two faces meant to touch, one modelled slightly into the other."""
        if not self.box or self.area <= 0.0:
            return False
        longest = max(h - l for l, h in zip(self.box[:3], self.box[3:]))
        return self.thickness < _THIN_LAYER_RATIO * longest

    def __str__(self):
        return _describe_overlap(self)


# A shared region whose thickness (estimated as 2 * volume / surface area,
# which is exact for a flat slab) is below this fraction of its longest side is
# described as a layer along a contact surface: two faces meant to touch, one
# modelled slightly into the other. Half-overlapped cubes come out at 0.25 and
# a 2% overlap of two cubes at 0.019.
_THIN_LAYER_RATIO = 0.05

# An overlap smaller than this share of the smaller solid is rounding.
_OVERLAP_REL_TOL = 1e-9


def _figure(value, digits=3):
    """``value`` to ``digits`` significant figures, written out in full rather
    than in exponent form (4,189 rather than 4.19e+03)."""
    if value == 0:
        return "0"
    if abs(value) >= 10 ** (digits - 1):
        return f"{value:,.0f}"
    return f"{value:.{digits}g}"


def _percent(part, whole):
    """``part`` as a percentage of ``whole``, with two significant figures when
    it is below 0.1% (a thin overlap of two large solids is a millionth of
    either, and "0.0%" would read as no overlap at all)."""
    pct = 100.0 * part / whole
    # Compared rounded, so that a share a hair under 0.1% prints as 0.1%.
    if float(f"{pct:.2g}") >= 0.1 or pct <= 0.0:
        return f"{pct:.1f}%"
    return f"{pct:.{1 - math.floor(math.log10(pct))}f}%"


def _describe_overlap(overlap):
    """One line naming the pair, how much they share, and where it is."""
    leaf_a = overlap.name_a.rsplit("/", 1)[-1]
    leaf_b = overlap.name_b.rsplit("/", 1)[-1]
    share = ", ".join(
        f"{_percent(overlap.shared, volume)} of {leaf!r}"
        for leaf, volume in ((leaf_a, overlap.volume_a), (leaf_b, overlap.volume_b))
        if volume
    )
    line = f"{leaf_a!r} and {leaf_b!r} overlap by {_figure(overlap.shared)} {overlap.unit}³"
    if not overlap.box:
        return f"{line} ({share})"
    lo, hi = overlap.box[:3], overlap.box[3:]
    span = " x ".join(_figure(h - l) for l, h in zip(lo, hi))
    centre = ", ".join(_figure(round((l + h) / 2, 9), 4) for l, h in zip(lo, hi))
    where = f"spanning {span} {overlap.unit} around ({centre})"
    if overlap.is_contact_layer:
        return (
            f"{line} along a contact surface ({share}): a layer about "
            f"{overlap.thickness:.2g} {overlap.unit} thick, {where}"
        )
    return f"{line} ({share}), {where}"


def _overlap_advice(overlaps):
    """What to do about ``overlaps``, for the end of a report or an error."""
    advice = (
        "DAGMC requires every point to belong to exactly one volume, so "
        "material claimed by two solids is invalid however well it meshes: "
        "imprinting either gives the shared material to one input only (making "
        "the other smaller than the CAD says) or leaves the solids overlapping "
        "in the mesh. Boolean-subtract the overlap in CAD (e.g. b = b.cut(a)) "
        "so every point belongs to exactly one solid."
    )
    if any(overlap.is_contact_layer for overlap in overlaps):
        advice += (
            " An overlap along a contact surface is two faces meant to touch, "
            "one modelled slightly into the other; moving that face back to "
            "the contact works as well as the cut."
        )
    return advice + (
        " To mesh the rest of the model meanwhile, leave one solid of each "
        "pair out."
    )


class CadOverlapReport(NamedTuple):
    """What :func:`check_cad_overlaps` found.

    ``overlaps`` lists every overlapping pair (largest first), ``failed`` the
    ``(name_a, name_b)`` pairs that could not be intersected, ``unchecked`` how many
    candidate pairs ``max_seconds`` left unchecked, and ``pairs`` how many
    candidate pairs (solids whose bounding boxes overlap) there were. ``clean``
    is true only when every pair was checked and none overlaps. ``str()`` gives
    the full report.
    """

    overlaps: list
    failed: list
    unchecked: int
    pairs: int

    @property
    def clean(self):
        return not self.overlaps and not self.failed and not self.unchecked

    def __str__(self):
        checked = self.pairs - self.unchecked - len(self.failed)
        lines = [
            f"Checked {checked} of {self.pairs} solid pair(s) whose bounding "
            f"boxes overlap."
        ]
        if self.overlaps:
            lines.append(f"{len(self.overlaps)} pair(s) overlap:")
            lines += [f"  {overlap}" for overlap in self.overlaps]
        else:
            lines.append("None of the checked pairs overlap.")
        if self.failed:
            lines.append(
                "Could not intersect "
                + ", ".join(
                    f"{a.rsplit('/', 1)[-1]!r} with {b.rsplit('/', 1)[-1]!r}"
                    for a, b in self.failed
                )
                + ", so those pairs are unchecked."
            )
        if self.unchecked:
            lines.append(
                f"{self.unchecked} pair(s) were not reached within max_seconds."
            )
        if self.overlaps:
            lines.append(_overlap_advice(self.overlaps))
        return "\n".join(lines)


def find_overlaps(model, names, *, solids=None, max_seconds=None, progress=True,
                  unit="cm"):
    """Every pair of solids of *model* that share volume, as a :class:`CadOverlapReport`.
    See :func:`transport_mesher.cad.check_cad_overlaps`. *unit* is the model's, for messages."""
    leaves = [name.rsplit("/", 1)[-1] for name in names]
    wanted = set(leaves)
    if solids is not None:
        wanted = {str(name).rsplit("/", 1)[-1] for name in solids}
        missing = sorted(wanted - set(leaves))
        if missing:
            raise ValueError(f"No solid named {', '.join(map(repr, missing))} in the assembly")
    pairs = [
        (a, b)
        for a, b in model.near_pairs()
        # Solids of one part share its name, and are one design.
        if names[a - 1] != names[b - 1]
        and (leaves[a - 1] in wanted or leaves[b - 1] in wanted)
    ]
    volumes = model.volumes() if pairs else []
    if progress:
        print(f"Checking {len(pairs)} solid pair(s) whose bounding boxes overlap...")
    overlaps, failed, unchecked = [], [], 0
    started = last_report = time.monotonic()
    for done, (a, b) in enumerate(pairs):
        now = time.monotonic()
        if max_seconds is not None and now - started > max_seconds:
            unchecked = len(pairs) - done
            break
        if progress and now - last_report > 60.0:
            print(f"  checked {done} of {len(pairs)} pairs in {(now - started) / 60:.0f} min")
            last_report = now
        name_a, name_b = names[a - 1], names[b - 1]
        try:
            region = model.shared_region(a, b)
        except ValueError:
            failed.append((name_a, name_b))
            continue
        if region is None:
            continue
        shared, area, box = region
        volume_a, volume_b = volumes[a - 1], volumes[b - 1]
        if shared > _OVERLAP_REL_TOL * min(volume_a, volume_b):
            overlaps.append(
                CadOverlap(name_a, name_b, shared, volume_a, volume_b, area, tuple(box),
                           unit=unit)
            )
            if progress:
                print(f"  found: {overlaps[-1]}")
    report = CadOverlapReport(
        sorted(overlaps, key=lambda overlap: -overlap.shared), failed, unchecked, len(pairs)
    )
    if progress:
        print(
            f"Done in {(time.monotonic() - started) / 60:.1f} min: "
            + ("no overlaps." if report.clean else
               f"{len(overlaps)} overlapping, {len(failed)} failed, {unchecked} unchecked.")
        )
    return report


def raise_for_overlaps(overlaps):
    """Raise :class:`OverlappingSolidsError` for each :class:`CadOverlap` of *overlaps*."""
    overlaps = sorted(overlaps, key=lambda overlap: -overlap.shared)
    raise OverlappingSolidsError(
        "\n".join(["Overlapping solids in the input CAD:"]
                  + [f"  {overlap}" for overlap in overlaps]
                  + [_overlap_advice(overlaps)
                     + " check_cad_overlaps(assembly) checks every pair without meshing."])
    )
