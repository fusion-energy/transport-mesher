"""Surface-mesh area vs analytical-area regression tests.

For zoo models with a closed-form surface area, mesh the surface and
sum the area of every triangle, then compare to the analytical formula.

This complements the volume regression tests in
``test_surface_mesh_volume.py``. The volume integral catches missing or
inverted regions of mesh; the area integral catches the dual class of
bugs: duplicated triangle strips, overlapping coverage, or triangles
that "jut out" past the true surface, which can keep volume roughly
correct while inflating the area.

The chordal deflection means meshed triangles inscribe inside the true
curved surface, so meshed area is always *slightly less* than analytical
for curved primitives. The tolerance of 2% is loose enough that the
default chord deflection (0.03) doesn't fail (worst observed: 0.5%),
tight enough to catch real bugs (which typically distort area by 10–100%).
"""

import math

import numpy as np
import pytest

from transport_mesher.cad import mesh_assembly


def _mesh_area(verts, tris):
    """Sum of triangle areas across the mesh."""
    v = np.asarray(verts, dtype=float)
    total = 0.0
    for t in tris:
        a, b, c = v[t[0]], v[t[1]], v[t[2]]
        total += 0.5 * float(np.linalg.norm(np.cross(b - a, c - a)))
    return total


def _all_tris(result):
    out = []
    for sid in result["triangles_by_solid_by_face"]:
        for ft in result["triangles_by_solid_by_face"][sid].values():
            out.extend(ft)
    return out


# (class_name, factory_kwargs, analytical_area).
# Tolerance is fixed at 2%: empirically every case is <0.5% error
# at default chord deflection (0.03). 2% leaves headroom for chord
# tightening (which would only reduce error) while catching the kind
# of bug that doubles or halves an area.
_AREA_CASES = [
    ("Cuboid", {}, 6 * 10**2),  # cube width=10
    (
        "Cylinder",
        {},
        # r=1, h=20: 2 caps + lateral
        2 * math.pi * 1**2 + 2 * math.pi * 1 * 20,
    ),
    ("Sphere", {}, 4 * math.pi * 10**2),  # r=10
    (
        "Hemisphere",
        {},
        # r=10: dome + flat disk
        2 * math.pi * 10**2 + math.pi * 10**2,
    ),
    (
        "Cone",
        {},
        # r=5, h=10: base disk + lateral cone
        math.pi * 5**2 + math.pi * 5 * math.sqrt(5**2 + 10**2),
    ),
    (
        "Pipe",
        {},
        # outer=5, inner=4, h=20: outer + inner cyl + 2 annular caps
        2 * math.pi * 5 * 20
        + 2 * math.pi * 4 * 20
        + 2 * math.pi * (5**2 - 4**2),
    ),
    (
        "Capsule",
        {},
        # r=5, cyl_h=10: lateral cyl + full sphere
        2 * math.pi * 5 * 10 + 4 * math.pi * 5**2,
    ),
    (
        "ThinPlate",
        {},
        # 10 x 10 x 0.5: 2 large faces + 4 thin sides
        2 * 10 * 10 + 4 * 10 * 0.5,
    ),
    (
        "TruncatedCone",
        {},
        # bottom=5, top=2, h=10: 2 disks + frustum lateral
        math.pi * 5**2 + math.pi * 2**2
        + math.pi * (5 + 2) * math.sqrt(10**2 + (5 - 2) ** 2),
    ),
    (
        "Pyramid",
        {},
        # square base 10, h=10: base + 4 triangular faces
        10**2 + 4 * 0.5 * 10 * math.sqrt(5**2 + 10**2),
    ),
    (
        "Wedge",
        {},
        # right-triangular prism: legs 3 and 10, depth 10
        # 2 triangle ends + 3 rectangular sides (incl. hypotenuse)
        2 * 0.5 * 3 * 10
        + 3 * 10  # 3-wide face × 10 depth
        + 10 * 10  # 10-tall face × 10 depth
        + math.sqrt(3**2 + 10**2) * 10,  # hypotenuse × 10 depth
    ),
    (
        "ThinWalledCylinder",
        {},
        # outer=5, wall=0.2 → inner=4.8, h=20
        2 * math.pi * 5 * 20  # outer lateral
        + 2 * math.pi * 4.8 * 20  # inner lateral
        + 2 * math.pi * (5**2 - 4.8**2),  # 2 annular caps
    ),
    (
        "ThinWalledSphere",
        {},
        # outer=5, inner=4.5: two spherical shells
        4 * math.pi * 5**2 + 4 * math.pi * 4.5**2,
    ),
]




# None is the default tolerances. The coarse settings are there because a bug
# that only shows when the angular tolerance binds went unseen at the default:
# the Cone at 0.5 / 0.2 came back folded with 19.5% too much area.
_SETTINGS = [None, (0.5, 0.2), (0.25, 0.2), (0.1, 0.2)]


@pytest.mark.parametrize("settings", _SETTINGS,
                         ids=lambda s: "default" if s is None else f"{s[0]}-{s[1]}")
@pytest.mark.parametrize(
    "class_name,kwargs,expected_area",
    _AREA_CASES,
    ids=[c[0] for c in _AREA_CASES],
)
def test_surface_mesh_area_matches_analytical(class_name, kwargs, expected_area,
                                              settings):
    """Surface-meshed area must agree with the closed-form formula."""
    import model_benchmark_zoo as zoo


    obj = getattr(zoo, class_name)(**kwargs) if kwargs else getattr(zoo, class_name)()
    tolerances = ({} if settings is None
                  else {"tolerance": settings[0], "angular_tolerance": settings[1]})
    result = mesh_assembly(obj.cadquery_assembly(), material_tags=["mat_0"],
                           **tolerances)
    tris = _all_tris(result)
    assert tris, f"{class_name}: no triangles produced"

    measured = _mesh_area(result["vertices"], tris)
    rel_err = abs(measured - expected_area) / expected_area

    assert rel_err < 0.02, (
        f"{class_name}: area {measured:.3f} vs analytical "
        f"{expected_area:.3f} (rel err {rel_err*100:.2f}%, limit 2%)"
    )
