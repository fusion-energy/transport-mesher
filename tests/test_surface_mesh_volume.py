"""Surface-mesh volume vs analytical-volume regression tests.

For zoo models with a closed-form volume, mesh the surface and compute
the enclosed volume via the divergence theorem:

    V = (1/6) Σ (v0 · (v1 × v2))    summed over outward-facing triangles

The result must agree with the analytical formula within a tolerance
that scales with the surface chordal deflection. This catches:

- Non-watertight meshes (volume integral is meaningless without closure)
- Inverted normals (whole regions counted as negative volume)
- Missing or duplicated triangle strips (e.g. seam issues that hide a
  large chunk of volume or double-count it)
- meshing or welding steps that silently lose or warp geometry

The chordal deflection means the meshed surface inscribes inside the
true curved surface, so meshed volume is always *slightly less* than
analytical for curved primitives. Tolerance of 3% is loose enough that
default tolerances don't fail, tight enough to catch real bugs.
"""

import math

import pytest

from transport_mesher import surface_enclosed_volume
from transport_mesher.cad import mesh_assembly


def _mesh_volume(verts, tris):
    """Closed-surface volume via the divergence theorem (Rust core)."""
    return surface_enclosed_volume(verts, tris)


def _all_tris(result):
    out = []
    for sid in result["triangles_by_solid_by_face"]:
        for ft in result["triangles_by_solid_by_face"][sid].values():
            out.extend(ft)
    return out


# (class_name, factory_kwargs, analytical_volume).
# Tolerance is fixed at 3% for all, looser than typical chord-deflection
# error (~1%) but tight enough to catch genuine bugs.
_VOLUME_CASES = [
    ("Cuboid", {}, 10**3),  # width=10 cube
    ("Cylinder", {}, math.pi * 1**2 * 20),  # r=1, h=20
    ("Sphere", {}, (4 / 3) * math.pi * 10**3),  # r=10
    ("Hemisphere", {}, (2 / 3) * math.pi * 10**3),  # r=10
    ("Cone", {}, (1 / 3) * math.pi * 5**2 * 10),  # r=5, h=10
    (
        "Pipe",
        {},
        math.pi * (5**2 - 4**2) * 20,  # outer^2 - inner^2 hollow
    ),
    (
        "Capsule",
        {},
        math.pi * 5**2 * 10 + (4 / 3) * math.pi * 5**3,  # cyl + sphere caps
    ),
    ("ThinPlate", {}, 10 * 10 * 0.5),
    ("EllipticCylinder", {}, math.pi * 8 * 5 * 15),
    (
        "TruncatedCone",
        {},
        (1 / 3) * math.pi * 10 * (5**2 + 5 * 2 + 2**2),  # frustum
    ),
    ("Pyramid", {}, (1 / 3) * 10**2 * 10),  # square base 10, h=10
    ("Wedge", {}, 0.5 * 3 * 10 * 10),  # triangular prism
    (
        "ThinWalledCylinder",
        {},
        math.pi * (5**2 - 4.8**2) * 20,  # outer 5, wall 0.2 → inner 4.8
    ),
    (
        "ThinWalledSphere",
        {},
        (4 / 3) * math.pi * (5**3 - 4.5**3),  # spherical shell
    ),
]




@pytest.mark.parametrize(
    "class_name,kwargs,expected_volume",
    _VOLUME_CASES,
    ids=[c[0] for c in _VOLUME_CASES],
)
def test_surface_mesh_volume_matches_analytical(class_name, kwargs, expected_volume):
    """Surface-meshed volume must agree with the closed-form formula."""
    import model_benchmark_zoo as zoo


    obj = getattr(zoo, class_name)(**kwargs) if kwargs else getattr(zoo, class_name)()
    result = mesh_assembly(obj.cadquery_assembly(), material_tags=["mat_0"])
    tris = _all_tris(result)
    assert tris, f"{class_name}: no triangles produced"

    measured = _mesh_volume(result["vertices"], tris)
    rel_err = abs(measured - expected_volume) / expected_volume

    assert rel_err < 0.03, (
        f"{class_name}: volume {measured:.3f} vs analytical "
        f"{expected_volume:.3f} (rel err {rel_err*100:.2f}%, limit 3%)"
    )
