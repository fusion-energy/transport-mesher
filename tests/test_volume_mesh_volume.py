"""Volume-mesh tet-sum vs analytical-volume regression tests.

The volume-mesh analogue of ``test_surface_mesh_volume.py``. For zoo models
with a closed-form volume, build a combined surface+volume mesh and sum the
signed volumes of every tetrahedron:

    V = Σ |(b-a) · ((c-a) × (d-a))| / 6    over all tets (a,b,c,d)

The result must agree with the analytical formula within a tolerance. Where
the surface test checks the *boundary* triangulation (via the divergence
theorem), this checks that the *interior* tetrahedralisation actually fills
the solid. It catches:

- Tet meshes that under-fill the solid (hanging nodes / unmeshed pockets in
  thin or non-convex regions): the summed tet volume comes up short.
- Non-conforming tets that overlap / spill past the surface: the sum
  overshoots.
- Tet/surface decoupling regressions that change the meshed region.

Needs no OpenMC: pure meshing + arithmetic, like the surface volume test.

The chordal deflection means the tet mesh inscribes the true curved surface,
so for clean curved primitives the tet sum is *slightly less* than analytical
(<1%). Tolerance of 3% matches the surface test: loose enough that default
meshing passes, tight enough to catch genuine fill bugs.
"""

import math

import numpy as np
import pytest

from transport_mesher import tet_mesh_volume
from transport_mesher.cad import mesh_assembly


def _tet_volume_sum(verts, tets):
    """Total volume of a tetrahedral mesh (sum of |det|/6 per tet, Rust core)."""
    return tet_mesh_volume(np.asarray(verts, float).tolist(), np.asarray(tets).tolist())


# (class_name, target_edge_length, analytical_volume). The analytical
# expressions mirror test_surface_mesh_volume.py; the edge lengths are the
# resolutions the values below were observed at.
_VOLUME_CASES = [
    ("Cuboid", 1.25, 10**3),  # width=10 cube
    ("Cylinder", 2.5, math.pi * 1**2 * 20),  # r=1, h=20
    ("Sphere", 2.5, (4 / 3) * math.pi * 10**3),  # r=10
    ("Hemisphere", 2.5, (2 / 3) * math.pi * 10**3),  # r=10
    ("Cone", 1.25, (1 / 3) * math.pi * 5**2 * 10),  # r=5, h=10
    ("Pipe", 2.5, math.pi * (5**2 - 4**2) * 20),  # hollow cylinder
    ("Capsule", 2.5, math.pi * 5**2 * 10 + (4 / 3) * math.pi * 5**3),  # cyl + caps
    ("ThinPlate", 1.25, 10 * 10 * 0.5),
    ("TruncatedCone", 1.25, (1 / 3) * math.pi * 10 * (5**2 + 5 * 2 + 2**2)),  # frustum
    ("Pyramid", 1.25, (1 / 3) * 10**2 * 10),  # square base 10, h=10
    ("Wedge", 1.25, 0.5 * 3 * 10 * 10),  # triangular prism
    ("ThinWalledCylinder", 2.5, math.pi * (5**2 - 4.8**2) * 20),  # wall 0.2
    ("ThinWalledSphere", 1.25, (4 / 3) * math.pi * (5**3 - 4.5**3)),  # shell
]




@pytest.mark.parametrize(
    "class_name,target,expected_volume",
    _VOLUME_CASES,
    ids=[c[0] for c in _VOLUME_CASES],
)
def test_tet_volume_sum_matches_analytical(class_name, target, expected_volume):
    """Summed tetrahedron volume must agree with the closed-form formula."""
    import model_benchmark_zoo as zoo


    result = mesh_assembly(
        getattr(zoo, class_name)().cadquery_assembly(),
        material_tags=["mat_0"],
        tet_volumes=["mat_0"],
        target_edge_length=target,
        check=False,
    )
    assert "tet_data" in result, f"{class_name}: no tet data produced"
    td = result["tet_data"][1]

    measured = _tet_volume_sum(td["vertices"], td["tetrahedra"])
    rel_err = abs(measured - expected_volume) / expected_volume

    assert rel_err < 0.03, (
        f"{class_name}: tet-sum volume {measured:.3f} vs analytical "
        f"{expected_volume:.3f} (rel err {rel_err*100:.2f}%, limit 3%): "
        f"the volume mesh does not fill the analytical solid"
    )
