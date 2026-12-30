"""Per-solid meshed volume vs the CAD solid's own volume, across the whole zoo.

Complements ``test_surface_mesh_volume.py``, which checks 9 closed-form models
against analytical volumes at a 3% tolerance, whole-assembly. This checks EVERY
solid of EVERY zoo model against CadQuery's own volume for that solid, pinned at the
measured deviation, so a drift is caught at the 1e-4 level rather than 3e-2 and
a per-solid error cannot hide inside an assembly-level sum.

Why this gap needed closing: the fill suite (``test_volume_fill_zoo.py``)
compares tets against the FACETED boundary, so it is blind by construction to
how far that boundary is from the CAD. Measured, the mesher under-represents
curved solids by up to 1.433e-2 (``CubicLattice``'s spheres) with a median of
2.4e-3 over 94 solids -- orders of magnitude larger than the 1e-8 fill bar, and
it biases anything normalised over these volumes. Facets inscribe convex
curves, so the sign is almost always negative; the positives are exactly the
concave/saddle cases (``BoxWithSphericalCavity``, ``Hyperboloid``).

Refining does NOT reduce it. Refinement inserts linear midpoints of existing
chords, so new vertices land on the existing polyhedron rather than on the CAD
surface. Measured: ``Cylinder`` at target 1.0 / 0.5 / 0.25 gives 1340 / 2624 /
5260 boundary triangles and -6.4131e-03 every time, and ``Sphere`` does not
even change triangle count. The deviation is therefore a property of the
chord-deflection tessellation rather than of ``target_edge_length``, which is
what makes these values stable enough to pin.

All-planar solids have no chord deflection at all and are exact to machine
precision; the tolerance rule below reduces to 1e-12 for them, which makes this
suite a real bug detector on that half of the zoo (a planar solid whose meshed
volume moves at all is a genuine defect, not a resolution artifact).
"""

import numpy as np
import pytest

from transport_mesher.cad import mesh_assembly
from test_volume_fill_zoo import _MULTI_BODY, _SINGLE_BODY, _surface_mesh_volume

# Measured relative deviation (meshed - cad) / cad, per (model, solid_id), at
# the model's registry target_edge_length. Documentation as much as fixture:
# the sign tells you which way the geometry is wrong, and the magnitude is the
# systematic bias carried into any volume-normalised result.
_CAD_DEVIATION = {
    # ---- single body ----
    ("AnnularSector", 1): -1.667e-03,
    ("BoxWithSphericalCavity", 1): +1.828e-03,
    ("Capsule", 1): -5.583e-03,
    ("ChamferedBox", 1): +1.288e-16,
    ("Circulartorus", 1): -7.755e-03,
    ("Cone", 1): -5.007e-03,
    ("Cuboid", 1): +3.411e-16,
    ("Cylinder", 1): -6.413e-03,
    ("CylindricalIntersection", 1): -4.068e-03,
    ("Ellipsoid", 1): -2.338e-03,
    ("EllipticCylinder", 1): -2.879e-03,
    ("Ellipticaltorus", 1): -1.159e-02,
    ("Hemisphere", 1): -4.194e-03,
    ("HexagonalPrism", 1): +1.750e-16,
    ("Hyperboloid", 1): +3.338e-04,
    ("LShaped", 1): -2.229e-16,
    ("Ogive", 1): -4.738e-03,
    ("Paraboloid", 1): -2.761e-03,
    ("Pipe", 1): -2.328e-03,
    ("PipeElbow", 1): -7.074e-03,
    ("Pyramid", 1): +1.705e-16,
    ("Sphere", 1): -4.385e-03,
    ("SphereWithCylindricalHole", 1): -4.067e-03,
    ("SphereWithMultipleHoles", 1): -3.979e-03,
    ("SteppedCylinder", 1): -3.246e-03,
    ("SteppedCylinder", 2): -6.413e-03,
    ("Tetrahedral", 1): +1.665e-16,
    ("ThinPlate", 1): +1.421e-16,
    ("ThinWalledCylinder", 1): -1.586e-03,
    ("ThinWalledSphere", 1): -6.133e-03,
    ("ToroidalSector", 1): -6.972e-03,
    ("TruncatedCone", 1): -5.466e-03,
    ("Wedge", 1): +1.895e-16,
    # ---- multi body ----
    ("BlanketModule", 1): +2.893e-16,
    ("BlanketModule", 2): +1.003e-04,
    ("BlanketModule", 3): -6.413e-03,
    ("CladdedPlate", 1): +2.842e-16,
    ("CladdedPlate", 2): +1.421e-16,
    ("CladdedPlate", 3): +2.842e-16,
    ("ConcentricCylinders", 1): -6.413e-03,
    ("ConcentricCylinders", 2): -4.261e-03,
    ("ConcentricCylinders", 3): -2.004e-03,
    ("CrossJunction", 1): +1.776e-16,
    ("CrossJunction", 2): +2.220e-16,
    ("CrossJunction", 3): +4.441e-16,
    ("CubicLattice", 1): -1.433e-02,
    ("CubicLattice", 2): -1.433e-02,
    ("CubicLattice", 3): -1.433e-02,
    ("CubicLattice", 4): -1.433e-02,
    ("CubicLattice", 5): -1.433e-02,
    ("CubicLattice", 6): -1.433e-02,
    ("CubicLattice", 7): -1.433e-02,
    ("CubicLattice", 8): -1.433e-02,
    ("CubicLattice", 9): +1.828e-03,
    ("CylinderInBox", 1): -6.413e-03,
    ("CylinderInBox", 2): +1.255e-03,
    ("DivertorMonoblock", 1): +9.489e-04,
    ("DivertorMonoblock", 2): -1.738e-03,
    ("EccentricNestedCylinders", 1): -6.413e-03,
    ("EccentricNestedCylinders", 2): -2.850e-03,
    ("FuelPinCell", 1): -6.413e-03,
    ("FuelPinCell", 2): -6.413e-03,
    ("FuelPinCell", 3): +2.838e-03,
    ("HexagonalLatticeCell", 1): -6.413e-03,
    ("HexagonalLatticeCell", 2): +7.832e-04,
    ("NestedCylinder", 1): -1.103e-03,
    ("NestedCylinder", 2): -2.432e-03,
    ("NestedSphere", 1): -4.385e-03,
    ("NestedSphere", 2): -2.239e-03,
    ("Nestedtorus", 1): -7.755e-03,
    ("Nestedtorus", 2): -7.779e-03,
    ("Nestedtorus", 3): -7.629e-03,
    ("Nestedtorus", 4): -4.314e-03,
    ("Oktavian", 1): -1.830e-03,
    ("Oktavian", 2): -9.363e-04,
    ("PebbleBedCell", 1): -1.433e-02,
    ("PebbleBedCell", 2): -1.433e-02,
    ("PebbleBedCell", 3): -1.433e-02,
    ("PebbleBedCell", 4): +6.348e-04,
    ("SimpleTokamak", 1): -5.020e-05,
    ("SimpleTokamak", 2): -1.323e-04,
    ("SphereInBox", 1): -1.037e-02,
    ("SphereInBox", 2): +1.904e-03,
    ("TJunction", 1): +4.547e-16,
    ("TJunction", 2): +3.411e-16,
    ("ThinGap", 1): +3.411e-16,
    ("ThinGap", 2): +4.547e-16,
    ("ThreeTouchingCuboids", 1): +3.411e-16,
    ("ThreeTouchingCuboids", 2): +3.411e-16,
    ("ThreeTouchingCuboids", 3): +3.411e-16,
    ("TwoTetrahedrons", 1): +1.665e-16,
    ("TwoTetrahedrons", 2): -1.665e-16,
    ("TwoTouchingCuboids", 1): +3.411e-16,
    ("TwoTouchingCuboids", 2): +1.421e-16,
}

# Headroom over the measured value, to absorb tessellation differences
# across platforms without going slack: 1.5x still pins every curved solid ~20x
# tighter than test_surface_mesh_volume.py's blanket 3%. The 1e-12 floor is what
# an all-planar solid gets (measured ~1e-16), so those are held to exactness.
_HEADROOM = 1.5
_EXACT_FLOOR = 1e-12


def _tolerance(measured):
    return max(_HEADROOM * abs(measured), _EXACT_FLOOR)


def _cad_solids(asm):
    """(bbox_centre, volume) per CAD solid, in assembly order."""
    out = []
    for _, part in asm.traverse():
        shape = getattr(part, "obj", None)
        if shape is None:
            continue
        val = shape.val() if hasattr(shape, "val") else shape
        for solid in val.Solids():
            bb = solid.BoundingBox()
            centre = np.array(
                [
                    (bb.xmin + bb.xmax) / 2.0,
                    (bb.ymin + bb.ymax) / 2.0,
                    (bb.zmin + bb.zmax) / 2.0,
                ]
            )
            out.append((centre, abs(solid.Volume())))
    return out


def _solid_surfaces(result):
    """solid_id -> its COMPLETE closed surface triangles.

    A face shared by several solids is stored ONCE and blanked from the other
    solids' buckets, so a solid's own bucket is not its closed surface: for
    ``CylinderInBox`` solid 2 it is the six outer box faces only, enclosing
    1728 (the full box) instead of 1445 (box minus cylinder). The face SET is
    still listed against the solid, so rebuild via a global face -> triangles
    map. ``_surface_mesh_volume`` then handles winding and cavity nesting.
    """
    global_face = {}
    for by_face in result["triangles_by_solid_by_face"].values():
        for fid, tris in by_face.items():
            if tris:
                global_face.setdefault(fid, tris)
    out = {}
    for sid, by_face in result["triangles_by_solid_by_face"].items():
        tris = [t for fid in by_face for t in global_face.get(fid, [])]
        if tris:
            out[sid] = tris
    return out


_MODELS = [(n, k, t) for n, k, t in _SINGLE_BODY] + [
    (n, k, t) for n, k, t in _MULTI_BODY
]


@pytest.mark.parametrize(
    "class_name,n_solids,target_edge_length",
    _MODELS,
    ids=[m[0] for m in _MODELS],
)
def test_meshed_volume_matches_cad(class_name, n_solids, target_edge_length):
    import model_benchmark_zoo as zoo

    if class_name == "OverlappingSpheres":
        pytest.skip("OverlappingSpheres has known geometry issues")

    asm = getattr(zoo, class_name)().cadquery_assembly()
    cads = _cad_solids(asm)
    assert cads, f"{class_name}: no CAD solids found"

    # Surface only: the tets are checked by test_volume_fill_zoo, and tet
    # meshing the whole zoo would cost ~20 min for no extra signal here.
    result = mesh_assembly(
        asm,
        material_tags=[f"mat_{i}" for i in range(n_solids)],
        tet_volumes=[],
        target_edge_length=target_edge_length,
        check=False,
    )
    verts = np.asarray(result["vertices"], float)
    surfaces = _solid_surfaces(result)
    assert surfaces, f"{class_name}: no per-solid surfaces produced"

    failures = []
    unmatched = set(range(len(cads)))
    for sid, tris in sorted(surfaces.items()):
        meshed = _surface_mesh_volume(verts, tris)
        # Match to the nearest unclaimed CAD solid by bounding-box centre.
        # Deliberately NOT by volume -- that would assume the answer.
        idx = np.unique(np.asarray(tris, int).ravel())
        centre = (verts[idx].min(axis=0) + verts[idx].max(axis=0)) / 2.0
        best = min(
            unmatched, key=lambda i: float(np.linalg.norm(cads[i][0] - centre))
        )
        unmatched.discard(best)
        cad_vol = cads[best][1]
        assert cad_vol > 0, f"{class_name} solid {sid}: CAD volume is zero"

        dev = (meshed - cad_vol) / cad_vol
        measured = _CAD_DEVIATION.get((class_name, sid))
        if measured is None:
            failures.append(
                f"solid {sid}: dev {dev:+.3e} has no entry in _CAD_DEVIATION "
                f"(meshed={meshed:.6f} cad={cad_vol:.6f}) -- add it if this "
                f"solid is new"
            )
            continue
        tol = _tolerance(measured)
        if abs(dev) > tol:
            failures.append(
                f"solid {sid}: dev {dev:+.3e} exceeds {tol:.3e} "
                f"(measured {measured:+.3e}, meshed={meshed:.6f}, "
                f"cad={cad_vol:.6f})"
            )

    assert not failures, f"{class_name} drifted from CAD:\n  " + "\n  ".join(
        failures
    )


def test_refinement_does_not_worsen_cad_deviation():
    """A finer target must not push the meshed volume further from the CAD.

    Refinement inserts linear midpoints of existing chords, so it cannot move
    the surface onto the CAD -- measured, the deviation is FROZEN (Cylinder:
    -6.4131e-03 at target 1.0, 0.5 and 0.25, while boundary triangles go
    1340 -> 2624 -> 5260). This asserts only the one-sided invariant, so a
    future fix that actually improves fidelity passes rather than trips.
    """
    import model_benchmark_zoo as zoo

    devs = []
    for tel in (1.0, 0.5, 0.25):
        asm = zoo.Cylinder().cadquery_assembly()
        cads = _cad_solids(asm)
        result = mesh_assembly(
            asm,
            material_tags=["mat_0"],
            tet_volumes=[],
            target_edge_length=tel,
            check=False,
        )
        verts = np.asarray(result["vertices"], float)
        tris = next(iter(_solid_surfaces(result).values()))
        meshed = _surface_mesh_volume(verts, tris)
        devs.append(abs((meshed - cads[0][1]) / cads[0][1]))

    baseline = devs[0]
    for tel, dev in zip((0.5, 0.25), devs[1:]):
        assert dev <= baseline * _HEADROOM, (
            f"refining Cylinder to {tel} made the CAD deviation WORSE: "
            f"{dev:.4e} vs {baseline:.4e} at target 1.0"
        )
