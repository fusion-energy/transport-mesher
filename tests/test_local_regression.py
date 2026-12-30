"""Local-only full-coverage regression sweep: NOT run in CI.

Meshes every model-benchmark-zoo solid, every GEOUNED public test CAD,
and any models of your own, and checks each
against an encoded BASELINE so it flags *regressions* rather than
pre-existing, tracked issues. Run it before and after a change to be
sure nothing broke.

Why local-only: it needs the GEOUNED clone and any CAD of your own on disk,
takes 15+ minutes, and is far too heavy for CI. CI runs the fast
deterministic suites; this is the belt-and-braces sweep.

Run it (the whole module is skipped unless TRANSPORT_MESHER_LOCAL is set):

    # Watertightness of every zoo + GEOUNED model (~15 min):
    TRANSPORT_MESHER_LOCAL=1 pytest tests/test_local_regression.py -v

    # Add transport (lost-particle) checks vs baseline (slower):
    TRANSPORT_MESHER_LOCAL=1 TRANSPORT_MESHER_LOCAL_TRANSPORT=1 \
        pytest tests/test_local_regression.py -v

Configuration (all optional, sensible defaults):
    TRANSPORT_MESHER_GEOUNED_DIR
        GEOUNED inputSTEP dir (default ~/GEOUNED/testing/inputSTEP)
    TRANSPORT_MESHER_DRIVERS
        ';'-separated name:path pairs of scripts for models of your own.
        Each is run with "drive", then "assemble", and has to print
        "TRANSPORT lost=0"

Any data that is not present is SKIPPED, never failed, so a checkout
with only the zoo installed still runs the zoo tier cleanly.
"""
import glob
import os
import subprocess
import sys
from collections import defaultdict

import pytest


def _env(name, default=None):
    """This file's developer-machine settings, ``TRANSPORT_MESHER_<name>``."""
    return os.environ.get("TRANSPORT_MESHER_" + name, default)


pytestmark = pytest.mark.skipif(
    not _env("LOCAL"),
    reason=(
        "local-only sweep; set TRANSPORT_MESHER_LOCAL=1 to run "
        "(see module docstring)"
    ),
)

_RUN_TRANSPORT = bool(_env("LOCAL_TRANSPORT"))
_GEOUNED_DIR = os.path.expanduser(
    _env("GEOUNED_DIR", "~/GEOUNED/testing/inputSTEP")
)


# --------------------------------------------------------------------------
# Shared mesh + assertion helpers
# --------------------------------------------------------------------------
def _open_and_nonmanifold(triangles_by_solid_by_face):
    """(open_edges, nonmanifold_edges) summed over every solid.

    Blanking-aware: shared faces are stored on one owning solid and
    blanked ([]) on the others, so each face id is resolved globally
    before a solid's edge census is taken (matching the h5m surface
    senses). A watertight assembly has 0 of both.
    """
    by_fid = {}
    for faces in triangles_by_solid_by_face.values():
        for fid, tris in faces.items():
            if tris:
                by_fid[fid] = tris
    n_open = n_over = 0
    for faces in triangles_by_solid_by_face.values():
        ec = defaultdict(int)
        for fid in faces:
            for t in by_fid.get(fid, []):
                for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                    ec[(min(a, b), max(a, b))] += 1
        n_open += sum(1 for c in ec.values() if c == 1)
        n_over += sum(1 for c in ec.values() if c > 2)
    return n_open, n_over


def _mesh_step_solids(step_path):
    """Import a STEP file, explode to individual named solids, mesh.

    Mirrors the GEOUNED sweep harness: assembly -> per-child solids,
    scale-relative chordal tolerance, angular 0.1, imprint.
    """
    import cadquery as cq

    from transport_mesher.cad import SolidConfig, mesh_assembly

    names = []
    sub = cq.Assembly()

    def _add(shape):
        solids = shape.Solids() if hasattr(shape, "Solids") else shape.solids().vals()
        for s in solids:
            n = f"s{len(names)}"
            sub.add(s, name=n)
            names.append(n)

    try:
        asm = cq.Assembly().importStep(step_path)
        for _nm, ch in asm.objects.items():
            obj = ch.obj if hasattr(ch, "obj") else ch
            if obj is not None:
                _add(obj)
    except ValueError:
        for s in cq.importers.importStep(step_path).solids().vals():
            n = f"s{len(names)}"
            sub.add(s, name=n)
            names.append(n)

    bb = sub.toCompound().BoundingBox()
    diag = (bb.xlen**2 + bb.ylen**2 + bb.zlen**2) ** 0.5
    tol = max(diag / 2000.0, 1e-6)
    r = mesh_assembly(
        sub,
        solid_config=[SolidConfig(n, tolerance=tol, angular_tolerance=0.1) for n in names],
        imprint="partial",
        check=False,
    )
    return r, names


def _transport_lost(result, names, tmp_path):
    """Write h5m, run a box-source DAGMC transport, return lost count."""
    from cad_to_dagmc import vertices_to_h5m

    h5m = str(tmp_path / "m.h5m")
    tags = [f"m{i}" for i in range(len(names))]
    vertices_to_h5m(
        vertices=result["vertices"],
        triangles_by_solid_by_face=result["triangles_by_solid_by_face"],
        material_tags=tags,
        h5m_filename=h5m,
    )
    from transport_mesher.transport_check import check_transport_readiness

    return check_transport_readiness(h5m, total_number_of_particles=50000)["lost"]


# --------------------------------------------------------------------------
# Tier 1: model-benchmark-zoo (always available): watertightness
# --------------------------------------------------------------------------
def _zoo_models():
    import inspect

    import model_benchmark_zoo as zoo

    return sorted(
        n for n, c in vars(zoo).items()
        if inspect.isclass(c) and hasattr(c, "cadquery_assembly")
    )


@pytest.mark.local
@pytest.mark.parametrize("model", _zoo_models())
def test_zoo_watertight(model):
    import model_benchmark_zoo as zoo

    from transport_mesher.cad import mesh_assembly


    asm = getattr(zoo, model)().cadquery_assembly()
    count = 0
    for _nm, ch in asm.objects.items():
        obj = ch.obj if hasattr(ch, "obj") else ch
        if obj is None:
            continue
        count += len(obj.Solids() if hasattr(obj, "Solids") else obj.solids().vals())
    r = mesh_assembly(asm, material_tags=[f"m{i}" for i in range(max(count, 1))],
                      check=False)
    n_open, n_over = _open_and_nonmanifold(r["triangles_by_solid_by_face"])
    assert (n_open, n_over) == (0, 0), f"{model}: {n_open} open, {n_over} non-manifold"


# --------------------------------------------------------------------------
# Tier 2: GEOUNED public test CADs: watertightness + transport baseline
# --------------------------------------------------------------------------
# Baselines: known outcomes on the current code. The sweep asserts
# current <= baseline, so it catches *regressions* while tolerating the
# known, pre-existing issues.
#   value: int      -> max tolerated lost particles (transport tier)
#   value: "overlap"-> must raise OverlappingSolidsError
_GEOUNED_BASELINE = {
    "Misc/rails.stp": "overlap",      # overlapping solids
    "large/SCDR.stp": 36,             # 3 non-watertight volumes
}
# Files whose watertightness regressed-but-tracked (allow N open edges).
_GEOUNED_WATERTIGHT_BUDGET = {
    "FWTBM1.step": 0,
    "large/SCDR.stp": 400,            # 3 bad volumes, ~340 open
    "Misc/RJ24.stp": 14,              # self-touching UV boundary → skipped CDT constraint
    "large/Triangle.stp": 122,        # degenerate dirty-CAD faces → skipped constraints
}


def _geouned_files():
    if not os.path.isdir(_GEOUNED_DIR):
        return []
    fs = []
    for ext in ("*.stp", "*.step"):
        fs += glob.glob(f"{_GEOUNED_DIR}/**/{ext}", recursive=True)
    return sorted(os.path.relpath(f, _GEOUNED_DIR) for f in fs)


@pytest.mark.local
@pytest.mark.parametrize("rel", _geouned_files() or [pytest.param("", marks=pytest.mark.skip(reason="GEOUNED clone not found"))])
def test_geouned(rel, tmp_path):
    from transport_mesher.cad import OverlappingSolidsError

    path = os.path.join(_GEOUNED_DIR, rel)
    baseline = _GEOUNED_BASELINE.get(rel)

    if baseline == "overlap":
        with pytest.raises(OverlappingSolidsError):
            _mesh_step_solids(path)
        return

    r, names = _mesh_step_solids(path)
    n_open, n_over = _open_and_nonmanifold(r["triangles_by_solid_by_face"])
    budget = _GEOUNED_WATERTIGHT_BUDGET.get(rel, 0)
    assert n_open <= budget, f"{rel}: {n_open} open edges (budget {budget}): regression"
    assert n_over <= budget, f"{rel}: {n_over} non-manifold edges: regression"

    if _RUN_TRANSPORT:
        lost = _transport_lost(r, names, tmp_path)
        max_lost = baseline if isinstance(baseline, int) else 0
        assert lost <= max_lost, f"{rel}: lost {lost} > baseline {max_lost}: regression"


# --------------------------------------------------------------------------
# Tier 3: models of your own, each run by a driver script
# --------------------------------------------------------------------------
_DRIVERS = [tuple(d.split(":", 1)) for d in _env("DRIVERS", "").split(";") if ":" in d]


@pytest.mark.local
@pytest.mark.parametrize("name,driver", _DRIVERS)
def test_driver_transport(name, driver):
    py = sys.executable
    subprocess.run([py, driver, "drive"], check=True, timeout=14400)
    out = subprocess.run([py, driver, "assemble"], check=True, timeout=7200,
                         capture_output=True, text=True).stdout
    line = next((ln for ln in out.splitlines() if "TRANSPORT lost=" in ln), "")
    assert "lost=0" in line, f"{name}: {line or 'no TRANSPORT line'}"
