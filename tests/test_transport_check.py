"""CI test: the DAGMC transport-readiness self-test runs end-to-end.

This needs OpenMC with DAGMC. In CI install it from the prebuilt wheels::

    python -m pip install --extra-index-url https://shimwell.github.io/wheels openmc

The check is deliberately zero-config: it ships its own tiny neutron
cross-section library (data/neutron/He4.h5 via data/cross_sections.xml), so
no OPENMC_CROSS_SECTIONS / external nuclear data is required here.
"""
import pytest

openmc = pytest.importorskip("openmc")  # skip the module if OpenMC is absent


def _mesh_h5m(tmp_path, model="Cuboid"):
    import model_benchmark_zoo as zoo
    from transport_mesher.cad import mesh_assembly
    from cad_to_dagmc import vertices_to_h5m

    r = mesh_assembly(getattr(zoo, model)().cadquery_assembly(),
                      material_tags=["mat_0"], check=False)
    h5m = str(tmp_path / f"{model}.h5m")
    vertices_to_h5m(
        vertices=r["vertices"],
        triangles_by_solid_by_face=r["triangles_by_solid_by_face"],
        material_tags=["mat_0"],
        h5m_filename=h5m,
    )
    return h5m, r


def test_transport_check_runs_zero_config(tmp_path):
    """check_transport_readiness runs with the bundled library and reports a
    valid result on a clean watertight mesh."""
    from transport_mesher.transport_check import check_transport_readiness

    h5m, _ = _mesh_h5m(tmp_path, "Cuboid")
    report = check_transport_readiness(h5m, total_number_of_particles=20000)

    # Structure of the report
    for key in ("ready", "lost", "particles", "lost_fraction", "lost_positions"):
        assert key in report, f"missing key {key}"
    assert report["particles"] == 20000
    assert isinstance(report["ready"], bool)
    # A clean cuboid must be transport-ready (no lost particles).
    assert report["ready"], (
        f"clean Cuboid reported not transport-ready: lost={report['lost']}"
    )


def test_assess_mesh_no_openmc_needed(tmp_path):
    """The deterministic layer (manifold + coarseness) needs no OpenMC."""
    from transport_mesher.transport_check import assess_mesh
    _, r = _mesh_h5m(tmp_path, "Cuboid")
    a = assess_mesh(r["vertices"], r["triangles_by_solid_by_face"])
    assert a["manifold"] is True
    assert a["too_coarse"] is False
    assert a["warnings"] == []
