"""Tests from requirments.txt: specific acceptance criteria.

1. Cube surface mesh: exactly 12 triangles
2. Cylinder surface mesh: long thin triangles on sides
3. Two adjoined cubes, one tet-meshed:
   - All tet edges approximately equal to target_edge_length
   - Non-tet cube surface conforms at shared face
   - Non-tet cube has fewer faces than tet cube
   - Far end face of non-tet cube has minimal triangles
4. Volume fill = 100%
"""

import math
from collections import Counter

import numpy as np
import pytest

from transport_mesher.cad import mesh_assembly


def _surface_open_edges(triangles):
    edges = Counter()
    for t in triangles:
        for i in range(3):
            a, b = t[i], t[(i + 1) % 3]
            edges[(min(a, b), max(a, b))] += 1
    return sum(1 for c in edges.values() if c == 1)


def _get_all_tris(result):
    all_tris = []
    for sid in result["triangles_by_solid_by_face"]:
        for fid_tris in result["triangles_by_solid_by_face"][sid].values():
            all_tris.extend(fid_tris)
    return all_tris


def _count_tris_per_solid(result):
    counts = {}
    for sid in result["triangles_by_solid_by_face"]:
        counts[sid] = sum(
            len(t) for t in result["triangles_by_solid_by_face"][sid].values()
        )
    return counts


# ── Test 1: Cube surface mesh has exactly 12 triangles ──────────────────


class TestCubeSurfaceMinimal:
    def setup_method(self):
        from model_benchmark_zoo import Cuboid
        obj = Cuboid(width=4)
        self.result = mesh_assembly(obj.cadquery_assembly(), material_tags=["mat"])

    def test_exactly_12_triangles(self):
        counts = _count_tris_per_solid(self.result)
        assert counts[1] == 12, f"Cube should have 12 tris, got {counts[1]}"

    def test_watertight(self):
        assert _surface_open_edges(_get_all_tris(self.result)) == 0


# ── Test 2: Cylinder surface mesh has long thin triangles on sides ──────


class TestCylinderSurfaceLongThin:
    def setup_method(self):
        from model_benchmark_zoo import Cylinder
        obj = Cylinder(radius=3, height=6)
        self.result = mesh_assembly(obj.cadquery_assembly(), material_tags=["mat"])
        self.all_verts = self.result["vertices"]

    def test_watertight(self):
        assert _surface_open_edges(_get_all_tris(self.result)) == 0

    def test_side_triangles_are_long_thin(self):
        """Triangles on the cylindrical surface should be elongated (not equilateral)."""
        all_tris = _get_all_tris(self.result)
        aspect_ratios = []
        for tri in all_tris:
            v0 = np.array(self.all_verts[tri[0]])
            v1 = np.array(self.all_verts[tri[1]])
            v2 = np.array(self.all_verts[tri[2]])
            edges = [
                np.linalg.norm(v1 - v0),
                np.linalg.norm(v2 - v1),
                np.linalg.norm(v0 - v2),
            ]
            if min(edges) > 0:
                aspect_ratios.append(max(edges) / min(edges))

        # For a cylinder with tolerance-based meshing, many triangles should
        # have aspect ratio > 2 (long thin, following curvature)
        long_thin = sum(1 for r in aspect_ratios if r > 2.0)
        assert long_thin > len(aspect_ratios) * 0.3, (
            f"Expected >30% long-thin tris, got {long_thin}/{len(aspect_ratios)}"
        )


# ── Test 3: Two cubes, one tet-meshed ───────────────────────────────────


class TestTwoCubesTetMeshed:
    """Two adjacent cubes: cube A is surface-only, cube B is tet-meshed."""

    def setup_method(self):
        import cadquery as cq

        side = 2.0
        self.side = side
        self.target = 0.5
        assy = cq.Assembly()
        assy.add(
            cq.Workplane("XY").box(side, side, side).translate((0, 0, 0)),
            name="left",
        )
        assy.add(
            cq.Workplane("XY").box(side, side, side).translate((side, 0, 0)),
            name="right",
        )
        self.result = mesh_assembly(
            assy,
            material_tags=["mat_a", "mat_b"],
            tet_volumes=["mat_b"],
            target_edge_length=self.target,
        )

    def test_watertight(self):
        assert _surface_open_edges(_get_all_tris(self.result)) == 0

    def test_tet_mesh_exists(self):
        assert "tet_data" in self.result
        assert 2 in self.result["tet_data"]
        td = self.result["tet_data"][2]
        assert len(td["tetrahedra"]) > 100, f"Expected >100 tets, got {len(td['tetrahedra'])}"

    def test_tet_edges_uniform(self):
        """All tet edges should be <= 1.5x target_edge_length."""
        td = self.result["tet_data"][2]
        verts = td["vertices"]
        max_edge = 0.0
        for t in td["tetrahedra"]:
            for i in range(4):
                for j in range(i + 1, 4):
                    d = math.sqrt(sum(
                        (verts[t[i]][k] - verts[t[j]][k]) ** 2 for k in range(3)
                    ))
                    max_edge = max(max_edge, d)
        assert max_edge <= self.target * 1.5, (
            f"Max tet edge {max_edge:.3f} exceeds 1.5x target {self.target}"
        )

    def test_volume_fill_100_percent(self):
        """Tet volume should equal the cube volume."""
        td = self.result["tet_data"][2]
        verts = td["vertices"]
        tv = 0.0
        for t in td["tetrahedra"]:
            a, b, c, d = [verts[t[i]] for i in range(4)]
            ab = [b[j] - a[j] for j in range(3)]
            ac = [c[j] - a[j] for j in range(3)]
            ad = [d[j] - a[j] for j in range(3)]
            cr = [
                ac[1] * ad[2] - ac[2] * ad[1],
                ac[2] * ad[0] - ac[0] * ad[2],
                ac[0] * ad[1] - ac[1] * ad[0],
            ]
            tv += abs(ab[0] * cr[0] + ab[1] * cr[1] + ab[2] * cr[2]) / 6.0
        expected = self.side ** 3
        fill = tv / expected
        assert 0.95 <= fill <= 1.05, f"Fill {fill:.1%} not within 5% of 100%"

    def test_non_tet_cube_has_fewer_faces(self):
        """Cube A (surface only) should have fewer triangles than cube B (tet-meshed)."""
        counts = _count_tris_per_solid(self.result)
        # Cube A is solid 1, Cube B is solid 2
        # Shared face is under solid 1 (deduped)
        tris_a = counts.get(1, 0)
        tris_b = counts.get(2, 0)
        assert tris_a < tris_b, (
            f"Cube A ({tris_a} tris) should have fewer tris than Cube B ({tris_b} tris)"
        )

    def test_shared_face_conformal(self):
        """The shared face should have fine triangles (matching tet mesh boundary)."""
        # Face 2 is the shared face (between solid 1 and 2)
        # It should have more tris than a minimal face (2 tris)
        faces_s1 = self.result["triangles_by_solid_by_face"].get(1, {})
        # Find the face with most triangles in solid 1 (that's the shared face)
        max_face_tris = max(len(t) for t in faces_s1.values()) if faces_s1 else 0
        # Find the face with fewest (that's a non-shared face)
        min_face_tris = min(len(t) for t in faces_s1.values()) if faces_s1 else 0
        assert max_face_tris > min_face_tris, (
            f"Shared face ({max_face_tris} tris) should have more tris "
            f"than minimal face ({min_face_tris} tris)"
        )

    def test_far_face_fewer_than_shared(self):
        """The far end face of cube A should have fewer tris than the shared face."""
        faces_s1 = self.result["triangles_by_solid_by_face"].get(1, {})
        if not faces_s1:
            pytest.skip("No faces for solid 1")
        face_sizes = sorted(len(t) for t in faces_s1.values())
        # Shared face (largest) should have more tris than far face (smallest)
        assert face_sizes[0] < face_sizes[-1], (
            f"Far face ({face_sizes[0]} tris) should have fewer tris "
            f"than shared face ({face_sizes[-1]} tris)"
        )


# ── Test 4: Multi-body curved geometry surface conformality ─────────────


class TestOverlappingSpheresConformality:
    """Overlapping spheres: curved shared boundary must be watertight."""

    def test_surface_watertight(self):
        from model_benchmark_zoo import OverlappingSpheres
        result = mesh_assembly(
            OverlappingSpheres().cadquery_assembly(), material_tags=["mat_a", "mat_b"],
        )
        all_tris = _get_all_tris(result)
        open_edges = _surface_open_edges(all_tris)
        assert open_edges == 0, f"OverlappingSpheres: {open_edges} open edges"

    def test_tet_mesh_no_holes(self):
        from model_benchmark_zoo import OverlappingSpheres
        result = mesh_assembly(
            OverlappingSpheres().cadquery_assembly(),
            material_tags=["mat_a", "mat_b"],
            tet_volumes=["mat_a"],
            target_edge_length=1.5,
        )
        td = result["tet_data"][1]
        # Check boundary is watertight
        bedges = Counter()
        for t in td["boundary_triangles"]:
            for i in range(3):
                a, b = t[i], t[(i + 1) % 3]
                bedges[(min(a, b), max(a, b))] += 1
        bopen = sum(1 for c in bedges.values() if c == 1)
        assert bopen == 0, f"Tet boundary has {bopen} open edges"


# ── Test 5: Conformal mesh between adjoining solids ─────────────────────


def _check_watertight(result):
    """Return number of open edges in combined surface mesh."""
    all_tris = _get_all_tris(result)
    return _surface_open_edges(all_tris)


class TestConformalAdjoiningSolids:
    """Test conformality for three cases:
    - Both solids surface-only
    - One solid tet-meshed, one surface-only
    - Both solids tet-meshed
    """

    def _make_two_cubes(self):
        import cadquery as cq
        side = 2.0
        assy = cq.Assembly()
        assy.add(cq.Workplane("XY").box(side, side, side).translate((0, 0, 0)), name="left")
        assy.add(cq.Workplane("XY").box(side, side, side).translate((side, 0, 0)), name="right")
        return assy

    def test_both_surface_only(self):
        """Two cubes, both surface-only: watertight and conformal."""
        result = mesh_assembly(self._make_two_cubes(), material_tags=["mat_a", "mat_b"])
        assert _check_watertight(result) == 0, "Surface-surface should be watertight"

    def test_one_volume_meshed(self):
        """Two cubes, one tet-meshed: watertight and conformal."""
        result = mesh_assembly(
            self._make_two_cubes(), material_tags=["mat_a", "mat_b"],
            tet_volumes=["mat_b"], target_edge_length=0.5,
        )
        assert _check_watertight(result) == 0, "Surface-volume should be watertight"

    def test_both_volume_meshed(self):
        """Two cubes, both tet-meshed: watertight and conformal."""
        result = mesh_assembly(
            self._make_two_cubes(), material_tags=["mat_a", "mat_b"],
            tet_volumes=["mat_a", "mat_b"], target_edge_length=0.5,
        )
        assert _check_watertight(result) == 0, "Volume-volume should be watertight"
        # Both solids should have tet data
        assert 1 in result.get("tet_data", {}), "Solid 1 should have tets"
        assert 2 in result.get("tet_data", {}), "Solid 2 should have tets"

    def test_both_volume_uniform_edges(self):
        """Both tet-meshed: all tet edges should be ≤1.5× target."""
        result = mesh_assembly(
            self._make_two_cubes(), material_tags=["mat_a", "mat_b"],
            tet_volumes=["mat_a", "mat_b"], target_edge_length=0.5,
        )
        for sid, td in result.get("tet_data", {}).items():
            for t in td["tetrahedra"]:
                for i in range(4):
                    for j in range(i + 1, 4):
                        d = math.sqrt(sum(
                            (td["vertices"][t[i]][k] - td["vertices"][t[j]][k]) ** 2
                            for k in range(3)
                        ))
                        assert d <= 0.5 * 1.5, (
                            f"Solid {sid}: edge {d:.3f} > 1.5× target 0.5"
                        )


# ── Test 6: Curved surface tet mesh quality ─────────────────────────────


class TestCurvedSurfaceTetQuality:
    """Capsule (curved seam faces): tet mesh quality checks."""

    def setup_method(self):
        from model_benchmark_zoo import Capsule
        self.result = mesh_assembly(
            Capsule().cadquery_assembly(), material_tags=["mat"],
            tet_volumes=["mat"], target_edge_length=1.5,
        )
        self.td = self.result["tet_data"][1]

    def test_watertight(self):
        assert _check_watertight(self.result) == 0

    def test_tet_edges_uniform(self):
        """All tet edges ≤ 1.5× target on curved geometry."""
        target = 1.5
        max_edge = 0.0
        for t in self.td["tetrahedra"]:
            for i in range(4):
                for j in range(i + 1, 4):
                    d = math.sqrt(sum(
                        (self.td["vertices"][t[i]][k] - self.td["vertices"][t[j]][k]) ** 2
                        for k in range(3)
                    ))
                    max_edge = max(max_edge, d)
        assert max_edge <= target * 1.5, f"Max edge {max_edge:.3f} > 1.5× target {target}"

    def test_volume_fill(self):
        """Tet volume should be close to boundary volume."""
        tv = 0.0
        for t in self.td["tetrahedra"]:
            a, b, c, d = [self.td["vertices"][t[i]] for i in range(4)]
            ab = [b[j] - a[j] for j in range(3)]
            ac = [c[j] - a[j] for j in range(3)]
            ad = [d[j] - a[j] for j in range(3)]
            cr = [ac[1]*ad[2]-ac[2]*ad[1], ac[2]*ad[0]-ac[0]*ad[2], ac[0]*ad[1]-ac[1]*ad[0]]
            tv += abs(ab[0]*cr[0] + ab[1]*cr[1] + ab[2]*cr[2]) / 6.0

        bv = np.array(self.td["boundary_vertices"])
        bt = np.array(self.td["boundary_triangles"])
        div_vol = 0.0
        for tri in bt:
            a, b, c = bv[tri[0]], bv[tri[1]], bv[tri[2]]
            div_vol += (a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2])
                        + a[2]*(b[0]*c[1]-b[1]*c[0])) / 6.0
        boundary_vol = abs(div_vol)
        fill = tv / boundary_vol if boundary_vol > 0 else 0
        assert 0.95 <= fill <= 1.05, f"Capsule fill {fill:.1%}"

    def test_surface_triangles_quality(self):
        """Boundary triangles on curved faces should be mostly equilateral."""
        bv = np.array(self.td["boundary_vertices"])
        bt = np.array(self.td["boundary_triangles"])
        aspects = []
        for tri in bt:
            v0, v1, v2 = bv[tri[0]], bv[tri[1]], bv[tri[2]]
            edges = [np.linalg.norm(v1-v0), np.linalg.norm(v2-v1), np.linalg.norm(v0-v2)]
            if min(edges) > 0:
                aspects.append(max(edges) / min(edges))
        equilateral = sum(1 for a in aspects if a < 1.5)
        pct = 100 * equilateral / len(aspects) if aspects else 0
        assert pct > 30, f"Only {pct:.0f}% near-equilateral (expected >30%)"


# ── Test 7: OpenMC actual transport ─────────────────────────────────────


class TestOpenMCTransport:
    """Run actual OpenMC transport on DAGMC geometry and verify non-zero tally."""

    def test_dagmc_transport_runs(self, tmp_path):
        import openmc
        import os
        # Nuclear data must be available in CI
        if "OPENMC_CROSS_SECTIONS" not in os.environ:
            xspath = os.path.expanduser("~/nuclear_data/endf-b8.0-hdf5/cross_sections.xml")
            assert os.path.exists(xspath), (
                "OPENMC_CROSS_SECTIONS not set and ~/nuclear_data/endf-b8.0-hdf5/ not found. "
                "Install nuclear data: pip install openmc_data && python -c \"import openmc_data; openmc_data.download('endf-b8.0-hdf5')\""
            )
            os.environ["OPENMC_CROSS_SECTIONS"] = xspath
        import cadquery as cq
        from cad_to_dagmc.core import vertices_to_h5m

        side = 4.0
        assy = cq.Assembly()
        assy.add(cq.Workplane("XY").box(side, side, side), name="box")
        r = mesh_assembly(assy, material_tags=["mat"])

        h5m = str(tmp_path / "transport.h5m")
        vertices_to_h5m(
            vertices=r["vertices"],
            triangles_by_solid_by_face=r["triangles_by_solid_by_face"],
            material_tags=r["material_tags"],
            h5m_filename=h5m,
        )

        dagmc_univ = openmc.DAGMCUniverse(h5m, auto_geom_ids=True)
        # Wrap in CSG bounding sphere with vacuum boundary condition
        bounding_sphere = openmc.Sphere(r=100, boundary_type="vacuum")
        outer_cell = openmc.Cell(region=-bounding_sphere, fill=dagmc_univ)
        geo = openmc.Geometry([outer_cell])

        mat = openmc.Material(name="mat")
        mat.add_nuclide("Fe56", 1.0)
        mat.set_density("g/cm3", 7.8)
        mats = openmc.Materials([mat])

        source = openmc.IndependentSource()
        source.space = openmc.stats.Point((0, 0, 0))
        source.energy = openmc.stats.Discrete([14.0e6], [1.0])

        settings = openmc.Settings()
        settings.source = [source]
        settings.batches = 5
        settings.particles = 1000
        settings.run_mode = "fixed source"

        tally = openmc.Tally()
        tally.scores = ["flux"]
        tallies = openmc.Tallies([tally])

        model = openmc.Model(geo, mats, settings, tallies)

        # Export model XML
        model.export_to_model_xml(str(tmp_path / "model.xml"))

        # Run via subprocess with the openmc executable
        import subprocess, sys
        openmc_exec = os.path.join(os.path.dirname(sys.executable), "openmc")
        result = subprocess.run(
            [openmc_exec, "-s", "1"],
            cwd=str(tmp_path),
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == 0, (
            f"OpenMC failed (rc={result.returncode}):\n{result.stderr[-500:]}"
        )

        # Verify transport produced results
        sp_path = tmp_path / f"statepoint.{settings.batches}.h5"
        assert sp_path.exists(), "Statepoint file not found"
        with openmc.StatePoint(str(sp_path)) as sp:
            flux = sp.tallies[tally.id]
            mean = flux.mean.flatten()[0]
            assert mean > 0, f"Flux tally should be non-zero, got {mean}"
