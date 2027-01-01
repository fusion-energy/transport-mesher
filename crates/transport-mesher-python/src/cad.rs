//! The Python class over [`transport_mesher_core::cad`].

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use transport_mesher_core::cad::{self, Imprint, MeshOptions, SharedRegion};

use super::on_scoped_pool;

fn value_error(e: cad::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The solids of a STEP file, read and (unless asked not to) imprinted, ready to mesh.
///
/// `step` is the file's bytes. `imprint` is `"partial"` to share the faces where solids touch,
/// `"full"` to share only faces that coincide whole, `"off"` to share them as `"partial"` does
/// and refuse solids that overlap, or `None` not to imprint. `unit_mm` is the length in
/// millimetres of the unit of every later length. Raises ValueError for a file that cannot be
/// read, a solid springrep refuses, or an imprint that fails.
#[pyclass]
pub struct CadModel(cad::CadModel);

#[pymethods]
impl CadModel {
    #[new]
    #[pyo3(signature = (step, imprint = Some("partial"), unit_mm = 1.0))]
    fn new(py: Python<'_>, step: &[u8], imprint: Option<&str>, unit_mm: f64) -> PyResult<Self> {
        let imprint = match imprint {
            None => Imprint::None,
            Some("partial") => Imprint::Partial,
            Some("full") => Imprint::Full,
            Some("off") => Imprint::Strict,
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "imprint must be 'partial', 'full', 'off' or None, got {other:?}"
                )));
            }
        };
        py.detach(|| on_scoped_pool(|| cad::CadModel::read(step, imprint, unit_mm)))
            .map(CadModel)
            .map_err(value_error)
    }

    /// The name the file gives each solid's product, in solid id order.
    #[getter]
    fn names(&self) -> Vec<Option<String>> {
        self.0.names.clone()
    }

    /// The name of the assembly instance that places each solid.
    #[getter]
    fn instances(&self) -> Vec<Option<String>> {
        self.0.instances.clone()
    }

    /// The name of the material the file gives each solid.
    #[getter]
    fn materials(&self) -> Vec<Option<String>> {
        self.0.materials.clone()
    }

    /// The exact volume of each solid, in solid id order.
    fn volumes(&self, py: Python<'_>) -> Vec<f64> {
        py.detach(|| on_scoped_pool(|| self.0.volumes()))
    }

    /// Mesh every face once, and check the mesh against the CAD.
    ///
    /// Takes a deflection, an angular deflection and a target tet edge length or None for each
    /// solid, and `contact_tolerance` for a model that is not imprinted. Returns a dict of the
    /// fields of the Rust crate's `Meshed`: `vertices`, `triangles`, `triangle_face_ids`,
    /// `face_owners`, `overlaps` (as `(solid_a, solid_b, depth, (volume, area, box))`),
    /// `contact_tolerance`, `separated`, `problems`, `crossing`, `folds_refined` and
    /// `face_volumes`.
    #[pyo3(signature = (tolerance, angular_tolerance, target_edge_length, check = true, preserve_face_volumes = true, contact_tolerance = None))]
    #[allow(clippy::too_many_arguments)]
    fn mesh<'py>(
        &self,
        py: Python<'py>,
        tolerance: Vec<f64>,
        angular_tolerance: Vec<f64>,
        target_edge_length: Vec<Option<f64>>,
        check: bool,
        preserve_face_volumes: bool,
        contact_tolerance: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let options = MeshOptions {
            tolerance: &tolerance,
            angular_tolerance: &angular_tolerance,
            target_edge_length: &target_edge_length,
            check,
            preserve_face_volumes,
            contact_tolerance,
        };
        let meshed = py
            .detach(|| on_scoped_pool(|| self.0.mesh(&options)))
            .map_err(value_error)?;
        let overlaps: Vec<_> = (meshed.overlaps.iter())
            .map(|o| {
                (
                    o.solids.0,
                    o.solids.1,
                    o.depth,
                    (o.volume, o.area, o.bounds),
                )
            })
            .collect();
        let out = PyDict::new(py);
        out.set_item("vertices", meshed.vertices)?;
        out.set_item("triangles", meshed.triangles)?;
        out.set_item("triangle_face_ids", meshed.triangle_face_ids)?;
        out.set_item("face_owners", meshed.face_owners)?;
        out.set_item("overlaps", overlaps)?;
        out.set_item("contact_tolerance", meshed.contact_tolerance)?;
        out.set_item("separated", meshed.separated)?;
        out.set_item("problems", meshed.problems)?;
        out.set_item("crossing", meshed.crossing)?;
        out.set_item("folds_refined", meshed.folds_refined)?;
        if let Some(r) = &meshed.face_volumes {
            let d = PyDict::new(py);
            for (key, count) in [
                ("edges_moved", r.stats.edges_moved),
                ("edges_capped", r.stats.edges_capped),
                ("edges_unmatched", r.edges_unmatched),
                ("faces_moved", r.stats.faces_moved),
                ("faces_capped", r.stats.faces_capped),
                ("faces_no_interior", r.stats.faces_no_interior),
                ("faces_unmatched", r.stats.faces_unmatched),
                ("faces_integration_failed", r.faces_integration_failed),
            ] {
                d.set_item(key, count)?;
            }
            out.set_item("face_volumes", d)?;
        }
        Ok(out)
    }

    /// The pairs of solids whose bounding boxes meet, by 1-based id: the ones that can overlap.
    fn near_pairs(&self) -> Vec<(u32, u32)> {
        self.0.near_pairs()
    }

    /// The volume, area and box of the material solids `a` and `b` (1-based ids) share, worked
    /// out exactly, or None.
    fn shared_region(&self, py: Python<'_>, a: u32, b: u32) -> PyResult<Option<SharedRegion>> {
        py.detach(|| self.0.shared_region(a, b))
            .map_err(value_error)
    }
}
