mod cad;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use transport_mesher_core::MesherError;
use transport_mesher_core::cdt::BoundarySplits;
use transport_mesher_core::mesher;
use transport_mesher_core::size_field::SizeField;
use transport_mesher_core::volume;
use transport_mesher_core::volume::solids::{self, Fill, Solid};

/// pyo3 0.28 dropped the `PyObject` alias from the root; it is
/// `Py<PyAny>`.
type PyObject = pyo3::Py<pyo3::PyAny>;
use pyo3::types::PyDict;

/// Convert a `MesherError` into a Python `ValueError`.
fn to_py_err(e: MesherError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A boundary edge with its UV polyline.
#[pyclass(from_py_object)]
#[derive(Clone)]
struct EdgeInput {
    #[pyo3(get, set)]
    edge_id: u64,
    #[pyo3(get, set)]
    uv_points: Vec<[f64; 2]>,
    #[pyo3(get, set)]
    reversed: bool,
}

#[pymethods]
impl EdgeInput {
    #[new]
    #[pyo3(signature = (edge_id, uv_points, reversed = false))]
    fn new(edge_id: u64, uv_points: Vec<[f64; 2]>, reversed: bool) -> Self {
        EdgeInput {
            edge_id,
            uv_points,
            reversed,
        }
    }
}

/// Input for meshing a single face.
///
/// `mode` accepts:
///   - `"coarse"`: minimal triangles, no refinement
///   - `("fine", 2.0)`: refine to target edge length
#[pyclass(from_py_object)]
#[derive(Clone)]
struct FaceInput {
    #[pyo3(get, set)]
    face_id: u64,
    #[pyo3(get, set)]
    boundary_edges: Vec<EdgeInput>,
    #[pyo3(get, set)]
    holes: Vec<Vec<EdgeInput>>,
    #[pyo3(get, set)]
    is_planar: bool,
    mode_kind: String,
    target_edge_length: Option<f64>,
    size_field_data: Option<SizeField>,
}

#[pymethods]
impl FaceInput {
    #[new]
    #[pyo3(signature = (face_id, boundary_edges, holes=vec![], is_planar=true, mode=None))]
    fn new(
        py: Python<'_>,
        face_id: u64,
        boundary_edges: Vec<EdgeInput>,
        holes: Vec<Vec<EdgeInput>>,
        is_planar: bool,
        mode: Option<PyObject>,
    ) -> PyResult<Self> {
        let (mode_kind, target_edge_length, size_field_data) = match mode {
            Some(m) => parse_mode(py, &m),
            None => ("coarse".to_string(), None, None),
        };
        Ok(FaceInput {
            face_id,
            boundary_edges,
            holes,
            is_planar,
            mode_kind,
            target_edge_length,
            size_field_data,
        })
    }

    #[getter]
    fn mode(&self, py: Python<'_>) -> PyObject {
        match self.mode_kind.as_str() {
            "fine" => {
                let target = self.target_edge_length.unwrap_or(1.0);
                ("fine", target).into_pyobject(py).unwrap().into()
            }
            "adaptive" => "adaptive".into_pyobject(py).unwrap().into(),
            _ => "coarse".into_pyobject(py).unwrap().into(),
        }
    }

    #[setter]
    fn set_mode(&mut self, py: Python<'_>, value: PyObject) -> PyResult<()> {
        let (kind, target, sf) = parse_mode(py, &value);
        self.mode_kind = kind;
        self.target_edge_length = target;
        self.size_field_data = sf;
        Ok(())
    }
}

fn warn_mode_fallback(py: Python<'_>, detail: &str) {
    let msg = format!(
        "transport-mesher: unrecognized mesh mode ({}), falling back to \"coarse\"",
        detail
    );
    if let Ok(cmsg) = std::ffi::CString::new(msg) {
        let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
        let _ = PyErr::warn(py, &category, &cmsg, 1);
    }
}

fn parse_mode(py: Python<'_>, mode: &PyObject) -> (String, Option<f64>, Option<SizeField>) {
    if let Ok(s) = mode.extract::<String>(py) {
        (s, None, None)
    } else if let Ok((kind, target)) = mode.extract::<(String, f64)>(py) {
        (kind, Some(target), None)
    } else if let Ok((kind, obj)) = mode.extract::<(String, PyObject)>(py) {
        if kind == "adaptive"
            && let Ok(dict) = obj.cast_bound::<pyo3::types::PyDict>(py)
            && let Ok(sf) = parse_size_field(dict.clone())
        {
            return ("adaptive".to_string(), None, Some(sf));
        }
        warn_mode_fallback(py, &format!("tuple ({kind:?}, ...)"));
        ("coarse".to_string(), None, None)
    } else {
        warn_mode_fallback(py, &format!("{:?}", mode.bind(py).repr()));
        ("coarse".to_string(), None, None)
    }
}

fn parse_size_field(dict: pyo3::Bound<'_, pyo3::types::PyDict>) -> PyResult<SizeField> {
    let nu: usize = dict.get_item("nu")?.unwrap().extract()?;
    let nv: usize = dict.get_item("nv")?.unwrap().extract()?;
    let u_min: f64 = dict.get_item("u_min")?.unwrap().extract()?;
    let u_max: f64 = dict.get_item("u_max")?.unwrap().extract()?;
    let v_min: f64 = dict.get_item("v_min")?.unwrap().extract()?;
    let v_max: f64 = dict.get_item("v_max")?.unwrap().extract()?;
    let target_h: Vec<f64> = dict.get_item("target_h")?.unwrap().extract()?;
    let metric_e: Vec<f64> = dict.get_item("metric_e")?.unwrap().extract()?;
    let metric_f: Vec<f64> = dict.get_item("metric_f")?.unwrap().extract()?;
    let metric_g: Vec<f64> = dict.get_item("metric_g")?.unwrap().extract()?;
    Ok(SizeField {
        nu,
        nv,
        u_min,
        u_max,
        v_min,
        v_max,
        target_h,
        metric_e,
        metric_f,
        metric_g,
    })
}

/// Output from meshing a single face.
#[pyclass(skip_from_py_object)]
#[derive(Clone)]
struct FaceOutput {
    #[pyo3(get)]
    face_id: u64,
    #[pyo3(get)]
    interior_uv_vertices: Vec<[f64; 2]>,
    #[pyo3(get)]
    triangles: Vec<[usize; 3]>,
    #[pyo3(get)]
    num_boundary_vertices: usize,
    /// Boundary UVs the CDT used (indices 0..num_boundary_vertices).
    #[pyo3(get)]
    boundary_uv_vertices: Vec<[f64; 2]>,
    /// Boundary segments refinement asked to have split, as
    /// `(wire, edge, segment)`: wire 0 is the outer boundary and 1 + i
    /// hole i, edge the edge's position in the wire, segment the one from
    /// `uv_points[segment]` to `uv_points[segment + 1]`. Empty unless the
    /// face was meshed reporting them.
    #[pyo3(get)]
    split_requests: Vec<(usize, usize, usize)>,
}

fn edge_to_rust(e: &EdgeInput) -> mesher::EdgeInput {
    mesher::EdgeInput {
        edge_id: e.edge_id,
        uv_points: e.uv_points.clone(),
        reversed: e.reversed,
    }
}

/// Build a core `MeshMode` from parsed mode parts.
fn mode_from_parts(kind: &str, target: Option<f64>, sf: Option<SizeField>) -> mesher::MeshMode {
    match kind {
        "fine" => mesher::MeshMode::Fine {
            target_edge_length: target.unwrap_or(1.0),
        },
        "adaptive" => mesher::MeshMode::Adaptive {
            size_field: Box::new(sf.unwrap_or(SizeField {
                nu: 2,
                nv: 2,
                u_min: 0.0,
                u_max: 1.0,
                v_min: 0.0,
                v_max: 1.0,
                target_h: vec![1.0; 4],
                metric_e: vec![1.0; 4],
                metric_f: vec![0.0; 4],
                metric_g: vec![1.0; 4],
            })),
        },
        _ => mesher::MeshMode::Coarse,
    }
}

fn face_to_rust(f: &FaceInput) -> mesher::FaceInput {
    mesher::FaceInput {
        face_id: f.face_id,
        boundary_edges: f.boundary_edges.iter().map(edge_to_rust).collect(),
        holes: f
            .holes
            .iter()
            .map(|h| h.iter().map(edge_to_rust).collect())
            .collect(),
        is_planar: f.is_planar,
        mode: mode_from_parts(
            &f.mode_kind,
            f.target_edge_length,
            f.size_field_data.clone(),
        ),
    }
}

/// Convert an owned Python batch item without cloning its nested polylines.
fn face_into_rust(f: FaceInput) -> mesher::FaceInput {
    let FaceInput {
        face_id,
        boundary_edges,
        holes,
        is_planar,
        mode_kind,
        target_edge_length,
        size_field_data,
    } = f;
    let into_edge = |e: EdgeInput| mesher::EdgeInput {
        edge_id: e.edge_id,
        uv_points: e.uv_points,
        reversed: e.reversed,
    };
    mesher::FaceInput {
        face_id,
        boundary_edges: boundary_edges.into_iter().map(into_edge).collect(),
        holes: holes
            .into_iter()
            .map(|h| h.into_iter().map(into_edge).collect())
            .collect(),
        is_planar,
        mode: mode_from_parts(&mode_kind, target_edge_length, size_field_data),
    }
}

fn rust_to_py(o: mesher::FaceOutput) -> FaceOutput {
    FaceOutput {
        face_id: o.face_id,
        interior_uv_vertices: o.interior_uv_vertices,
        triangles: o.triangles,
        num_boundary_vertices: o.num_boundary_vertices,
        boundary_uv_vertices: o.boundary_uv_vertices,
        split_requests: o.split_requests,
    }
}

/// Mesh a single face.
///
/// The face stands alone, its UV polylines are its geometry, so refinement
/// splits a boundary segment it comes too close to (Ruppert's method), and
/// the points it adds there follow the input's among the boundary vertices.
/// With a boundary coarser than a fine target this is what keeps the
/// refinement finite and the triangles at the boundary well shaped.
#[pyfunction]
fn mesh_face(input: &FaceInput) -> PyResult<FaceOutput> {
    let output =
        mesher::mesh_face_with(&face_to_rust(input), BoundarySplits::InPlace).map_err(to_py_err)?;
    Ok(rust_to_py(output))
}

/// Mesh multiple faces in parallel.
#[pyfunction]
fn mesh_faces_parallel(inputs: Vec<FaceInput>) -> PyResult<Vec<FaceOutput>> {
    let rust_inputs: Vec<_> = inputs.into_iter().map(face_into_rust).collect();
    let outputs =
        on_scoped_pool(|| mesher::mesh_faces_parallel(&rust_inputs)).map_err(to_py_err)?;
    Ok(outputs.into_iter().map(rust_to_py).collect())
}

// --- Volume meshing bindings ---

/// Input for volume (tetrahedral) meshing.
#[pyclass(from_py_object)]
#[derive(Clone)]
struct VolumeInput {
    #[pyo3(get, set)]
    boundary_vertices: Vec<[f64; 3]>,
    #[pyo3(get, set)]
    boundary_triangles: Vec<[usize; 3]>,
    #[pyo3(get, set)]
    target_edge_length: f64,
}

#[pymethods]
impl VolumeInput {
    #[new]
    fn new(
        boundary_vertices: Vec<[f64; 3]>,
        boundary_triangles: Vec<[usize; 3]>,
        target_edge_length: f64,
    ) -> Self {
        VolumeInput {
            boundary_vertices,
            boundary_triangles,
            target_edge_length,
        }
    }
}

/// Output from volume meshing.
#[pyclass(skip_from_py_object)]
#[derive(Clone)]
struct VolumeOutput {
    interior_vertices: Vec<[f64; 3]>,
    tetrahedra: Vec<[usize; 4]>,
}

#[pymethods]
impl VolumeOutput {
    /// Interior (Steiner) vertices as an (n, 3) float64 numpy array.
    ///
    /// numpy instead of list-of-lists: a large tet mesh's connectivity as
    /// Python objects costs ~10x the RAM of a flat array (2.7M tets =
    /// ~450 MB of lists vs 43 MB int32), and every `#[pyo3(get)]` access
    /// re-converted the whole Vec: `len(out.tetrahedra)` alone built a
    /// fresh million-element list.
    #[getter]
    fn interior_vertices<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        rows(py, self.interior_vertices.clone())
    }

    /// Tetrahedra as an (m, 4) int64 numpy array of vertex indices.
    #[getter]
    fn tetrahedra<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<i64>> {
        rows(py, indices(&self.tetrahedra))
    }

    /// Tet count without materializing the connectivity array.
    #[getter]
    fn num_tetrahedra(&self) -> usize {
        self.tetrahedra.len()
    }
}

/// Mesh a volume with tetrahedra.
///
/// `max_interior_points` caps the estimated interior point count; a target
/// that implies more is refused as infeasible.
#[pyfunction]
#[pyo3(signature = (input, max_interior_points = volume::DEFAULT_MAX_INTERIOR_POINTS))]
fn mesh_volume(
    py: Python<'_>,
    input: &VolumeInput,
    max_interior_points: usize,
) -> PyResult<VolumeOutput> {
    let rust_input = volume::VolumeInputRef {
        boundary_vertices: &input.boundary_vertices,
        boundary_triangles: &input.boundary_triangles,
        target_edge_length: input.target_edge_length,
    };
    let output = py
        .detach(|| on_scoped_pool(|| volume::mesh_volume_capped(rust_input, max_interior_points)))
        .map_err(to_py_err)?;
    Ok(VolumeOutput {
        interior_vertices: output.interior_vertices,
        tetrahedra: output.tetrahedra,
    })
}

/// A dict for each solid, by its id.
type SolidDicts<'py> = BTreeMap<usize, Bound<'py, PyDict>>;

/// Mesh solids that share surfaces with tetrahedra, conformally: wherever two
/// touch, the tets of both have the same faces.
///
/// `labels` gives each triangle's surface, and `solids` maps the id of each
/// solid to the indices of the triangles bounding it and its target edge
/// length. Those in `max_edge_to_thickness` have shorter edges in thin walls: no
/// longer than about that many times the thickness of the wall.
///
/// Returns `(meshes, surface, unmatched)`: a dict for each solid id, with its `vertices`
/// (those of its boundary first), `tetrahedra`, `boundary_vertices` and
/// `boundary_triangles` (its surface as given: the tets can split its edges); the whole surface, split to match the tets, as a dict
/// of its `vertices`, `triangles` and `parents`, the triangle given that each
/// is part of; and the number of surface triangles that are not a face of the
/// tets of every solid they bound. The dict of the surface also has `thin_as_is`:
/// the ids of the solids that could not be meshed with shorter edges in their
/// thin walls, and so were without.
#[pyfunction]
#[pyo3(signature = (
    vertices,
    triangles,
    labels,
    solids,
    max_interior_points = volume::DEFAULT_MAX_INTERIOR_POINTS,
    max_edge_to_thickness = BTreeMap::new()
))]
fn mesh_solids<'py>(
    py: Python<'py>,
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    labels: Vec<usize>,
    solids: BTreeMap<usize, (Vec<usize>, f64)>,
    max_interior_points: usize,
    max_edge_to_thickness: BTreeMap<usize, f64>,
) -> PyResult<(SolidDicts<'py>, Bound<'py, PyDict>, usize)> {
    use rayon::prelude::*;
    let invalid = PyValueError::new_err::<String>;
    if labels.len() != triangles.len() {
        return Err(invalid("labels must have one entry per triangle".into()));
    }
    for (id, (surface, _)) in &solids {
        if let Some(t) = surface.iter().find(|&&t| t >= triangles.len()) {
            return Err(invalid(format!(
                "solid {id} refers to triangle {t}, of {}",
                triangles.len()
            )));
        }
    }
    if let Some(v) = triangles.iter().flatten().find(|&&v| v >= vertices.len()) {
        return Err(invalid(format!(
            "triangles refer to vertex {v}, of {}",
            vertices.len()
        )));
    }
    let (ids, solids): (Vec<usize>, Vec<Solid>) = solids
        .into_iter()
        .map(|(id, (surface, target))| {
            let fill = match max_edge_to_thickness.get(&id) {
                None => Fill::ToMesh(target),
                Some(&max_edge_to_thickness) => Fill::ToMeshThin {
                    target,
                    max_edge_to_thickness,
                },
            };
            (id, Solid { surface, fill })
        })
        .unzip();
    let (output, meshes) = py
        .detach(|| {
            on_scoped_pool(|| {
                let mut output = solids::mesh_solids_capped(
                    &vertices,
                    &triangles,
                    &labels,
                    &solids,
                    max_interior_points,
                )?;
                let meshes: Vec<_> = solids
                    .par_iter()
                    .enumerate()
                    .map(|(s, solid)| output.solid(s, &triangles, &solid.surface))
                    .collect();
                // Each solid has its own copy now.
                output.tets = Vec::new();
                if triangles.len() >= 200_000 {
                    transport_mesher_core::memory::release_freed_memory();
                }
                Ok((output, meshes))
            })
        })
        .map_err(|(s, e): (usize, MesherError)| invalid(format!("solid {}: {e}", ids[s])))?;
    let meshes = ids
        .iter()
        .zip(meshes)
        .map(|(&id, mesh)| {
            let boundary = mesh.vertices[..mesh.n_boundary].to_vec();
            let dict = PyDict::new(py);
            dict.set_item("vertices", rows(py, mesh.vertices))?;
            dict.set_item("tetrahedra", rows(py, indices(&mesh.tets)))?;
            dict.set_item("boundary_vertices", rows(py, boundary))?;
            dict.set_item("boundary_triangles", rows(py, indices(&mesh.boundary)))?;
            Ok((id, dict))
        })
        .collect::<PyResult<_>>()?;
    // Those of the vertices that the tets alone use are left out.
    let mut used: Vec<usize> = output.triangles.iter().flatten().copied().collect();
    used.sort_unstable();
    used.dedup();
    let mut at = vec![0; output.vertices.len()];
    for (i, &v) in used.iter().enumerate() {
        at[v] = i;
    }
    let corners: Vec<_> = used.iter().map(|&v| output.vertices[v]).collect();
    let split: Vec<_> = (output.triangles.iter())
        .map(|t| t.map(|v| at[v]))
        .collect();
    let surface = PyDict::new(py);
    surface.set_item("vertices", rows(py, corners))?;
    surface.set_item("triangles", rows(py, indices(&split)))?;
    surface.set_item("parents", &output.parent)?;
    let thin_as_is: Vec<usize> = output.thin_as_is.iter().map(|&s| ids[s]).collect();
    surface.set_item("thin_as_is", thin_as_is)?;
    Ok((meshes, surface, output.unmatched))
}

/// Vertex indices as numpy's usual integers.
fn indices<const N: usize>(cells: &[[usize; N]]) -> Vec<[i64; N]> {
    cells.iter().map(|c| c.map(|v| v as i64)).collect()
}

/// An (n, N) numpy array.
fn rows<'py, T: numpy::Element + Copy, const N: usize>(
    py: Python<'py>,
    rows: Vec<[T; N]>,
) -> Bound<'py, numpy::PyArray2<T>> {
    let shape = (rows.len(), N);
    numpy::ndarray::Array2::from_shape_vec(shape, rows.into_flattened())
        .expect("one row for each")
        .into_pyarray(py)
}

// --- Utility functions ---

/// Volume enclosed by a closed triangle surface, via the divergence theorem.
///
/// Returns the absolute enclosed volume (orientation-independent). The surface
/// must be watertight for the result to be meaningful.
#[pyfunction]
fn surface_enclosed_volume(vertices: Vec<[f64; 3]>, triangles: Vec<[usize; 3]>) -> f64 {
    transport_mesher_core::volumes::surface_enclosed_volume(&vertices, &triangles)
}

/// Find pairs of solids whose meshes share volume.
///
/// `solids` is `[(solid_id, triangles)]` where `triangles` is that solid's FULL
/// closed boundary -- shared faces included, since the inside/outside test needs
/// a closed surface. `shared_vertices` lists vertices lying on faces shared
/// between solids; they are excluded from being tested (a shared face's
/// triangles coincide exactly, which is contact, not overlap) while remaining
/// part of the surfaces tested against.
///
/// Returns `[(solid_a, solid_b, max_depth, inside_vertices, crossing_edges,
/// inside_faces, lens_area, exposure, vertices)]`, sorted, empty when nothing
/// overlaps. `vertices` are those of the overlapping features and of the
/// triangles they lie behind.
#[pyfunction]
#[pyo3(signature = (vertices, solids, shared_vertices, depth_eps))]
#[allow(clippy::type_complexity)]
fn find_solid_overlaps(
    vertices: Vec<[f64; 3]>,
    solids: Vec<(usize, Vec<[usize; 3]>)>,
    shared_vertices: Vec<usize>,
    depth_eps: f64,
) -> Vec<(usize, usize, f64, usize, usize, usize, f64, f64, Vec<usize>)> {
    on_scoped_pool(|| {
        transport_mesher_core::overlap::find_solid_overlaps(
            &vertices,
            &solids,
            &shared_vertices,
            depth_eps,
        )
    })
    .into_iter()
    .map(|o| {
        (
            o.solid_a,
            o.solid_b,
            o.max_depth,
            o.inside_vertices,
            o.crossing_edges,
            o.inside_faces,
            o.lens_area,
            o.exposure,
            o.vertices,
        )
    })
    .collect()
}

/// Solids whose surface mesh crosses itself.
///
/// Every pair of a solid's triangles that share no vertex (by index, or by
/// position within the tolerance) is tested exactly for a crossing: a wall
/// thinner than the faceting whose two faces have been meshed through each
/// other. Triangles that touch, along an edge, at a point or within the
/// tolerance, do not count, and degenerate ones are skipped. Two different
/// solids crossing each other is an overlap, not a self-crossing, and is not
/// reported here (see `find_solid_overlaps`).
///
/// `solids` is `[(solid_id, triangles)]`, each the solid's full closed
/// boundary as indices into `vertices`. `rel_tol` is the contact tolerance as
/// a fraction of the diagonal of the box around the solids' vertices.
/// `samples` caps the crossing points returned per solid, deepest first.
///
/// Returns `[(solid_id, pairs, max_depth, [[x, y, z], ...])]` for every solid
/// that crosses itself, sorted by solid id.
///
/// Raises `ValueError` when a triangle indexes past `vertices`, a vertex is
/// not finite, or `rel_tol` is negative or not finite.
#[pyfunction]
#[pyo3(signature = (vertices, solids, rel_tol=1e-6, samples=4))]
#[allow(clippy::type_complexity)]
fn find_solid_self_intersections(
    py: Python<'_>,
    vertices: Vec<[f64; 3]>,
    solids: Vec<(usize, Vec<[usize; 3]>)>,
    rel_tol: f64,
    samples: usize,
) -> PyResult<Vec<(usize, usize, f64, Vec<[f64; 3]>)>> {
    let found = py
        .detach(|| {
            on_scoped_pool(|| {
                transport_mesher_core::self_intersection::find_self_intersections(
                    &vertices, &solids, rel_tol, samples,
                )
            })
        })
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let mut out: Vec<_> = found
        .into_iter()
        .map(|s| {
            let points = s.samples.iter().map(|c| c.point).collect();
            (s.solid, s.pairs, s.max_depth, points)
        })
        .collect();
    out.sort_by_key(|x| x.0);
    Ok(out)
}

/// Total volume of a tetrahedral mesh (sum of each tetrahedron's absolute volume).
#[pyfunction]
fn tet_mesh_volume(vertices: Vec<[f64; 3]>, tetrahedra: Vec<[usize; 4]>) -> f64 {
    transport_mesher_core::volumes::tet_mesh_volume(&vertices, &tetrahedra)
}

/// Set the number of threads used for parallel meshing.
///
/// Must be called before any parallel meshing function.
/// Raises RuntimeError if the thread pool has already been initialised.
/// Does nothing where threads cannot be started, as in Pyodide.
#[pyfunction]
fn set_thread_count(n: usize) -> PyResult<()> {
    if !transport_mesher_core::threads_available() {
        return Ok(());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global()
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
}

/// The pool that the parallel work of these functions runs on, with its
/// thread count, while one is set by `set_scoped_thread_count`. `None` leaves
/// the work on rayon's global pool, as does a count without a pool, which is
/// what there is where threads cannot be started.
static SCOPED_POOL: Mutex<Option<(usize, Option<Arc<rayon::ThreadPool>>)>> = Mutex::new(None);

/// Run `f` on the scoped pool if one is set, otherwise on the global pool.
fn on_scoped_pool<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let pool = SCOPED_POOL
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .and_then(|(_, pool)| pool.clone());
    match pool {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

/// Run the parallel work of later calls on a pool of `threads` threads, or
/// on rayon's global pool again for `None`. Returns the count set before, so
/// a caller can put it back afterwards.
///
/// Unlike `set_thread_count`, which fixes the global pool once per process,
/// this can be changed any number of times. Raises ValueError for 0 threads
/// and RuntimeError if the pool cannot be built. Where threads cannot be
/// started, as in Pyodide, any count is accepted and the work runs on the
/// calling thread.
#[pyfunction]
fn set_scoped_thread_count(threads: Option<usize>) -> PyResult<Option<usize>> {
    let mut scoped = SCOPED_POOL.lock().unwrap_or_else(PoisonError::into_inner);
    let previous = scoped.as_ref().map(|(n, _)| *n);
    if threads == previous {
        return Ok(previous);
    }
    *scoped = match threads {
        None => None,
        Some(0) => return Err(PyValueError::new_err("threads must be at least 1")),
        Some(n) if !transport_mesher_core::threads_available() => Some((n, None)),
        Some(n) => {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
            Some((n, Some(Arc::new(pool))))
        }
    };
    Ok(previous)
}

/// Prints the mesher's progress to stderr.
struct Progress;

impl log::Log for Progress {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }
    fn log(&self, record: &log::Record) {
        eprintln!("{}", record.args());
    }
    fn flush(&self) {}
}

#[pymodule]
fn transport_mesher(m: &Bound<'_, PyModule>) -> PyResult<()> {
    if log::set_logger(&Progress).is_ok() {
        log::set_max_level(log::LevelFilter::Info);
    }

    // CAD
    m.add_class::<cad::CadModel>()?;

    // Surface meshing
    m.add_class::<EdgeInput>()?;
    m.add_class::<FaceInput>()?;
    m.add_class::<FaceOutput>()?;
    m.add_function(wrap_pyfunction!(mesh_face, m)?)?;
    m.add_function(wrap_pyfunction!(mesh_faces_parallel, m)?)?;
    // Volume meshing
    m.add_class::<VolumeInput>()?;
    m.add_class::<VolumeOutput>()?;
    m.add_function(wrap_pyfunction!(mesh_volume, m)?)?;
    m.add_function(wrap_pyfunction!(mesh_solids, m)?)?;
    // Checks
    m.add_function(wrap_pyfunction!(surface_enclosed_volume, m)?)?;
    m.add_function(wrap_pyfunction!(find_solid_overlaps, m)?)?;
    m.add_function(wrap_pyfunction!(find_solid_self_intersections, m)?)?;
    m.add_function(wrap_pyfunction!(tet_mesh_volume, m)?)?;
    // Thread control
    m.add_function(wrap_pyfunction!(set_thread_count, m)?)?;
    m.add_function(wrap_pyfunction!(set_scoped_thread_count, m)?)?;
    Ok(())
}
