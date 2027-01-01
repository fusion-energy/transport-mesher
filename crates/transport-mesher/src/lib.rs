//! Triangle and tetrahedral meshing for particle transport.
//!
//! The surfaces are watertight: two faces on an edge have the same points on it.
//! The tets fill their surface exactly, share faces where solids touch, and are
//! all positively oriented.
//!
//! By default the crate depends on no CAD kernel. Curves come in as functions and
//! faces as points in their parameter plane, so any source of geometry can drive it.
//! The `cad` feature adds the `cad` module, which reads STEP files with springrep, a
//! CAD kernel written in Rust, and meshes their solids.
//!
//! - [`curves::sample_curve`] picks the points of an edge, once for all the faces
//!   on it.
//! - [`mesher::mesh_face`] triangulates one face from its boundary edges, and
//!   [`mesher::mesh_faces_parallel`] many at once.
//! - [`remesh::remesh_face`] fills a face with near-equilateral triangles.
//! - [`weld::weld_vertices`] joins the faces of a surface along their edges.
//! - [`volume::mesh_volume`] fills a closed surface with tets, and
//!   [`volume::solids::mesh_solids`] several solids that touch.
//! - [`overlap`] and [`self_intersection`] find surfaces that cross.
//!
//! Progress is logged with the [`log`] crate, so nothing is printed unless the
//! program installs a logger.
//!
//! ```
//! use transport_mesher::volume::{VolumeInput, mesh_volume};
//!
//! let boundary_vertices = vec![
//!     [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
//!     [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
//! ];
//! let boundary_triangles = vec![
//!     [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
//!     [2, 3, 7], [2, 7, 6], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
//! ];
//! let tets = mesh_volume(&VolumeInput {
//!     boundary_vertices,
//!     boundary_triangles,
//!     target_edge_length: 0.3,
//! })?;
//! assert!(!tets.tetrahedra.is_empty());
//! # Ok::<(), transport_mesher::MesherError>(())
//! ```

// So that unit tests can use the integration tests' fixtures.
#[cfg(test)]
extern crate self as transport_mesher;

#[cfg(feature = "cad")]
pub mod cad;
pub mod cdt;
pub mod curves;
pub mod error;
pub mod face_volumes;
pub mod flip;
pub mod memory;
pub mod mesher;
pub mod overlap;
pub mod refine_surface;
pub mod remesh;
pub mod self_intersection;
pub mod size_field;
mod stopwatch;
mod vec3;
pub mod volume;
pub mod volumes;
pub mod weld;

pub use error::{MesherError, Result};

/// Configure the number of threads used for parallel meshing.
///
/// Must be called before any parallel meshing function. Panics if the
/// global thread pool has already been initialised (e.g., by a prior call).
/// Does nothing where threads cannot be started ([`threads_available`]).
pub fn set_thread_count(n: usize) {
    if !threads_available() {
        return;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global()
        .expect("rayon global thread pool already initialised");
}

/// Whether this platform can start threads. WebAssembly generally cannot: rayon then runs
/// everything on the calling thread, but refuses to build a pool of any stated size.
pub fn threads_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| match std::thread::Builder::new().spawn(|| ()) {
        Ok(_) => true,
        Err(e) => e.kind() != std::io::ErrorKind::Unsupported,
    })
}
