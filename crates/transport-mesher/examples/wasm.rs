//! Meshes a STEP file in a WebAssembly module that needs nothing from its host.
//!
//! `tests/wasm/plain.mjs` runs it in Node, to show that the crate works on
//! `wasm32-unknown-unknown`, which has neither threads nor a clock:
//!
//! ```bash
//! cargo build --release --target wasm32-unknown-unknown -p transport-mesher --features cad --example wasm
//! ```

use std::sync::{Mutex, PoisonError};

use transport_mesher::cad::{CadModel, Imprint, MeshOptions};
use transport_mesher::volume::solids::{Fill, Solid, mesh_solids};
use transport_mesher::volumes::{surface_enclosed_volume, tet_mesh_volume};

/// What went wrong, for the host to read once `mesh` has failed or trapped.
static MESSAGE: Mutex<String> = Mutex::new(String::new());

fn set_message(text: String) {
    *MESSAGE.lock().unwrap_or_else(PoisonError::into_inner) = text;
}

/// Room for `len` bytes, for the host to write a STEP file into. It is never freed.
#[unsafe(no_mangle)]
pub extern "C" fn room(len: usize) -> *mut u8 {
    Box::leak(vec![0u8; len].into_boxed_slice()).as_mut_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn message() -> *const u8 {
    MESSAGE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn message_len() -> usize {
    MESSAGE.lock().unwrap_or_else(PoisonError::into_inner).len()
}

/// Fill the solids of a STEP file, in centimetres, with tets of edge length `edge`. Gives the
/// address of a count and that many numbers: the faces two solids share, then for each solid its
/// volume in the CAD, inside its triangles and in its tets, and how many tets it has. Gives null
/// on failure.
///
/// # Safety
///
/// `step` must be the address of `len` bytes that `room` gave.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mesh(step: *const u8, len: usize, edge: f64) -> *const f64 {
    std::panic::set_hook(Box::new(|info| set_message(info.to_string())));
    let step = unsafe { std::slice::from_raw_parts(step, len) };
    match measure(step, edge) {
        Ok(mut numbers) => {
            numbers.insert(0, numbers.len() as f64);
            Box::leak(numbers.into_boxed_slice()).as_ptr()
        }
        Err(e) => {
            set_message(e);
            std::ptr::null()
        }
    }
}

fn measure(step: &[u8], edge: f64) -> Result<Vec<f64>, String> {
    let model = CadModel::read(step, Imprint::Partial, 10.0).map_err(|e| e.to_string())?;
    let n = model.names.len();
    let surface = model
        .mesh(&MeshOptions {
            tolerance: &vec![0.05; n],
            angular_tolerance: &vec![0.2; n],
            target_edge_length: &vec![Some(edge); n],
            check: true,
            preserve_face_volumes: true,
            contact_tolerance: None,
        })
        .map_err(|e| e.to_string())?;
    if let Some(problem) = surface.problems.iter().chain(&surface.crossing).next() {
        return Err(problem.clone());
    }
    let triangles: Vec<[usize; 3]> = surface
        .triangles
        .iter()
        .map(|t| t.map(|v| v as usize))
        .collect();
    let labels: Vec<usize> = surface
        .triangle_face_ids
        .iter()
        .map(|&f| f as usize)
        .collect();
    // Which way each solid sees each of its triangles, for the volume they enclose.
    let sides: Vec<Vec<(usize, bool)>> = (1..=n as u32)
        .map(|solid| {
            let side = |face: usize| surface.face_owners[face - 1].iter().find(|o| o.0 == solid);
            (0..triangles.len())
                .filter_map(|t| side(labels[t]).map(|&(_, inward)| (t, inward)))
                .collect()
        })
        .collect();
    let solids: Vec<Solid> = sides
        .iter()
        .map(|side| Solid {
            surface: side.iter().map(|&(t, _)| t).collect(),
            fill: Fill::ToMesh(edge),
        })
        .collect();
    let filled = mesh_solids(&surface.vertices, &triangles, &labels, &solids)
        .map_err(|(solid, e)| format!("solid {}: {e}", solid + 1))?;
    let shared = surface.face_owners.iter().filter(|o| o.len() == 2).count();
    let mut numbers = vec![shared as f64];
    for (s, cad) in model.volumes().into_iter().enumerate() {
        let facets: Vec<[usize; 3]> = sides[s]
            .iter()
            .map(|&(t, inward)| {
                let [a, b, c] = triangles[t];
                if inward { [a, c, b] } else { [a, b, c] }
            })
            .collect();
        let mesh = filled.solid(s, &triangles, &solids[s].surface);
        numbers.extend([
            cad,
            surface_enclosed_volume(&surface.vertices, &facets).abs(),
            tet_mesh_volume(&mesh.vertices, &mesh.tets),
            mesh.tets.len() as f64,
        ]);
    }
    Ok(numbers)
}
