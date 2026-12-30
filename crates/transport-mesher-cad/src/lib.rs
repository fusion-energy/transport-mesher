//! CAD meshing: springrep reads the geometry, transport-mesher meshes it.
//!
//! springrep, a CAD kernel written in Rust, reads a STEP file, imprints its solids so that
//! touching solids share their contact faces, evaluates its curves and surfaces, and measures
//! areas and volumes exactly. None of its mesher is used: every edge is sampled by
//! [`transport_mesher::curves::sample_curve`], once for all the faces on it, and every face
//! triangulated by [`transport_mesher::mesher::mesh_faces_parallel`] in its parameter plane, so the
//! mesh is watertight and touching solids conformal. The mesh is then checked against the exact
//! CAD.
//!
//! [`CadModel::read`] takes the file and [`CadModel::mesh`] gives the mesh, conformal between
//! touching solids or, for a model read with [`Imprint::None`], one closed surface for each solid.
//! Lengths are in whatever unit the caller asks for when reading. The parallel work runs on the
//! rayon pool the caller is in.

mod check;
mod even;
mod face_volumes;
mod overlaps;
mod plane;
mod surface;
mod topology;
mod touch;

use std::collections::{BTreeSet, HashMap};

use rayon::prelude::*;
use springrep::geom::Surface;
use springrep::math::Vec3;
use springrep::topo::Brep;
use springrep::{boolean, measure, step};
use transport_mesher::self_intersection::find_self_intersections;

use surface::SurfaceMesh;
use touch::faces_nearly_touch;

pub use face_volumes::FaceVolumeReport;
pub use overlaps::{Overlap, SharedRegion, SmallerWins};

/// How far apart, in the file's millimetres, two solids' faces may lie and still be imprinted as
/// one: solids modelled separately each carry their own fit of the surface they share. Fits of one
/// profile lie up to a few 1e-5 apart, and no layer that is meant to be there is this thin.
const CONTACT_TOLERANCE: f64 = 1e-4;
/// A face whose facets fold against its CAD surface is meshed again at half its tolerances, this
/// many times at most: down to a sixteenth of the tolerances asked for.
const FOLD_REFINEMENTS: usize = 4;
/// How many times a solid whose surface crosses itself is meshed again at half its tolerances.
/// Every curved face of the solid is, so each round takes about four times the triangles.
const CROSSING_REFINEMENTS: usize = 2;
/// The depth, as a share of the model's size, below which two solids' meshes only touch.
const CONTACT_DEPTH: f64 = 1e-7;
/// The welds of the surface assembler: the copies two faces hold of a point on their common edge
/// merge within the first fraction of the model's extent, and two vertices of one face (on its
/// seam or at a pole) within the third. Triangles whose squared cross product is below the second
/// are dropped.
const WELD_REL_TOL: f64 = 1e-6;
const MIN_TRI_CROSS_SQ: f64 = 1e-24;
const SEAM_WELD_REL_TOL: f64 = 1e-9;
/// A facet thinner than this share of its longest side is round-off, whichever way it faces.
const FLAT_REL_TOL: f64 = 1e-9;
/// The distance, in steps, between rows of points that sit half a step along from each other,
/// for the triangles between them to be equilateral.
const ROW_SPACING: f64 = 0.866_025_403_784_438_6;

/// Why a file could not be read or meshed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// How solids that touch are joined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Imprint {
    /// They are not: each solid keeps a surface of its own, for transport that tracks solids
    /// separately.
    None,
    /// They share the faces where they touch.
    Partial,
    /// They share only the faces that coincide whole.
    Full,
    /// As `Partial`, and reading fails if solids overlap.
    Strict,
}

/// The solids of a STEP file, read and (unless asked not to) imprinted, ready to mesh.
pub struct CadModel {
    parts: Vec<Brep>,
    contacts: Vec<boolean::Contact>,
    imprint: Imprint,
    /// What the file calls each solid's product, in solid id order.
    pub names: Vec<Option<String>>,
    /// The assembly instance that places each solid.
    pub instances: Vec<Option<String>>,
    /// The material the file gives each solid.
    pub materials: Vec<Option<String>>,
}

/// What [`CadModel::mesh`] is asked for: a value for each solid, in solid id order.
#[derive(Debug, Clone)]
pub struct MeshOptions<'a> {
    /// Chordal deflection of the surface.
    pub tolerance: &'a [f64],
    /// Angular deflection of the surface, radians.
    pub angular_tolerance: &'a [f64],
    /// The edge length of the tets that will fill the solid, if any will.
    pub target_edge_length: &'a [Option<f64>],
    /// Compare the mesh with the CAD, to fill in `problems` and `crossing`.
    pub check: bool,
    /// Move the vertices of curved faces and edges, by no more than their deflection, so that
    /// each face encloses its CAD volume.
    pub preserve_face_volumes: bool,
    /// For a model that is not imprinted, the distance within which solids count as touching.
    /// None takes twice the largest deflection.
    pub contact_tolerance: Option<f64>,
}

/// What [`CadModel::mesh`] gives back. Solid and face ids are 1-based.
#[derive(Debug, Clone)]
pub struct Meshed {
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// The face each triangle is on.
    pub triangle_face_ids: Vec<u32>,
    /// For each face, the solids it bounds, each with whether its triangles point into that solid.
    pub face_owners: Vec<Vec<(u32, bool)>>,
    /// The solids that share material in the CAD, looked for whatever `check` is.
    pub overlaps: Vec<Overlap>,
    /// For a model that is not imprinted, the distance within which its solids count as touching.
    pub contact_tolerance: Option<f64>,
    /// For a model that is not imprinted, the pairs of solids closer than that in the mesh which
    /// do not touch in the CAD, so that the gap between them is to be kept.
    pub separated: Vec<(u32, u32)>,
    /// What is far off the CAD.
    pub problems: Vec<String>,
    /// One line for each solid whose surface still crosses itself.
    pub crossing: Vec<String>,
    /// How many times a face was meshed again because its facets folded.
    pub folds_refined: usize,
    /// What keeping the volume of each face did, if asked for.
    pub face_volumes: Option<FaceVolumeReport>,
}

impl CadModel {
    /// Read the bytes of a STEP file. `unit_mm` is the length, in millimetres, of the unit every
    /// later length is given and returned in: 10 for centimetres.
    ///
    /// Fails for a file that cannot be read, a solid springrep refuses, or a failed imprint.
    pub fn read(step: &[u8], imprint: Imprint, unit_mm: f64) -> Result<CadModel> {
        positive(unit_mm, "unit_mm")?;
        let import = step::read(step, "part").map_err(springrep_error)?;
        if !import.rejected.is_empty() {
            return Err(Error(format!(
                "{} solid(s) of the STEP file cannot be read: {}",
                import.rejected.len(),
                import.rejected.join("; ")
            )));
        }
        if import.bodies.is_empty() {
            return Err(Error("the STEP file holds no solid".into()));
        }
        let given = |name: Option<&String>| name.filter(|n| !n.trim().is_empty()).cloned();
        let bodies = &import.bodies;
        let names = bodies.iter().map(|b| given(b.name.as_ref())).collect();
        // The instance that places the solid's own product, the last on the route from the root.
        let instances = bodies.iter().map(|b| given(b.instance.last())).collect();
        let materials = (bodies.iter())
            .map(|b| given(b.material.as_ref().map(|m| &m.name)))
            .collect();
        let parts: Vec<_> = bodies
            .iter()
            .map(|b| boolean::solids_of(&import.brep, &[b.solid]))
            .collect();
        drop(import);
        transport_mesher::memory::release_freed_memory();
        let glue = match imprint {
            Imprint::None => None,
            Imprint::Partial => Some(boolean::Glue::Partial),
            Imprint::Full => Some(boolean::Glue::Full),
            Imprint::Strict => Some(boolean::Glue::Off),
        };
        let (mut parts, contacts) = match glue {
            Some(glue) if parts.len() > 1 => {
                let refs: Vec<_> = parts.iter().collect();
                // The tolerant imprint finds what the exact one does and joins faces that lie a
                // little apart too, but can take thirty times as long, and refuses some models
                // the exact one takes, such as one where a face with a seam would have to move.
                let exact = boolean::imprint(&refs, glue);
                let joined = match &exact {
                    Ok(i) => glue == boolean::Glue::Off || !faces_nearly_touch(i),
                    Err(_) => glue == boolean::Glue::Off,
                };
                let imprinted = if joined {
                    exact
                } else {
                    boolean::imprint_within(&refs, glue, CONTACT_TOLERANCE).or(exact)
                }
                .map_err(springrep_error)?;
                drop(refs);
                drop(parts);
                transport_mesher::memory::release_freed_memory();
                (imprinted.parts, imprinted.contacts)
            }
            _ => (parts, Vec::new()),
        };
        if unit_mm != 1.0 {
            let s = 1.0 / unit_mm;
            let scale = [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]];
            parts
                .par_iter_mut()
                .try_for_each(|p| p.transform_similar(scale, Vec3::ZERO))
                .map_err(springrep_error)?;
        }
        Ok(CadModel {
            parts,
            contacts,
            imprint,
            names,
            instances,
            materials,
        })
    }

    /// Whether touching solids share faces.
    pub fn imprinted(&self) -> bool {
        self.imprint != Imprint::None
    }

    /// The exact volume of each solid, in solid id order.
    pub fn volumes(&self) -> Vec<f64> {
        self.parts.par_iter().map(measure::volume).collect()
    }

    /// Mesh every face once, and check the mesh against the CAD.
    ///
    /// A face two solids share takes the finer of their values and an edge the finest of its
    /// faces', so the mesh stays watertight. A face whose facets fold against its CAD surface is
    /// meshed again at half its tolerances, up to four times, and so are the faces of a solid
    /// whose surface crosses itself, up to twice.
    pub fn mesh(&self, options: &MeshOptions<'_>) -> Result<Meshed> {
        let n = self.parts.len();
        for (name, count) in [
            ("tolerance", options.tolerance.len()),
            ("angular_tolerance", options.angular_tolerance.len()),
            ("target_edge_length", options.target_edge_length.len()),
        ] {
            if count != n {
                return Err(Error(format!("{count} {name} values for {n} solids")));
            }
        }
        for &v in options.tolerance {
            positive(v, "tolerance")?;
        }
        for &v in options.angular_tolerance {
            positive(v, "angular_tolerance")?;
        }
        for &v in options.target_edge_length.iter().flatten() {
            positive(v, "target_edge_length")?;
        }
        if let Some(c) = options.contact_tolerance {
            if self.imprinted() {
                return Err(Error(
                    "contact_tolerance needs a model that is not imprinted: the solids of an \
                     imprinted one share the faces where they touch"
                        .into(),
                ));
            }
            if !(c >= 0.0 && c.is_finite()) {
                return Err(Error(format!(
                    "contact_tolerance must be a non-negative distance, got {c}"
                )));
            }
        }
        self.mesh_and_check(options)
    }

    fn mesh_and_check(&self, options: &MeshOptions<'_>) -> Result<Meshed> {
        let &MeshOptions {
            tolerance,
            angular_tolerance,
            target_edge_length,
            check,
            preserve_face_volumes,
            contact_tolerance,
        } = options;
        let topo = self.topology();
        // A face of a solid to be filled with tets is meshed no coarser than their size, unless
        // the tet mesher splits it better itself.
        let thin = self.thin_against_tets(target_edge_length);
        let (plain, column) = self.left_to_the_filler(&topo, target_edge_length);
        let target: Vec<Option<f64>> = topo
            .faces
            .iter()
            .map(|f| {
                if f.owners.iter().any(|&(s, _)| column[s as usize - 1]) {
                    return None;
                }
                f.owners
                    .iter()
                    .filter(|&&(s, _)| !plain[s as usize - 1])
                    .filter_map(|&(s, _)| target_edge_length[s as usize - 1])
                    .min_by(f64::total_cmp)
            })
            .collect();
        // Across a thin solid, tets come out better between two flat faces with the same grid.
        let even: Vec<bool> = (topo.faces.iter())
            .map(|f| !f.flat || f.owners.iter().all(|o| !thin[o.0 as usize - 1]))
            .collect();
        let (lin, mut ang) = self.cap_thin_solids(&topo, tolerance, angular_tolerance);
        // A face two solids share is meshed at the finer of their values, the deflection and
        // the angle each on its own.
        let mut face_tol: Vec<(f64, f64)> = topo
            .faces
            .iter()
            .map(|f| {
                f.owners
                    .iter()
                    .fold((f64::INFINITY, f64::INFINITY), |(l, a), &(s, _)| {
                        (l.min(lin[s as usize - 1]), a.min(ang[s as usize - 1]))
                    })
            })
            .collect();
        let mut solid_faces: Vec<(u32, Vec<i64>)> = (1..=self.parts.len() as u32)
            .map(|s| (s, Vec::new()))
            .collect();
        let mut face_solid_reversed = HashMap::new();
        for (i, f) in topo.faces.iter().enumerate() {
            let fid = i as i64 + 1;
            for &(s, flip) in &f.owners {
                solid_faces[s as usize - 1].1.push(fid);
                face_solid_reversed.insert((s, fid), flip);
            }
        }
        // A face whose facets fold against its CAD surface, or that is on a solid whose surface
        // crosses itself, is meshed again at half its tolerances, a fixed number of times, so the
        // same inputs always give the same mesh.
        // The solids each face bounds, in order.
        let bounds: Vec<Vec<u32>> = (topo.faces.iter())
            .map(|f| {
                let mut solids: Vec<u32> = f.owners.iter().map(|o| o.0).collect();
                solids.sort_unstable();
                solids
            })
            .collect();
        let mut folds_refined = 0;
        let mut refinement = 0;
        let mut face_volumes = None;
        // Pairs of solids whose meshes overlap, and whether they only touch in the CAD.
        let mut touching = HashMap::new();
        let (mesh, folds, solids, crossings) = loop {
            let mut mesh = self.mesh_surfaces(&topo, &face_tol, &target, &even)?;
            if preserve_face_volumes {
                face_volumes = Some(self.move_apart(
                    &topo,
                    &mut mesh,
                    &face_tol,
                    &solid_faces,
                    &mut touching,
                )?);
            }
            mesh.drop_fins(&bounds);
            let folds = self.find_folds(&topo, &mesh);
            let solids = solid_triangles(&mesh, &solid_faces);
            let crossings = find_self_intersections(&mesh.vertices, &solids, WELD_REL_TOL, 4);
            let mut finer: BTreeSet<usize> = BTreeSet::new();
            if refinement < FOLD_REFINEMENTS {
                finer.extend(folds.keys().map(|&f| f as usize - 1));
                folds_refined += folds.len();
            }
            if refinement < CROSSING_REFINEMENTS {
                for c in crossings.iter().flatten() {
                    let faces = solid_faces[c.solid - 1].1.iter().map(|&f| f as usize - 1);
                    // Flat faces alone are meshed exactly: such a solid crosses itself in the CAD.
                    if faces.clone().any(|f| !topo.faces[f].planar) {
                        finer.extend(faces);
                        ang[c.solid - 1] *= 0.5;
                    }
                }
            }
            if finer.is_empty() {
                break (mesh, folds, solids, crossings);
            }
            for f in finer {
                let (l, a) = face_tol[f];
                face_tol[f] = (0.5 * l, 0.5 * a);
            }
            refinement += 1;
        };

        let (mut problems, (overlaps, not_worked_out)) = rayon::join(
            || {
                if check {
                    self.check_fidelity(&topo, &mesh, &solid_faces, &face_solid_reversed, &lin)
                } else {
                    Vec::new()
                }
            },
            || self.find_overlaps(&mesh, &solids, &touching),
        );
        let mut crossing = Vec::new();
        if check {
            crossing = self.describe_crossings(crossings, &ang);
            problems.extend(self.describe_folds(&folds, &face_tol, &solid_faces));
            problems.extend(not_worked_out);
        }

        // Two facetings of one surface each stay within their deflection of it.
        let contact_tolerance = (!self.imprinted())
            .then(|| contact_tolerance.unwrap_or(2.0 * lin.iter().copied().fold(0.0, f64::max)));
        let separated = match contact_tolerance {
            Some(c) if solids.len() > 1 => self.find_separated(&mesh, &solids, c),
            _ => Vec::new(),
        };
        Ok(Meshed {
            vertices: mesh.vertices,
            triangles: mesh.triangles,
            triangle_face_ids: mesh.triangle_face_ids,
            face_owners: topo.faces.into_iter().map(|f| f.owners).collect(),
            overlaps,
            contact_tolerance,
            separated,
            problems,
            crossing,
            folds_refined,
            face_volumes,
        })
    }

    fn name(&self, sid: u32) -> String {
        match &self.names[sid as usize - 1] {
            Some(name) => format!("solid {sid} ('{name}')"),
            None => format!("solid {sid}"),
        }
    }

    /// The longest side of the model's bounding box.
    fn size(&self) -> f64 {
        let boxes = self.boxes();
        (0..3)
            .map(|k| {
                let lo = boxes.iter().map(|b| b[k]).fold(f64::INFINITY, f64::min);
                let hi = boxes
                    .iter()
                    .map(|b| b[k + 3])
                    .fold(f64::NEG_INFINITY, f64::max);
                hi - lo
            })
            .fold(0.0, f64::max)
    }
}

/// Whether a surface is a plane, or a spline whose control points lie in one, as CAD that turns
/// every surface into a spline leaves them.
fn is_flat(surface: &Surface) -> bool {
    let points = match surface {
        Surface::Plane(_) => return true,
        Surface::Nurbs(spline) => spline.control_points(),
        _ => return false,
    };
    // The plane through one point, the furthest from it, and the furthest from the line of both.
    let furthest = |size: &dyn Fn(Vec3) -> f64| {
        points
            .iter()
            .map(|&p| p - points[0])
            .max_by(|a, b| size(*a).total_cmp(&size(*b)))
            .expect("a spline has control points")
    };
    let across = furthest(&|d| d.dot(d));
    let normal = across.cross(furthest(&|d| across.cross(d).dot(across.cross(d))));
    let length = normal.dot(normal).sqrt();
    let reach = across.dot(across).sqrt();
    length > FLAT_REL_TOL * reach * reach
        && points
            .iter()
            .all(|&p| (p - points[0]).dot(normal).abs() <= FLAT_REL_TOL * reach * length)
}

fn positive(value: f64, name: &str) -> Result<()> {
    if value > 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(Error(format!(
            "{name} must be a positive number, got {value}"
        )))
    }
}

fn springrep_error(e: springrep::Error) -> Error {
    Error(format!("springrep: {e}"))
}

/// Each solid's closed boundary, `(solid id, triangles)`, in solid id order.
fn solid_triangles(
    mesh: &SurfaceMesh,
    solid_faces: &[(u32, Vec<i64>)],
) -> Vec<(usize, Vec<[usize; 3]>)> {
    let mut of_face: HashMap<u32, Vec<[usize; 3]>> = HashMap::new();
    for (t, &f) in mesh.triangles.iter().zip(&mesh.triangle_face_ids) {
        of_face.entry(f).or_default().push(t.map(|k| k as usize));
    }
    solid_faces
        .iter()
        .map(|(sid, fids)| {
            let tris = fids
                .iter()
                .flat_map(|&f| of_face.get(&(f as u32)).into_iter().flatten().copied())
                .collect();
            (*sid as usize, tris)
        })
        .collect()
}
