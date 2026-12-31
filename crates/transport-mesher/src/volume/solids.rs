//! Tet-mesh solids that share surfaces.
//!
//! A solid whose surface is refined to mesh it has to share that refinement
//! with the solids it touches, or their tets do not meet. So the surface is
//! refined for all of them at once: when one solid cannot be meshed over it,
//! or two sides of a shared surface come out differently, the shared surface
//! is refined further and the solids it changed are meshed again.

use super::conform::{ConformStats, SolidTets, boundary_faces, make_conformal};
use super::dethash::{HashMap, HashSet};
use super::*;
use crate::vec3::{cross, dot, sub};
use std::sync::{Arc, Mutex};

/// A solid, as the triangles bounding it and what fills it.
#[derive(Clone, Debug)]
pub struct Solid {
    /// Indices of the triangles bounding it.
    pub surface: Vec<usize>,
    pub fill: Fill,
}

/// What fills a [`Solid`].
#[derive(Clone, Debug)]
pub enum Fill {
    /// To be meshed, with this target edge length.
    ///
    /// Tets much longer than the wall they are in is thick are flat, so edges in a thin wall are
    /// made shorter than the target: no longer than about [`EDGE_TO_THICKNESS`] times its
    /// thickness, down to a tenth of the target, and less short where that would take too many
    /// tets. A solid that cannot be meshed so keeps the target ([`SolidsOutput::thin_as_is`]).
    ToMesh(f64),
    /// Tets it already has.
    Meshed(Vec<[usize; 4]>),
}

/// What [`mesh_solids`] returns.
#[derive(Clone, Debug)]
pub struct SolidsOutput {
    /// The input vertices, then those added.
    pub vertices: Vec<[f64; 3]>,
    /// The surface, refined to match the tets.
    pub triangles: Vec<[usize; 3]>,
    /// The input triangle each of `triangles` is part of.
    pub parent: Vec<usize>,
    /// The tets of each solid. Their vertices are their own, apart from the
    /// surface's.
    pub tets: Vec<Vec<[usize; 4]>>,
    /// What making the solids conformal repaired.
    pub conform: ConformStats,
    /// Triangles of the surface that are not a face of the tets of every solid
    /// they bound.
    pub unmatched: usize,
    /// The solids whose thin walls were meshed at the target edge length, as they could not be
    /// with shorter edges.
    pub thin_as_is: Vec<usize>,
    /// The solids with walls too thin for their target edge length: even with the edges there
    /// made as short as they may be, their tets are flat.
    pub too_thin: Vec<usize>,
}

/// One solid of a [`SolidsOutput`], over vertices of its own.
#[derive(Clone, Debug)]
pub struct SolidMesh {
    /// The vertices of `boundary`, then the rest of the tets'.
    pub vertices: Vec<[f64; 3]>,
    pub n_boundary: usize,
    /// The surface that was meshed, before any refinement.
    pub boundary: Vec<[usize; 3]>,
    pub tets: Vec<[usize; 4]>,
}

impl SolidsOutput {
    /// The mesh of the solid with this index, which `surface` bounds: indices
    /// of the `triangles` that were given to [`mesh_solids`].
    pub fn solid(&self, index: usize, triangles: &[[usize; 3]], surface: &[usize]) -> SolidMesh {
        // The vertices given come first, but the tets have their own.
        let (used, boundary) = localise(triangles, surface);
        let mut vertices: Vec<[f64; 3]> = used.iter().map(|&v| self.vertices[v]).collect();
        let n_boundary = vertices.len();
        let mut at: HashMap<[u64; 3], usize> = vertices
            .iter()
            .enumerate()
            .map(|(i, &p)| (point_key(p), i))
            .collect();
        let mut place = |v: usize| {
            let p = self.vertices[v];
            *at.entry(point_key(p)).or_insert_with(|| {
                vertices.push(p);
                vertices.len() - 1
            })
        };
        let tets = self.tets[index].iter();
        let tets = tets.map(|t| t.map(&mut place)).collect();
        SolidMesh {
            vertices,
            n_boundary,
            boundary,
            tets,
        }
    }
}

/// Equal for two points exactly when they are.
fn point_key(p: [f64; 3]) -> [u64; 3] {
    p.map(|x| (x + 0.0).to_bits())
}

/// The vertices the triangles `own` use, in order, and those triangles over
/// them.
pub(super) fn localise(tris: &[[usize; 3]], own: &[usize]) -> (Vec<usize>, Vec<[usize; 3]>) {
    let most = own.iter().flat_map(|&t| tris[t]).max().map_or(0, |v| v + 1);
    let mut at = vec![usize::MAX; most];
    for v in own.iter().flat_map(|&t| tris[t]) {
        at[v] = 0;
    }
    let used: Vec<usize> = (0..most).filter(|&v| at[v] == 0).collect();
    for (i, &v) in used.iter().enumerate() {
        at[v] = i;
    }
    let local = own.iter().map(|&t| tris[t].map(|v| at[v])).collect();
    (used, local)
}

/// One solid meshed over its surface: `boundary ++ interior` points.
#[derive(Clone)]
struct Mesh {
    points: Vec<[f64; 3]>,
    n_boundary: usize,
    /// In half the space of the usual indices, as every solid's are held at once.
    tets: Vec<[u32; 4]>,
}

/// A refinement of a [`Shared`] surface, with the input triangle each of its
/// triangles is part of.
#[derive(Clone, PartialEq)]
struct Refined {
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    parent: Vec<usize>,
    /// The solids with walls too thin for the edges they were given.
    too_thin: Vec<usize>,
}

/// The latest attempt at a solid: the surface it was over, and its mesh or why
/// there is none.
struct Attempt {
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    conforming: bool,
    mesh: Result<Mesh>,
}

/// Solids to mesh over one shared surface.
struct Shared<'a> {
    vertices: &'a [[f64; 3]],
    triangles: &'a [[usize; 3]],
    /// Each triangle's surface: edges are only flipped within one.
    labels: &'a [usize],
    /// Each solid's triangles and target edge length.
    solids: Vec<(&'a [usize], f64)>,
    /// Which of the solids each triangle bounds.
    bounds: Vec<Vec<usize>>,
    /// The solids whose surface is split until a Delaunay mesh contains it,
    /// which leaves nothing to recover: those that cannot be meshed otherwise.
    conforming: Vec<bool>,
    /// The share of its target edge length each triangle is split to.
    split: Vec<f64>,
    /// The solids whose thin walls are split finer.
    thin: Vec<bool>,
    /// Whether the triangles that did not match have been split finer. Once
    /// is often enough, and more adds more tets than conforming does.
    finer: bool,
    attempts: Vec<Option<Attempt>>,
    /// Why each solid was first refused.
    refused: Vec<Option<MesherError>>,
    /// The last surface made to conform, with the one it was refined from and
    /// the solids it conforms on: the next goes on from it if it can.
    conformed: Option<(Refined, Vec<bool>, Refined)>,
    /// The Delaunay mesh of each solid's vertices the last surface was made to
    /// conform with, until the solid is meshed from it.
    delaunay: Vec<Mutex<Option<Delaunay3D>>>,
}

impl<'a> Shared<'a> {
    fn new(
        vertices: &'a [[f64; 3]],
        triangles: &'a [[usize; 3]],
        labels: &'a [usize],
        solids: Vec<(&'a [usize], f64)>,
        thin: Vec<bool>,
    ) -> Self {
        let mut bounds = vec![Vec::new(); triangles.len()];
        for (s, (own, _)) in solids.iter().enumerate() {
            for &t in *own {
                bounds[t].push(s);
            }
        }
        let n = solids.len();
        Self {
            vertices,
            triangles,
            labels,
            solids,
            bounds,
            conforming: vec![false; n],
            split: vec![1.0; triangles.len()],
            thin,
            finer: false,
            attempts: (0..n).map(|_| None).collect(),
            refused: vec![None; n],
            conformed: None,
            delaunay: (0..n).map(|_| Mutex::new(None)).collect(),
        }
    }

    /// Each solid's triangles in a refinement of the surface.
    fn owned(&self, parent: &[usize]) -> Vec<Vec<usize>> {
        let mut own = vec![Vec::new(); self.solids.len()];
        for (t, &p) in parent.iter().enumerate() {
            for &s in &self.bounds[p] {
                own[s].push(t);
            }
        }
        own
    }

    /// The finest target edge length of the solids triangle `t` bounds.
    fn finest(&self, t: usize) -> f64 {
        (self.bounds[t].iter())
            .map(|&s| self.solids[s].1)
            .fold(f64::INFINITY, f64::min)
    }

    /// The surface with its long edges split, the finest target winning.
    fn split_long_edges(&self) -> Refined {
        let targets: Vec<f64> = (0..self.triangles.len())
            .map(|t| self.finest(t) * self.split[t])
            .collect();
        let (vertices, triangles, parent) =
            refine_boundary(self.vertices, self.triangles, &targets, self.labels);
        let refined = Refined {
            vertices,
            triangles,
            parent,
            too_thin: Vec::new(),
        };
        if !self.thin.contains(&true) {
            return refined;
        }
        self.split_thin_walls(refined, &targets)
    }

    /// That surface, split at `targets`, with its edges on thin walls split further. The
    /// thickness is taken from it, as a triangle of the input may span the whole of a solid.
    fn split_thin_walls(&self, refined: Refined, targets: &[f64]) -> Refined {
        let targets: Vec<f64> = refined.parent.iter().map(|&p| targets[p]).collect();
        let mut thickness = vec![f64::INFINITY; targets.len()];
        for (own, _) in (self.owned(&refined.parent).iter().zip(&self.thin)).filter(|(_, t)| **t) {
            let surface: Vec<[usize; 3]> = own.iter().map(|&t| refined.triangles[t]).collect();
            let behind = thin_walls::thicknesses(&refined.vertices, &surface);
            for (&t, h) in own.iter().zip(behind) {
                thickness[t] = thickness[t].min(h);
            }
        }
        let wanted: Vec<f64> = (thickness.iter().zip(&refined.parent))
            .map(|(h, &p)| {
                (EDGE_TO_THICKNESS * h / mesh_improve::SPLIT_FACTOR)
                    .max(LEAST_IN_THIN * self.finest(p))
            })
            .collect();
        let areas: Vec<f64> = (refined.triangles.iter())
            .map(|t| {
                let [a, b, c] = t.map(|v| refined.vertices[v]);
                let n = cross(sub(b, a), sub(c, a));
                dot(n, n).sqrt() / 2.0
            })
            .collect();
        let most = MOST_FOR_THIN.max(GROWTH_FOR_THIN * areas.len());
        let targets = thin_walls::affordable(&areas, &targets, &wanted, most as f64);
        let too_thin = (self
            .owned(&refined.parent)
            .iter()
            .zip(&self.thin)
            .enumerate())
        .filter(|(_, (own, thin))| {
            let area: f64 = own.iter().map(|&t| areas[t]).sum();
            let flat: f64 = (own.iter())
                .filter(|&&t| mesh_improve::SPLIT_FACTOR * targets[t] > FLAT_AT * thickness[t])
                .map(|&t| areas[t])
                .sum();
            **thin && flat > MOSTLY_FLAT * area
        })
        .map(|(s, _)| s)
        .collect();
        let labels: Vec<usize> = refined.parent.iter().map(|&p| self.labels[p]).collect();
        let (vertices, triangles, parent) =
            refine_boundary(&refined.vertices, &refined.triangles, &targets, &labels);
        Refined {
            vertices,
            triangles,
            parent: parent.into_iter().map(|p| refined.parent[p]).collect(),
            too_thin,
        }
    }

    /// Leave the thin walls of every solid at its target edge length, and start again from there.
    /// False if they all are already.
    fn leave_thin_walls(&mut self) -> bool {
        let any = self.thin.contains(&true);
        if any {
            self.thin.fill(false);
            self.conforming.fill(false);
            self.split.fill(1.0);
            self.finer = false;
            self.conformed = None;
        }
        any
    }

    /// The surface refined as every solid asks, or `None` if it does not come
    /// to conform.
    fn refine(&mut self) -> Option<Refined> {
        let base = self.split_long_edges();
        let conform = self.conforming.clone();
        if !conform.contains(&true) {
            return Some(base);
        }
        let (from, known) = match self.conformed.take() {
            Some((b, on, last)) if b == base && on.iter().zip(&conform).all(|(a, b)| a <= b) => {
                (last, on)
            }
            _ => (base.clone(), vec![false; conform.len()]),
        };
        let owned = self.owned(&from.parent);
        let which: Vec<usize> = (0..conform.len()).filter(|&s| conform[s]).collect();
        let solids: Vec<&[usize]> = which.iter().map(|&s| owned[s].as_slice()).collect();
        let known: Vec<bool> = which.iter().map(|&s| known[s]).collect();
        let labels: Vec<usize> = from.parent.iter().map(|&p| self.labels[p]).collect();
        let conforming = conforming_surface::conforming_surface(
            &from.vertices,
            &from.triangles,
            &labels,
            &solids,
            &known,
        )?;
        for (&s, delaunay) in which.iter().zip(conforming.delaunay) {
            self.delaunay[s] = Mutex::new(delaunay);
        }
        let refined = Refined {
            vertices: conforming.vertices,
            triangles: conforming.triangles,
            parent: (conforming.parent.into_iter())
                .map(|p| from.parent[p])
                .collect(),
            too_thin: base.too_thin.clone(),
        };
        self.conformed = Some((base, conform, refined.clone()));
        Some(refined)
    }

    /// Mesh solid `s` over its triangles `own`, unless that was tried before.
    fn attempt(&self, s: usize, refined: &Refined, own: &[usize]) -> Option<Attempt> {
        let (used, triangles) = localise(&refined.triangles, own);
        let vertices: Vec<[f64; 3]> = used.iter().map(|&v| refined.vertices[v]).collect();
        let conforming = self.conforming[s];
        let delaunay = (self.delaunay[s].lock())
            .expect("no thread panics holding it")
            .take();
        let tried = self.attempts[s].as_ref().is_some_and(|a| {
            a.conforming == conforming && a.vertices == vertices && a.triangles == triangles
        });
        if tried {
            return None;
        }
        let mesh = mesh_over(
            &vertices,
            &triangles,
            self.solids[s].1,
            conforming,
            delaunay,
        );
        Some(Attempt {
            vertices,
            triangles,
            conforming,
            mesh,
        })
    }

    /// Mesh every solid, refining the surface until they all can be. `None`
    /// when one cannot, which `refused` says why.
    fn mesh(&mut self) -> Option<Refined> {
        loop {
            let Some(refined) = self.refine() else {
                if self.leave_thin_walls() {
                    continue;
                }
                return None;
            };
            if refined.triangles.len() >= LARGE {
                crate::memory::release_freed_memory();
            }
            let mut again = false;
            let mut given_up = false;
            let owned = self.owned(&refined.parent);
            for batch in batches(&owned) {
                let tried: Vec<(usize, Attempt)> = (batch.par_iter())
                    .filter_map(|&s| {
                        let attempt = self.attempt(s, &refined, &owned[s])?;
                        Some((s, attempt))
                    })
                    .collect();
                for (s, attempt) in tried {
                    if let Err(e) = &attempt.mesh {
                        let conforming = attempt.conforming;
                        log::info!("    [vol] refused (surface conforming: {conforming}): {e}");
                        self.refused[s].get_or_insert_with(|| e.clone());
                    }
                    self.attempts[s] = Some(attempt);
                }
                if batch.iter().map(|&s| owned[s].len()).sum::<usize>() >= LARGE {
                    crate::memory::release_freed_memory();
                }
                for &s in &batch {
                    if self.attempts[s].as_ref().is_some_and(|a| a.mesh.is_err()) {
                        // Conforming comes first, then doing without shorter edges in its thin
                        // walls.
                        if !self.conforming[s] {
                            self.conforming[s] = true;
                        } else if std::mem::take(&mut self.thin[s]) {
                            self.conforming[s] = false;
                        } else {
                            given_up = true;
                        }
                        again = true;
                    }
                }
                if given_up {
                    break;
                }
            }
            if given_up {
                if self.leave_thin_walls() {
                    continue;
                }
                return None;
            }
            if !again {
                return Some(refined);
            }
        }
    }

    /// The meshes, once [`Self::mesh`] has made them all.
    fn meshes(&self) -> Vec<&Mesh> {
        self.attempts
            .iter()
            .map(|a| {
                a.as_ref()
                    .and_then(|a| a.mesh.as_ref().ok())
                    .expect("meshed")
            })
            .collect()
    }

    /// Refine the surfaces whose tets do not match these triangles: first
    /// splitting the triangles themselves finer, then until the surface
    /// conforms on both sides. False if that is all done.
    fn refine_between(&mut self, unmatched: &[usize]) -> bool {
        let mut between: Vec<usize> = unmatched
            .iter()
            .flat_map(|&t| self.bounds[t].iter().copied())
            .collect();
        between.sort_unstable();
        between.dedup();
        if !self.finer && !between.iter().any(|&s| self.conforming[s]) {
            self.finer = true;
            for &t in &unmatched.iter().copied().collect::<HashSet<usize>>() {
                // Half the length it is split to, or has if that is less.
                let [a, b, c] = self.triangles[t].map(|v| self.vertices[v]);
                let longest_sq = [(a, b), (b, c), (c, a)]
                    .map(|(p, q)| predicates3d::dist_sq_3d(p, q))
                    .into_iter()
                    .fold(0.0, f64::max);
                let limit = mesh_improve::SPLIT_FACTOR * self.finest(t);
                self.split[t] = (longest_sq.sqrt() / limit).min(self.split[t]) / 2.0;
            }
            return true;
        }
        let more = between.iter().any(|&s| !self.conforming[s]);
        between.iter().for_each(|&s| self.conforming[s] = true);
        more
    }
}

/// The longest edge in a thin wall, in thicknesses of it. The least dihedral angle of a tet that
/// spans the wall goes down as this goes up: few are under 10 degrees at 6, and many at 10.
pub const EDGE_TO_THICKNESS: f64 = 6.0;

/// Most tets are flat in a wall whose edges are more than this many times its thickness.
const FLAT_AT: f64 = 10.0;

/// The share of a solid's surface that has to be on such walls for it to be reported. One that
/// tapers to a sharp edge has a little.
const MOSTLY_FLAT: f64 = 0.1;

/// The shortest target edge length a thin wall is given, as a share of the solid's.
const LEAST_IN_THIN: f64 = 0.1;

/// Triangles that shorter edges in thin walls may bring the surface to, whatever it had.
const MOST_FOR_THIN: usize = 200_000;

/// How many times the triangles it had they may bring a larger surface to.
const GROWTH_FOR_THIN: usize = 2;

/// Most triangles of the solids meshed at once, unless one has more by itself. It is what bounds
/// the memory they take.
const AT_ONCE: usize = 2_500_000;

/// Triangles of a batch after which the memory it freed is given back.
const LARGE: usize = 200_000;

/// The solids in batches to mesh at once, the largest first, given their triangles.
fn batches(owned: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..owned.len()).collect();
    order.sort_by_key(|&s| (std::cmp::Reverse(owned[s].len()), s));
    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut size = usize::MAX;
    for s in order {
        size = size.saturating_add(owned[s].len());
        if size > AT_ONCE {
            batches.push(Vec::new());
            size = owned[s].len();
        }
        if let Some(batch) = batches.last_mut() {
            batch.push(s);
        }
    }
    batches
}

/// Mesh one solid over a surface, refusing tets that do not match it.
///
/// Over a `conforming` surface there is nothing to recover, from points that
/// leave its triangles whole. `delaunay` is the Delaunay mesh it conforms with,
/// if it is made.
fn mesh_over(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    target_edge_length: f64,
    conforming: bool,
    delaunay: Option<Delaunay3D>,
) -> Result<Mesh> {
    let input = VolumeInputRef {
        boundary_vertices: vertices,
        boundary_triangles: triangles,
        target_edge_length,
    };
    let interior =
        bcc::generate_bcc_interior_points(vertices, triangles, target_edge_length, BCC_CLEARANCE);
    let mut carve_note = None;
    let mut carved = |interior: &[[f64; 3]], delaunay| {
        let points = [vertices, interior].concat();
        mesh_volume_conforming(&input, &points, vertices.len(), delaunay, &mut carve_note)
    };
    let output = if conforming {
        let (interior, delaunay) =
            conforming_surface::compatible_interior(vertices, triangles, interior, delaunay);
        // The surface alone is known to conform, if they do not all fit.
        carved(&interior, Some(delaunay)).or_else(|| carved(&[], None))
    } else {
        carved(&interior, None)
    };
    let Some(output) = output else {
        let note = carve_note.unwrap_or_default();
        return Err(MesherError::MeshingFailed(format!(
            "the solid's surface could not be recovered in its tets ({note}), and refining it did \
             not help. Mesh this solid surface-only, or try another target_edge_length or a finer \
             surface mesh"
        )));
    };
    let points = output.all_vertices(vertices);

    // Every face bounding the tets must lie on the boundary. What is left when
    // the carve recovers its facets only in part has faces inside the volume or cut across them:
    // transport meets a surface the tets do not present, and the conformal
    // repair between solids cannot close it.
    let (off, bounding) = faces_off_boundary(&points, &output.tetrahedra, triangles);
    if off > 0 {
        let cause = match carve_note {
            Some(note) => format!("The conforming carve could not recover the surface ({note})"),
            // Recovered, so the faces are those of holes: flat tets that no
            // flip could take out were dropped (see `mesh_improve`).
            None => "The conforming carve recovered the surface, but tets of no volume that \
                     could not be flipped away were dropped, leaving holes"
                .into(),
        };
        return Err(MesherError::MeshingFailed(format!(
            "{off} of the {bounding} faces bounding this solid's tets lie off its surface, so \
             its tets are not conformal with it. {cause}, and refining its surface did not \
             help. Mesh this solid surface-only, or try another target_edge_length or a finer \
             surface mesh"
        )));
    }

    // Positive orientation, checked at the one point every path goes through:
    // a silently inverted mesh is not something to discover in a transport
    // run, and this is about 15 ns a tet.
    if let Some((idx, signed)) = output.first_non_positive_tet(vertices) {
        return Err(MesherError::MeshingFailed(format!(
            "tet {idx} of {} is not positively oriented (signed volume {signed:e}). \
             Every tet must have positive signed volume: transport reads \
             face normals off a fixed face table that only points outward for \
             positively oriented tets, and an inverted tet makes the element walk \
             pick an entry face as its exit. This is a mesher bug",
            output.tetrahedra.len()
        )));
    }

    // The tets fill their boundary: every tally normalised over a mesh that does not is wrong by
    // as much.
    let filled = crate::volumes::tet_mesh_volume(&points, &output.tetrahedra);
    let enclosed = boundary_enclosed_volume(vertices, triangles);
    if (filled - enclosed).abs() > FILL_REFUSAL * enclosed {
        return Err(MesherError::MeshingFailed(format!(
            "the tets fill {filled:.6e} of the {enclosed:.6e} their boundary encloses \
             ({:+.3}%): the conforming carve could not recover this solid's boundary \
             exactly. Its thin or nearly coplanar features are the usual cause; a different \
             target_edge_length, or a finer surface mesh there, lets the carve succeed",
            (filled - enclosed) / enclosed * 100.0
        )));
    }
    Ok(Mesh {
        points,
        n_boundary: vertices.len(),
        tets: (output.tetrahedra.into_iter())
            .map(|t| t.map(|v| u32::try_from(v).expect("fewer than 2^32 vertices")))
            .collect(),
    })
}

/// [`mesh_volume_ref`]: one solid, bounded by the whole surface.
pub(super) fn mesh_one(
    input: VolumeInputRef<'_>,
    max_interior_points: usize,
) -> Result<VolumeOutput> {
    let (vertices, triangles) = (input.boundary_vertices, input.boundary_triangles);
    check_input(&input, max_interior_points)?;
    let own: Vec<usize> = (0..triangles.len()).collect();
    let labels = vec![0; triangles.len()];
    let solids = vec![(own.as_slice(), input.target_edge_length)];
    let mut shared = Shared::new(vertices, triangles, &labels, solids, vec![true]);
    let Some(mut refined) = shared.mesh() else {
        return Err(shared.refused[0]
            .take()
            .expect("refused before given up on"));
    };
    let mesh = shared.meshes()[0];
    // The vertices the refinement added come first among the extra ones.
    let all: Vec<usize> = (0..refined.triangles.len()).collect();
    let (used, _) = localise(&refined.triangles, &all);
    let n = refined.vertices.len();
    let tetrahedra = mesh
        .tets
        .iter()
        .map(|t| {
            t.map(|v| v as usize)
                .map(|v| used.get(v).copied().unwrap_or_else(|| n + v - used.len()))
        })
        .collect();
    let mut extra = refined.vertices.split_off(vertices.len());
    extra.extend_from_slice(&mesh.points[mesh.n_boundary..]);
    Ok(VolumeOutput {
        interior_vertices: extra,
        tetrahedra,
    })
}

/// Mesh the solids of a surface that have no tets yet, conformally with each
/// other, with those that do, and with the surface, which is refined to match.
///
/// `labels` gives each triangle's surface: no triangle returned spans two.
/// Solids share the triangles between them by index. An error names the solid
/// it is about by its index.
pub fn mesh_solids(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    labels: &[usize],
    solids: &[Solid],
) -> std::result::Result<SolidsOutput, (usize, MesherError)> {
    let cap = DEFAULT_MAX_INTERIOR_POINTS;
    mesh_solids_capped(vertices, triangles, labels, solids, cap)
}

/// [`mesh_solids`], refusing a target edge length that implies more than
/// `max_interior_points` interior points in a solid.
pub fn mesh_solids_capped(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    labels: &[usize],
    solids: &[Solid],
    max_interior_points: usize,
) -> std::result::Result<SolidsOutput, (usize, MesherError)> {
    let to_mesh: Vec<(usize, &[usize], f64)> = (solids.iter().enumerate())
        .filter_map(|(s, solid)| match solid.fill {
            Fill::ToMesh(target) => Some((s, solid.surface.as_slice(), target)),
            Fill::Meshed(_) => None,
        })
        .collect();
    for &(s, own, target) in &to_mesh {
        let (used, local) = localise(triangles, own);
        let boundary: Vec<[f64; 3]> = used.iter().map(|&v| vertices[v]).collect();
        check_input(
            &VolumeInputRef {
                boundary_vertices: &boundary,
                boundary_triangles: &local,
                target_edge_length: target,
            },
            max_interior_points,
        )
        .map_err(|e| (s, e))?;
    }

    // The tets a solid already has are cut to match triangles that are split,
    // each on its own: so no edge of those is flipped.
    let whole = beside_tets(triangles, solids);
    let first = labels.iter().max().map_or(0, |m| m + 1);
    let split_labels: Vec<usize> = labels
        .iter()
        .enumerate()
        .map(|(t, &l)| if whole[t] { first + t } else { l })
        .collect();

    let mut shared = Shared::new(
        vertices,
        triangles,
        &split_labels,
        to_mesh.iter().map(|s| (s.1, s.2)).collect(),
        vec![true; to_mesh.len()],
    );
    let mut best: Option<SolidsOutput> = None;
    while let Some(refined) = shared.mesh() {
        let (output, unmatched) = assemble(
            &refined,
            triangles,
            labels,
            &whole,
            solids,
            &shared.meshes(),
        );
        log::info!("    [vol] {} triangles unmatched", output.unmatched);
        if best.as_ref().is_none_or(|b| output.unmatched < b.unmatched) {
            let left = (to_mesh.iter().zip(&shared.thin)).filter(|(_, kept)| !**kept);
            best = Some(SolidsOutput {
                thin_as_is: left.map(|(m, _)| m.0).collect(),
                too_thin: refined.too_thin.iter().map(|&s| to_mesh[s].0).collect(),
                ..output
            });
        }
        if unmatched.is_empty() || !(shared.refine_between(&unmatched) || shared.leave_thin_walls())
        {
            break;
        }
    }
    if let Some(best) = best {
        return Ok(best);
    }

    // No one surface suits them all, so each refines its own. Their thin walls are left by now.
    shared.conforming.fill(false);
    shared.split.fill(1.0);
    let refined = shared.refine().expect("nothing has to conform");
    let own_labels: Vec<usize> = refined.parent.iter().map(|&p| split_labels[p]).collect();
    let mut meshes = Vec::new();
    for (own, &(s, _, target)) in shared.owned(&refined.parent).iter().zip(&to_mesh) {
        let solid = vec![(own.as_slice(), target)];
        let mut alone = Shared::new(
            &refined.vertices,
            &refined.triangles,
            &own_labels,
            solid,
            vec![false],
        );
        if alone.mesh().is_none() {
            return Err((
                s,
                alone.refused[0].take().expect("refused before given up on"),
            ));
        }
        meshes.push(alone.meshes()[0].clone());
    }
    let meshes: Vec<&Mesh> = meshes.iter().collect();
    let output = assemble(&refined, triangles, labels, &whole, solids, &meshes).0;
    Ok(SolidsOutput {
        thin_as_is: to_mesh.iter().map(|m| m.0).collect(),
        ..output
    })
}

/// Which triangles bound a solid that already has tets, or share an edge with
/// one that does.
fn beside_tets(triangles: &[[usize; 3]], solids: &[Solid]) -> Vec<bool> {
    let edges = |t: [usize; 3]| {
        [0, 1, 2].map(|k| {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            (a.min(b), a.max(b))
        })
    };
    let on: HashSet<(usize, usize)> = solids
        .iter()
        .filter(|s| matches!(s.fill, Fill::Meshed(_)))
        .flat_map(|s| s.surface.iter().flat_map(|&t| edges(triangles[t])))
        .collect();
    triangles
        .iter()
        .map(|&t| edges(t).iter().any(|e| on.contains(e)))
        .collect()
}

/// Put the solids' `meshes`, one for each to be meshed, over one set of
/// vertices and make them conformal. Also returns the input triangles
/// that some solid's tets do not match. The refinement of the triangles in `whole`
/// is left to the repair, which cuts the tets already there to match.
fn assemble(
    refined: &Refined,
    triangles: &[[usize; 3]],
    labels: &[usize],
    whole: &[bool],
    solids: &[Solid],
    meshes: &[&Mesh],
) -> (SolidsOutput, Vec<usize>) {
    // The surface to match, over the input's for the triangles in `whole`.
    let mut surface = Vec::with_capacity(refined.triangles.len());
    let mut origin = Vec::with_capacity(refined.triangles.len());
    let mut pieces: Vec<Vec<usize>> = vec![Vec::new(); triangles.len()];
    for (&t, &p) in refined.triangles.iter().zip(&refined.parent) {
        if whole[p] && !pieces[p].is_empty() {
            continue;
        }
        pieces[p].push(surface.len());
        surface.push(if whole[p] { triangles[p] } else { t });
        origin.push(p);
    }

    // Tet vertices are their own, apart from the surface's, and merged among
    // the solids by exact coordinates: a shared surface meets bit for bit.
    let mut vertices = refined.vertices.clone();
    let mut at: HashMap<[u64; 3], usize> = HashMap::default();
    for solid in solids {
        if let Fill::Meshed(tets) = &solid.fill {
            for &v in tets.iter().flatten() {
                at.entry(point_key(vertices[v])).or_insert(v);
            }
        }
    }
    let mut meshes = meshes.iter();
    let mut tets: Vec<Vec<[usize; 4]>> = Vec::with_capacity(solids.len());
    for solid in solids {
        tets.push(match &solid.fill {
            Fill::Meshed(tets) => tets.clone(),
            Fill::ToMesh(_) => {
                let mesh = meshes.next().expect("one mesh for each solid to mesh");
                let index: Vec<usize> = mesh
                    .points
                    .iter()
                    .map(|&p| {
                        *at.entry(point_key(p)).or_insert_with(|| {
                            vertices.push(p);
                            vertices.len() - 1
                        })
                    })
                    .collect();
                (mesh.tets.iter())
                    .map(|t| t.map(|v| index[v as usize]))
                    .collect()
            }
        });
    }

    // Repair the triangles bounding a solid, over the tets' vertices.
    let mut order: Vec<usize> = solids
        .iter()
        .flat_map(|s| s.surface.iter().flat_map(|&t| pieces[t].iter().copied()))
        .collect();
    order.sort_unstable();
    order.dedup();
    let position: HashMap<usize, usize> = order.iter().enumerate().map(|(k, &t)| (t, k)).collect();
    let before: Vec<[usize; 3]> = order
        .iter()
        // a surface vertex no tet uses keeps its own index
        .map(|&t| surface[t].map(|v| at.get(&point_key(vertices[v])).copied().unwrap_or(v)))
        .collect();
    let mut solid_tets: Vec<SolidTets> = solids
        .iter()
        .zip(tets)
        .map(|(solid, tets)| {
            let own = solid.surface.iter().flat_map(|&t| &pieces[t]);
            let surface: Vec<usize> = own.map(|t| position[t]).collect();
            SolidTets {
                tets: tets.into(),
                surface,
            }
        })
        .collect();
    let mut repaired = before.clone();
    let mut from: Vec<usize> = (0..order.len()).collect();
    let face: Vec<usize> = order.iter().map(|&t| labels[origin[t]]).collect();
    let conform = make_conformal(
        &mut vertices,
        &mut repaired,
        &mut from,
        &mut solid_tets,
        Some(&face),
    );
    // Checked against the tets themselves: the repair can leave alone what it
    // does not count as a conflict.
    let unmatched: HashSet<usize> = solid_tets
        .iter()
        .flat_map(|s| {
            let faces: HashSet<[usize; 3]> = boundary_faces(&s.tets).into_iter().collect();
            let bare = |&&t: &&usize| {
                let mut face = repaired[t];
                face.sort_unstable();
                !faces.contains(&face)
            };
            s.surface.iter().filter(bare).copied().collect::<Vec<_>>()
        })
        .collect();

    // Back to the surface's own vertices. A corner that is one of its parent's
    // is the parent's; in a flat patch it can be another triangle's.
    let mut own_vertex: HashMap<usize, usize> = HashMap::default();
    for (tet_corners, &t) in before.iter().zip(&order) {
        for (&v, &own) in tet_corners.iter().zip(&surface[t]) {
            own_vertex.entry(v).or_insert(own);
        }
    }
    let parents = unmatched.iter().map(|&t| origin[order[from[t]]]).collect();
    let mut out: Vec<Option<[usize; 3]>> = surface.iter().copied().map(Some).collect();
    for &t in &order {
        // gone if none of its patch's new triangles fell in it
        out[t] = None;
    }
    for (tri, &p) in repaired.iter().zip(&from) {
        let t = order[p];
        let tri = tri.map(|v| match before[p].iter().position(|&c| c == v) {
            Some(k) => surface[t][k],
            None => own_vertex.get(&v).copied().unwrap_or(v),
        });
        if out[t].is_none() {
            out[t] = Some(tri);
        } else {
            out.push(Some(tri));
            origin.push(origin[t]);
        }
    }
    let (triangles, parent): (Vec<_>, Vec<_>) = out
        .into_iter()
        .zip(origin.iter().copied())
        .filter_map(|(t, p)| Some((t?, p)))
        .unzip();
    (
        SolidsOutput {
            vertices,
            triangles,
            parent,
            tets: (solid_tets.into_iter())
                .map(|s| Arc::unwrap_or_clone(s.tets))
                .collect(),
            conform,
            unmatched: unmatched.len(),
            thin_as_is: Vec::new(),
            too_thin: Vec::new(),
        },
        parents,
    )
}

#[cfg(test)]
mod tests {
    use super::super::common::tube;
    use super::*;

    type TwoSolids = (Vec<[f64; 3]>, Vec<[usize; 3]>, Vec<usize>, [Vec<usize>; 2]);

    /// A pipe and the fluid in it, which shares the pipe's inner wall: of the
    /// eight triangles `tube` makes each facet, the third and fourth. The wall
    /// is labelled 1, the fluid's caps 2 and 3.
    fn pipe_and_fluid(inner: f64, outer: f64, length: f64, n: usize) -> TwoSolids {
        let (mut v, mut t) = tube(inner, outer, length, n);
        let pipe: Vec<usize> = (0..t.len()).collect();
        let on_wall = |i: &usize| matches!(i % 8, 2 | 3);
        let mut labels: Vec<usize> = pipe.iter().map(|i| on_wall(i) as usize).collect();
        let mut fluid: Vec<usize> = pipe.iter().copied().filter(on_wall).collect();
        for (label, ring, z) in [(2, n, 0.0), (3, 3 * n, length)] {
            for i in 0..n {
                fluid.push(t.len());
                t.push([ring + i, ring + (i + 1) % n, v.len()]);
                labels.push(label);
            }
            v.push([0.0, 0.0, z]);
        }
        (v, t, labels, [pipe, fluid])
    }

    /// The faces only one of `tets` has.
    fn outside(tets: &[[usize; 4]]) -> HashSet<[usize; 3]> {
        conform::boundary_faces(tets).into_iter().collect()
    }

    fn assert_matched(out: &SolidsOutput, labels: &[usize], expected: [f64; 2]) {
        assert_eq!(out.unmatched, 0);
        for (tets, expected) in out.tets.iter().zip(expected) {
            let filled = total_volume(&out.vertices, tets);
            assert!((filled - expected).abs() < 1e-9 * expected, "{filled}");
        }
        let wall = out.parent.iter().filter(|&&p| labels[p] == 1).count();
        let [pipe, fluid] = [0, 1].map(|s| outside(&out.tets[s]));
        // No face inside a solid is left without its other tet either.
        let caps = out.parent.iter().filter(|&&p| labels[p] > 1).count();
        assert_eq!(pipe.len(), out.triangles.len() - caps);
        assert_eq!(fluid.len(), wall + caps);
        assert_eq!(pipe.intersection(&fluid).count(), wall);
    }

    fn volumes(inner: f64, outer: f64, length: f64, n: usize) -> [f64; 2] {
        let polygon = |r: f64| {
            let n = n as f64;
            0.5 * n * r * r * (2.0 * std::f64::consts::PI / n).sin() * length
        };
        [polygon(outer) - polygon(inner), polygon(inner)]
    }

    /// The pipe is refined until it can be meshed, and the fluid is meshed
    /// over the same wall.
    #[test]
    fn a_thin_pipe_and_its_fluid_share_their_refined_wall() {
        let (v, t, labels, [pipe, fluid]) = pipe_and_fluid(0.9, 1.0, 12.0, 12);
        let solids = [pipe, fluid].map(|surface| Solid {
            surface,
            fill: Fill::ToMesh(3.0),
        });
        let out = mesh_solids(&v, &t, &labels, &solids).expect("both mesh");
        let expected = volumes(0.9, 1.0, 12.0, 12);
        assert_matched(&out, &labels, expected);
        for (s, solid) in solids.iter().enumerate() {
            let mesh = out.solid(s, &t, &solid.surface);
            let filled = total_volume(&mesh.vertices, &mesh.tets);
            assert!((filled - expected[s]).abs() < 1e-9 * expected[s]);
            let corners = |t: &[usize; 3], v: &[[f64; 3]]| t.map(|i| v[i]);
            let given = solid.surface.iter().map(|&i| corners(&t[i], &v));
            let own = &mesh.vertices[..mesh.n_boundary];
            assert!(given.eq(mesh.boundary.iter().map(|t| corners(t, own))));
        }
    }

    /// Tets already there are cut to match a wall refined for a new solid.
    #[test]
    fn a_solid_meshed_later_matches_the_tets_already_there() {
        let (v, t, labels, [pipe, fluid]) = pipe_and_fluid(0.9, 1.0, 12.0, 12);
        let alone = [Solid {
            surface: fluid.clone(),
            fill: Fill::ToMesh(3.0),
        }];
        let first = mesh_solids(&v, &t, &labels, &alone).expect("fluid meshes");
        let own = |solid: &[usize]| -> Vec<usize> {
            (0..first.parent.len())
                .filter(|&i| solid.contains(&first.parent[i]))
                .collect()
        };
        let solids = [
            Solid {
                surface: own(&pipe),
                fill: Fill::ToMesh(3.0),
            },
            Solid {
                surface: own(&fluid),
                fill: Fill::Meshed(first.tets[0].clone()),
            },
        ];
        let labels: Vec<usize> = first.parent.iter().map(|&p| labels[p]).collect();
        let out =
            mesh_solids(&first.vertices, &first.triangles, &labels, &solids).expect("pipe meshes");
        assert_matched(&out, &labels, volumes(0.9, 1.0, 12.0, 12));
    }

    /// A plate of `size` from the origin as one solid, its surface a label a side, at a target of 4.
    fn plate(size: [f64; 3]) -> std::result::Result<SolidsOutput, (usize, MesherError)> {
        let v: Vec<[f64; 3]> = (0..8)
            .map(|i| [i & 1, i >> 1 & 1, i >> 2].map(|x| x as f64))
            .map(|p| std::array::from_fn(|k| p[k] * size[k]))
            .collect();
        let quads = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let t: Vec<[usize; 3]> = (quads.iter())
            .flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]])
            .collect();
        let labels: Vec<usize> = (0..12).map(|t| t / 2).collect();
        let surface = (0..12).collect();
        mesh_solids(
            &v,
            &t,
            &labels,
            &[Solid {
                surface,
                fill: Fill::ToMesh(4.0),
            }],
        )
    }

    /// The share of tets with a dihedral angle under 10 degrees.
    fn flat(out: &SolidsOutput) -> f64 {
        let least = 10f64.to_radians().sin().powi(2);
        let tets = &out.tets[0];
        let flat = tets
            .iter()
            .filter(|t| slivers::quality(corners(&out.vertices, t)) < least);
        flat.count() as f64 / tets.len() as f64
    }

    #[test]
    fn a_thin_plate_has_no_flat_tets() {
        for (height, most) in [(0.4, 10_000), (0.1, 100_000)] {
            let out = plate([40.0, 40.0, height]).unwrap();
            assert!(flat(&out) < 0.01, "{height}: {}", flat(&out));
            assert!(out.tets[0].len() < most, "{height}: {}", out.tets[0].len());
            assert_eq!((out.unmatched, out.thin_as_is.len()), (0, 0));
            assert!(out.too_thin.is_empty());
            let filled = total_volume(&out.vertices, &out.tets[0]);
            assert!((filled - 1600.0 * height).abs() < 1e-9, "{filled}");
        }
    }

    #[test]
    fn a_plate_too_thin_for_its_target_is_reported() {
        assert_eq!(plate([40.0, 40.0, 0.02]).unwrap().too_thin, [0]);
    }

    #[test]
    fn a_thick_plate_keeps_its_target_edge_length() {
        let out = plate([40.0, 40.0, 4.0]).unwrap();
        assert!(out.triangles.len() < 1000, "{}", out.triangles.len());
    }

    /// An error is about the solid that caused it.
    #[test]
    fn a_refused_solid_is_named() {
        let (v, t, labels, [pipe, fluid]) = pipe_and_fluid(0.9, 1.0, 2.0, 12);
        let solids = [(pipe, 1.0), (fluid, 1e-6)].map(|(surface, target)| Solid {
            surface,
            fill: Fill::ToMesh(target),
        });
        let (solid, error) = mesh_solids(&v, &t, &labels, &solids).expect_err("too fine");
        assert_eq!(solid, 1, "{error}");
    }
}
