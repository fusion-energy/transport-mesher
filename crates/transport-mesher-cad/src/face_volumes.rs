//! Keeping the CAD volume under each curved face.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use rayon::prelude::*;
use springrep::geom::{Curve, Surface};
use springrep::math::Vec3;
use springrep::measure;
use transport_mesher::face_volumes::{FaceVolumeMesh, FaceVolumeStats};

use super::check::{normal_at, parametric_normal};
use super::even::curved_both_ways;
use super::surface::{SurfaceMesh, outward};
use super::topology::Topology;
use super::{CONTACT_DEPTH, CadModel, Error, Result, solid_triangles};

/// Points along each arc of edge between two mesh vertices, for the sliver between the arc and
/// its chord, which [`enclosing`] makes good to the fourth order: to 1e-9 of a cylinder's volume.
const ARC_SAMPLES: usize = 16;
/// How far (relative to the model's size) a mesh vertex may lie from the edge point it was meshed
/// at: the point comes back from the face's surface at its parameters, not from the curve.
const EDGE_MATCH_REL_TOL: f64 = 1e-5;

/// How many times the vertices of facets that overlap step back. Each pass clears nearly all of
/// what it finds.
const STEPS_BACK: usize = 6;

/// What keeping each curved face's volume did: [`FaceVolumeStats`], the edges whose samples could
/// not be matched to a chain of mesh vertices, and the faces springrep could not integrate.
#[derive(Debug, Clone)]
pub struct FaceVolumeReport {
    pub stats: FaceVolumeStats,
    pub edges_unmatched: usize,
    pub faces_integration_failed: usize,
}

/// An edge class whose mesh vertices were found: they move along it, and its arcs close each
/// face's boundary off to the CAD.
pub(super) struct CadEdge<'a> {
    pub(super) curve: &'a Curve,
    pub(super) params: &'a [f64],
    pub(super) chain: Vec<u32>,
    pub(super) faces: Vec<u32>,
    pub(super) index: usize,
}

/// The CAD volume of a face about an apex, by the face's id and the bits of the apex.
pub(super) type FaceVolumes = HashMap<(u32, [u64; 3]), f64>;

impl CadModel {
    /// [`Self::preserve_face_volumes`] without pushing one solid into another.
    ///
    /// Solids that touch at a point or along a line, or nearly touch, lie closer together there
    /// than their vertices move. Where the move makes two meshes overlap, the vertices of the
    /// overlap are held on the CAD surface and the move made again, until none do, and the rest
    /// of each face makes up its volume.
    ///
    /// Where the facets of solids that only touch overlap whether they move or not, as those of a
    /// ring do on the wall it lies against, the vertices inside a curved face step back until they
    /// do not, by no more than the face's deflection, and are held there. Solids that overlap in
    /// the CAD, or are not imprinted, are left as they are.
    pub(super) fn move_apart(
        &self,
        topo: &Topology,
        mesh: &mut SurfaceMesh,
        face_tol: &[(f64, f64)],
        solid_faces: &[(u32, Vec<i64>)],
        touching: &mut HashMap<(usize, usize), bool>,
    ) -> Result<FaceVolumeReport> {
        let surface = mesh.vertices.clone();
        let mut start = surface.clone();
        let solids = solid_triangles(mesh, solid_faces);
        let contact = CONTACT_DEPTH * self.size();
        let overlaps = |vertices: &[[f64; 3]]| {
            transport_mesher::overlap::find_solid_overlaps(vertices, &solids, &[], contact)
        };
        let mut before: Option<HashMap<(usize, usize), f64>> = None;
        let mut held = BTreeSet::new();
        let mut volumes = FaceVolumes::new();
        let mut stepped_back = 0;
        // The mesh before any vertex steps back, to return to if that does not help.
        let mut as_it_was: Option<(Vec<[f64; 3]>, FaceVolumeReport, f64)> = None;
        loop {
            mesh.vertices.clone_from(&start);
            let report = self.preserve_face_volumes(topo, mesh, face_tol, &held, &mut volumes)?;
            let found = overlaps(&mesh.vertices);
            if found.is_empty() {
                return Ok(report);
            }
            let before = before.get_or_insert_with(|| {
                overlaps(&start)
                    .into_iter()
                    .map(|o| ((o.solid_a, o.solid_b), o.max_depth))
                    .collect()
            });
            let pushed: Vec<u32> = found
                .iter()
                .filter(|o| {
                    let depth = before.get(&(o.solid_a, o.solid_b)).copied().unwrap_or(0.0);
                    o.max_depth > 2.0 * depth
                })
                .flat_map(|o| o.vertices.iter().copied())
                .filter(|&v| mesh.vertices[v] != start[v])
                .map(|v| v as u32)
                .collect();
            if !pushed.is_empty() {
                held.extend(pushed);
                continue;
            }
            let depth = found.iter().map(|o| o.max_depth).fold(0.0, f64::max);
            let (kept, kept_report, kept_depth) =
                as_it_was.get_or_insert_with(|| (mesh.vertices.clone(), report.clone(), depth));
            let mut moved = false;
            if stepped_back < STEPS_BACK && self.imprinted() {
                stepped_back += 1;
                let pairs: Vec<(usize, usize)> = found
                    .iter()
                    .map(|o| (o.solid_a, o.solid_b))
                    .filter(|&pair| {
                        *(touching.entry(pair)).or_insert_with(|| self.only_touch(pair))
                    })
                    .collect();
                let reach = inside_a_curved_face(topo, mesh, face_tol);
                let moves = transport_mesher::overlap::step_back(
                    &mesh.vertices,
                    &solids,
                    &pairs,
                    contact,
                    |v| reach[v] > 0.0,
                );
                for (v, by) in moves {
                    let to: [f64; 3] = std::array::from_fn(|k| mesh.vertices[v][k] + by[k]);
                    let away: [f64; 3] = std::array::from_fn(|k| to[k] - surface[v][k]);
                    let far = away.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let share = (reach[v] / far).min(1.0);
                    let to = std::array::from_fn(|k| surface[v][k] + share * away[k]);
                    moved |= to != start[v];
                    start[v] = to;
                    held.insert(v as u32);
                }
            }
            if !moved {
                if depth < *kept_depth {
                    return Ok(report);
                }
                mesh.vertices.clone_from(kept);
                return Ok(kept_report.clone());
            }
        }
    }

    /// Move the vertices of `mesh` so each curved face encloses the volume of its CAD face,
    /// without adding a triangle.
    ///
    /// A chordal mesh inscribes a curved surface, so a curved solid comes out a few percent small,
    /// and a flux through it low by as much. First the vertices inside each curved edge move
    /// along its outward principal normal, all by one distance, until the polyline cuts off the
    /// arc's area; then those inside each curved face move along their normal, until its facets
    /// enclose what springrep's [`measure::face_volume`] gives, measured against the arcs its
    /// boundary spans. A vertex moves for every face it is on, so the mesh stays watertight and
    /// conformal, and none moves further than the deflection its face or edge was meshed at.
    pub(super) fn preserve_face_volumes(
        &self,
        topo: &Topology,
        mesh: &mut SurfaceMesh,
        face_tol: &[(f64, f64)],
        held: &BTreeSet<u32>,
        volumes: &mut FaceVolumes,
    ) -> Result<FaceVolumeReport> {
        let err = |e: String| Error(format!("keeping the face volumes: {e}"));
        let mut fvm = FaceVolumeMesh::new(
            mesh.vertices.clone(),
            &mesh.triangles,
            &mesh.triangle_face_ids,
        )
        .map_err(err)?;
        fvm.hold(held.iter().copied());
        let curved: Vec<u32> = fvm
            .faces()
            .iter()
            .copied()
            .filter(|&f| !topo.faces[f as usize - 1].planar)
            .collect();
        let (mut edges_unmatched, mut faces_integration_failed) = (0, 0);
        if !curved.is_empty() {
            let array = |p: Vec3| [p.x, p.y, p.z];

            // The edge classes of every face next to a curved one, with the faces each bounds. A
            // seam, which bounds its face on both sides, lies inside it and stays put.
            let mut on: BTreeMap<usize, (Vec<u32>, bool)> = BTreeMap::new();
            for fid in fvm.neighbours(&curved) {
                let f = &topo.faces[fid as usize - 1];
                let part = &self.parts[f.part];
                for &lp in &part.face(f.face).loops {
                    for &c in &part.lp(lp).coedges {
                        let k = topo.class_of[f.part][part.coedge(c).edge.index()];
                        let (faces, seam) = on.entry(k).or_default();
                        if faces.contains(&fid) {
                            *seam = true;
                        } else {
                            faces.push(fid);
                        }
                    }
                }
            }

            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for p in &mesh.vertices {
                for i in 0..3 {
                    lo[i] = lo[i].min(p[i]);
                    hi[i] = hi[i].max(p[i]);
                }
            }
            let size = (0..3).map(|i| (hi[i] - lo[i]).powi(2)).sum::<f64>().sqrt();
            let tol = EDGE_MATCH_REL_TOL * size;
            let mut edges: Vec<CadEdge> = Vec::new();
            let mut by_chain: HashMap<Vec<u32>, usize> = HashMap::new();
            for (k, (faces, seam)) in on {
                let (p, e) = topo.classes[k];
                let params = &mesh.edge_params[k];
                let Some(curve) = &self.parts[p].edge(e).curve else {
                    continue;
                };
                if seam || params.len() < 2 {
                    continue;
                }
                let points: Vec<[f64; 3]> = params.iter().map(|&t| array(curve.eval(t))).collect();
                let Some(chain) = match_chain(&fvm, &faces, &points, tol) else {
                    edges_unmatched += 1;
                    continue;
                };
                // Without the imprint, two solids that touch have an edge each where they meet,
                // and the weld can give both the same vertices: those are one edge here.
                let reversed: Vec<u32> = chain.iter().rev().copied().collect();
                if let Some(&i) = by_chain.get(&chain).or_else(|| by_chain.get(&reversed)) {
                    for f in faces {
                        if !edges[i].faces.contains(&f) {
                            edges[i].faces.push(f);
                        }
                    }
                    continue;
                }
                by_chain.insert(chain.clone(), edges.len());
                edges.push(CadEdge {
                    curve,
                    params,
                    chain,
                    faces,
                    index: 0,
                });
            }

            for e in &mut edges {
                let arcs = e
                    .params
                    .windows(2)
                    .map(|w| {
                        let at = |j: usize| {
                            let along = j as f64 / ARC_SAMPLES as f64;
                            array(e.curve.eval(w[0] + (w[1] - w[0]) * along))
                        };
                        enclosing((0..=ARC_SAMPLES).map(at).collect())
                    })
                    .collect();
                e.index = fvm.add_edge(e.chain.clone(), arcs).map_err(err)?;
            }
            for e in &edges {
                if matches!(e.curve, Curve::Line(_)) || e.chain.len() < 3 {
                    continue;
                }
                let outward: Vec<Option<[f64; 3]>> = e.params[1..e.params.len() - 1]
                    .iter()
                    .map(|&t| outward(e.curve, t))
                    .collect();
                let cap = e
                    .faces
                    .iter()
                    .map(|&f| face_tol[f as usize - 1].0)
                    .fold(f64::INFINITY, f64::min);
                fvm.move_edge(e.index, &e.faces, &outward, cap)
                    .map_err(err)?;
            }

            // Where the vertices of the surfaces that are slow to project onto lie on them.
            let slow = |f: u32| {
                let f = &topo.faces[f as usize - 1];
                let surface = &self.parts[f.part].face(f.face).surface;
                curved_both_ways(surface)
                    && !matches!(surface, Surface::Sphere(_) | Surface::Torus(_))
            };
            let mut uv_of: HashMap<(u32, [u64; 3]), [f32; 2]> = HashMap::new();
            let slow: HashSet<u32> = curved.iter().copied().filter(|&f| slow(f)).collect();
            for (t, fid) in mesh.triangle_face_ids.iter().enumerate() {
                if slow.contains(fid) {
                    for (v, uv) in mesh.triangles[t].iter().zip(mesh.triangle_uvs[t]) {
                        let p = mesh.vertices[*v as usize].map(f64::to_bits);
                        uv_of.insert((*fid, p), uv);
                    }
                }
            }
            // A face's apex depends on its edges alone, so no face waits for another to move.
            let mut apexes: Vec<(u32, [f64; 3])> = Vec::new();
            for &fid in &curved {
                if let Some(apex) = fvm.face_apex(fid).map_err(err)? {
                    apexes.push((fid, apex));
                }
            }
            let key = |fid: u32, apex: [f64; 3]| (fid, apex.map(f64::to_bits));
            let new: Vec<_> = apexes
                .par_iter()
                .filter(|&&(fid, apex)| !volumes.contains_key(&key(fid, apex)))
                .map(|&(fid, apex)| {
                    let f = &topo.faces[fid as usize - 1];
                    let at = Vec3::new(apex[0], apex[1], apex[2]);
                    let volume = measure::face_volume(&self.parts[f.part], f.face, at);
                    (key(fid, apex), volume)
                })
                .collect();
            volumes.extend(new);
            for (fid, apex) in apexes {
                // Asked again, since `move_face` finishes the last face asked for.
                fvm.face_apex(fid).map_err(err)?;
                let f = &topo.faces[fid as usize - 1];
                let part = &self.parts[f.part];
                // springrep takes the volume about the face's outward normal; the triangles are
                // wound along the surface's parametric normal, which a reversed face points
                // against.
                let mut volume = volumes[&key(fid, apex)];
                if part.face(f.face).reversed {
                    volume = -volume;
                }
                if !volume.is_finite() {
                    faces_integration_failed += 1;
                    continue;
                }
                let surface = &part.face(f.face).surface;
                let normal = |p: [f64; 3]| {
                    let n = match uv_of.get(&(fid, p.map(f64::to_bits))) {
                        Some(uv) => parametric_normal(surface, uv.map(f64::from)),
                        None => normal_at(surface, p),
                    };
                    let size = n.dot(n).sqrt();
                    (size > 0.0 && size.is_finite()).then(|| array(n * (1.0 / size)))
                };
                fvm.move_face(volume, face_tol[fid as usize - 1].0, normal)
                    .map_err(err)?;
            }
            mesh.vertices = fvm.vertices().to_vec();
        }
        Ok(FaceVolumeReport {
            stats: fvm.stats().clone(),
            edges_unmatched,
            faces_integration_failed,
        })
    }
}

/// For each vertex, how far it may step back: the deflection of the curved face of one solid that
/// it lies inside, or nothing if it is on an edge, a flat face or one that two solids share.
fn inside_a_curved_face(topo: &Topology, mesh: &SurfaceMesh, face_tol: &[(f64, f64)]) -> Vec<f64> {
    let mut face_of = vec![0; mesh.vertices.len()];
    let mut reach = vec![0.0; mesh.vertices.len()];
    for (t, &fid) in mesh.triangles.iter().zip(&mesh.triangle_face_ids) {
        let face = &topo.faces[fid as usize - 1];
        for &v in t {
            let v = v as usize;
            if face_of[v] == 0 && !face.planar && face.owners.len() == 1 {
                reach[v] = face_tol[fid as usize - 1].0;
            } else if face_of[v] != fid {
                reach[v] = 0.0;
            }
            face_of[v] = fid;
        }
    }
    reach
}

/// Points spaced evenly along a curve, those between its ends moved off it so that the
/// polyline through them encloses the area the curve does, to the fourth order in their spacing.
///
/// A chord cuts off a twelfth of the area its second difference spans. Each point makes up for
/// half of the chords beside it, and the first and last also for the half next to an end.
pub(super) fn enclosing(points: Vec<[f64; 3]>) -> Vec<[f64; 3]> {
    let last = points.len() - 1;
    let mut out = points.clone();
    for j in 1..last {
        let share = if j == 1 || j == last - 1 { 1.5 } else { 1.0 } / 12.0;
        for d in 0..3 {
            out[j][d] -= share * (points[j - 1][d] - 2.0 * points[j][d] + points[j + 1][d]);
        }
    }
    out
}

/// The mesh vertex at each of an edge's sample points, among the boundary vertices of the
/// faces it bounds: the nearest within `tol`. None unless every point has one and each two in a
/// row share a mesh edge.
pub(super) fn match_chain(
    fvm: &FaceVolumeMesh,
    faces: &[u32],
    points: &[[f64; 3]],
    tol: f64,
) -> Option<Vec<u32>> {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in points {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i] - tol);
            hi[i] = hi[i].max(p[i] + tol);
        }
    }
    let mut near = fvm.boundary_points(faces, lo, hi);
    near.sort_by(|a, b| a.1[0].total_cmp(&b.1[0]));
    let chain = points
        .iter()
        .map(|p| {
            let from = near.partition_point(|q| q.1[0] < p[0] - tol);
            near[from..]
                .iter()
                .take_while(|q| q.1[0] <= p[0] + tol)
                .map(|&(v, q)| ((0..3).map(|i| (q[i] - p[i]).powi(2)).sum::<f64>(), v))
                .filter(|&(d, _)| d <= tol * tol)
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, v)| v)
        })
        .collect::<Option<Vec<u32>>>()?;
    fvm.is_chain(&chain).then_some(chain)
}
