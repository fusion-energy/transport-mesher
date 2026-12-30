//! The triangles of every face, on edges sampled once for all the faces that share them.

use std::collections::{BTreeSet, HashMap};

use rayon::prelude::*;
use springrep::geom::Curve;
use springrep::math::Vec3;
use springrep::measure;
use springrep::topo::{Brep, FaceId};
use transport_mesher::curves::sample_curve;
use transport_mesher::flip::flip_to_delaunay;
use transport_mesher::mesher::{EdgeInput, FaceInput, MeshMode, mesh_faces_parallel};
use transport_mesher::weld::weld_vertices;

use super::check::cross_sq;
use super::even::{curved_both_ways, low_quality, remesh_evenly};
use super::plane::{
    MAX_GRID, bounds, can_twist, crossing_chords, fill_poles, interior_points, join_ends,
    snap_isolines, spacing, twist_chord,
};
use super::topology::{MeshFace, Topology};
use super::{
    CadModel, Error, MIN_TRI_CROSS_SQ, ROW_SPACING, Result, SEAM_WELD_REL_TOL, WELD_REL_TOL,
    is_flat,
};

/// A solid whose curved faces are meshed at different values is meshed no coarser than this
/// fraction of 3V/A (a measure of its thickness), so its own facets cannot sag through a thin
/// wall toward its finer ones; a solid too thin for that takes the finest values of its curved
/// faces.
const THIN_WALL_FRACTION: f64 = 0.02;
/// A curved face to be filled with tets behind is meshed again by [`remesh_evenly`] if a tenth of
/// its triangles are below this quality, 1 being equilateral.
const EVEN_QUALITY: f64 = 0.7;
/// A solid whose thickness, 2V/A, is under this many of its tets' edges is thin against them.
const THICK: f64 = 0.8;
/// The same for a solid with a face that bends tightly against its tets, such as the wall of a
/// narrow pipe: a grid on such a face is much finer along the bend than the tets behind it.
const THICK_TIGHT: f64 = 0.4;
/// The tet edge lengths, over the radius a face bends at, that count as tight. Beyond it the tets
/// are longer than the radius, and the bend sets the size of the triangles.
const TIGHT: std::ops::Range<f64> = 0.3..1.0;
/// From this many, the facets along the bend are so much narrower than the tets are long that rows
/// of a grid only get in the way, however thin the solid.
const COLUMN: f64 = 3.0;
/// How many times the edges of a face whose chords cross are sampled again, twice as finely.
const OUTLINE_REFINEMENTS: usize = 5;

/// A face's id, its vertices, its triangles and its vertices' parameters.
pub(super) type FaceTriangles = (u32, Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<[f64; 2]>);

/// The surface mesh of the parts, as triangles.
pub(super) struct SurfaceMesh {
    pub(super) vertices: Vec<[f64; 3]>,
    pub(super) triangles: Vec<[u32; 3]>,
    pub(super) triangle_face_ids: Vec<u32>,
    /// The parameters of each triangle's corners on its face's surface.
    pub(super) triangle_uvs: Vec<[[f32; 2]; 3]>,
    /// The parameters each edge class was sampled at, which are its mesh vertices.
    pub(super) edge_params: Vec<Vec<f64>>,
}

impl SurfaceMesh {
    /// Take out the triangles two faces have back to back, in pairs.
    ///
    /// Where two faces of a solid meet at a sharp edge that bends, both can lay the same triangles
    /// between the points of the edge. There is nothing between them, and four triangles meet at
    /// their sides, which no tets have. Without them the solid is closed as before, and encloses
    /// the same. `bounds` is the solids each face bounds: they have to be the same.
    pub(super) fn drop_fins(&mut self, bounds: &[Vec<u32>]) {
        let bounds = |t: usize| &bounds[self.triangle_face_ids[t] as usize - 1];
        let mut first: HashMap<[u32; 3], usize> = HashMap::with_capacity(self.triangles.len());
        let mut keep = vec![true; self.triangles.len()];
        for (t, corners) in self.triangles.iter().enumerate() {
            let mut corners = *corners;
            corners.sort_unstable();
            if let Some(other) = first.insert(corners, t)
                && keep[other]
                && bounds(other) == bounds(t)
            {
                (keep[other], keep[t]) = (false, false);
            }
        }
        if keep.iter().all(|&k| k) {
            return;
        }
        let kept = |t: &usize| keep[*t];
        let all = 0..self.triangles.len();
        self.triangle_face_ids = (all.clone().filter(kept))
            .map(|t| self.triangle_face_ids[t])
            .collect();
        self.triangle_uvs = (all.clone().filter(kept))
            .map(|t| self.triangle_uvs[t])
            .collect();
        self.triangles = all.filter(kept).map(|t| self.triangles[t]).collect();
    }
}

impl CadModel {
    /// The solids too thin for their tets to be near regular (see [`THICK`]).
    pub(super) fn thin_against_tets(&self, target: &[Option<f64>]) -> Vec<bool> {
        (self.parts.par_iter().zip(target))
            .map(|(part, h)| {
                h.is_some_and(|h| {
                    2.0 * measure::volume(part).abs() <= THICK * h * measure::area(part)
                })
            })
            .collect()
    }

    /// The solids whose surface the tet mesher splits to the size of its tets better than a grid
    /// laid on each face would: those with nothing but flat faces and straight-sided ones
    /// [cut square](cut_square), and not thin against their tets. A grid
    /// there has rows as close as the face's bend needs, across which it does not bend. Where
    /// every face is flat the grid is as good.
    ///
    /// Solids that share a face go together, as one with a grid would leave the other's faces with
    /// finely cut edges and nothing inside them. The second list is of the solids that go by
    /// themselves, whatever they touch: those that bend past [`COLUMN`].
    pub(super) fn left_to_the_filler(
        &self,
        topo: &Topology,
        target: &[Option<f64>],
    ) -> (Vec<bool>, Vec<bool>) {
        let bends: Vec<Option<f64>> = (self.parts.par_iter())
            .map(|part| (part.face_ids()).try_fold(0f64, |b, f| Some(b.max(cut_square(part, f)?))))
            .collect();
        let column = (bends.iter().zip(target))
            .map(|(bend, h)| matches!((bend, h), (Some(bend), Some(h)) if bend * h >= COLUMN))
            .collect();
        let plain: Vec<bool> = (self.parts.par_iter().zip(target).zip(&bends))
            .map(|((part, h), bend)| {
                bend.is_some_and(|bend| {
                    h.is_none_or(|h| {
                        let least = if TIGHT.contains(&(bend * h)) {
                            THICK_TIGHT
                        } else {
                            THICK
                        };
                        2.0 * measure::volume(part).abs() > least * h * measure::area(part)
                    })
                })
            })
            .collect();
        // Every solid that a chain of shared faces joins to one of `some`.
        let joined = |mut some: Vec<bool>| {
            let mut changed = true;
            while changed {
                changed = false;
                for f in &topo.faces {
                    let owners = || f.owners.iter().map(|o| o.0 as usize - 1);
                    if owners().any(|s| some[s]) {
                        for s in owners() {
                            changed |= !std::mem::replace(&mut some[s], true);
                        }
                    }
                }
            }
            some
        };
        let gridded = joined(plain.iter().map(|p| !p).collect());
        let mut curved = vec![false; self.parts.len()];
        for f in topo.faces.iter().filter(|f| !f.planar) {
            f.owners
                .iter()
                .for_each(|o| curved[o.0 as usize - 1] = true);
        }
        let plain = (joined(curved).iter().zip(gridded))
            .map(|(&curved, gridded)| curved && !gridded)
            .collect();
        (plain, column)
    }

    /// The deflection and angle of each solid, with every solid whose curved faces are meshed at
    /// different values held to a fraction of its thickness (see [`THIN_WALL_FRACTION`]).
    pub(super) fn cap_thin_solids(
        &self,
        topo: &Topology,
        lin: &[f64],
        ang: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let (mut lin, mut ang) = (lin.to_vec(), ang.to_vec());
        let mut thickness: HashMap<usize, f64> = HashMap::new();
        let mut changed = true;
        while changed {
            changed = false;
            for s in 0..self.parts.len() {
                let sid = s as u32 + 1;
                let mut curved: Vec<(f64, f64)> = Vec::new();
                let mut area = 0.0;
                for f in topo
                    .faces
                    .iter()
                    .filter(|f| f.owners.iter().any(|o| o.0 == sid))
                {
                    area += f.area;
                    if f.planar {
                        continue;
                    }
                    let v = f
                        .owners
                        .iter()
                        .fold((f64::INFINITY, f64::INFINITY), |(l, a), o| {
                            (l.min(lin[o.0 as usize - 1]), a.min(ang[o.0 as usize - 1]))
                        });
                    if !curved.contains(&v) {
                        curved.push(v);
                    }
                }
                if curved.len() < 2 {
                    continue;
                }
                let t = *thickness.entry(s).or_insert_with(|| {
                    3.0 * measure::volume(&self.parts[s]).abs() / area.max(1e-300)
                });
                let cap = THIN_WALL_FRACTION * t;
                let finest = curved.iter().map(|v| v.0).fold(f64::INFINITY, f64::min);
                let capped = if cap > finest {
                    (lin[s].min(cap), ang[s])
                } else {
                    (
                        lin[s].min(finest),
                        curved.iter().map(|v| v.1).fold(ang[s], f64::min),
                    )
                };
                if capped != (lin[s], ang[s]) {
                    (lin[s], ang[s]) = capped;
                    changed = true;
                }
            }
        }
        (lin, ang)
    }

    /// The classes of the edges whose chords, between the parameters they are sampled at, cross
    /// those of another edge of the same face, or their own.
    pub(super) fn crossed_edges(&self, topo: &Topology, params: &[Vec<f64>]) -> BTreeSet<usize> {
        (topo.faces.par_iter())
            .flat_map_iter(|f| {
                let part = &self.parts[f.part];
                let mut chords = Vec::new();
                for &lp in &part.face(f.face).loops {
                    for &c in &part.lp(lp).coedges {
                        let class = topo.class_of[f.part][part.coedge(c).edge.index()];
                        if params[class].len() < 2 {
                            continue;
                        }
                        let uv = part.coedge_uvs(c, &params[class]);
                        chords.extend(
                            uv.windows(2)
                                .map(|w| ([w[0].x, w[0].y], [w[1].x, w[1].y], class)),
                        );
                    }
                }
                crossing_chords(chords)
            })
            .collect()
    }

    /// Mesh every face at its `(deflection, angle)`, and no coarser than its `target`, and weld
    /// the faces into one surface.
    pub(super) fn mesh_surfaces(
        &self,
        topo: &Topology,
        face_tol: &[(f64, f64)],
        target: &[Option<f64>],
        even: &[bool],
    ) -> Result<SurfaceMesh> {
        // An edge is sampled once for every face on it, at the finest of their values.
        let mut edge_tol = vec![(f64::INFINITY, f64::INFINITY, f64::INFINITY); topo.classes.len()];
        // An edge of a face with a grid inside it is sampled as evenly as the grid.
        let mut on_grid = vec![false; topo.classes.len()];
        for (p, part) in self.parts.iter().enumerate() {
            for f in part.face_ids() {
                let i = topo.face_of[p][f.index()] as usize - 1;
                let (l, a) = face_tol[i];
                let h = target[i].unwrap_or(f64::INFINITY).min(self.across_twist(
                    p,
                    f,
                    topo.faces[i].area,
                    l,
                    a,
                ));
                for &lp in &part.face(f).loops {
                    for &c in &part.lp(lp).coedges {
                        let class = topo.class_of[p][part.coedge(c).edge.index()];
                        on_grid[class] |= curved_both_ways(&part.face(f).surface);
                        let t = &mut edge_tol[class];
                        *t = (t.0.min(l), t.1.min(a), t.2.min(h));
                    }
                }
            }
        }
        let sample = |class: usize, (l, a, h): (f64, f64, f64)| {
            let (p, e) = topo.classes[class];
            let edge = self.parts[p].edge(e);
            match &edge.curve {
                Some(curve) if l.is_finite() => {
                    sample_edge(curve, edge.range, l, a, h, on_grid[class])
                }
                _ => Vec::new(),
            }
        };
        let mut params: Vec<Vec<f64>> = (0..topo.classes.len())
            .into_par_iter()
            .map(|class| sample(class, edge_tol[class]))
            .collect();
        // Two edges of a face can be closer together than their chords are to them, which then
        // cross. They are sampled more finely until none do. Edges that touch in the CAD go on
        // crossing, and stay as they were.
        let mut crossed = self.crossed_edges(topo, &params);
        if !crossed.is_empty() {
            let coarse = params.clone();
            for _ in 0..OUTLINE_REFINEMENTS {
                for &class in &crossed {
                    let (l, a, h) = edge_tol[class];
                    edge_tol[class] = (0.25 * l, 0.5 * a, h);
                    params[class] = sample(class, edge_tol[class]);
                }
                crossed = self.crossed_edges(topo, &params);
                if crossed.is_empty() {
                    break;
                }
            }
            for class in crossed {
                params[class].clone_from(&coarse[class]);
            }
        }

        let (inputs, scales): (Vec<FaceInput>, Vec<[f64; 2]>) = topo
            .faces
            .par_iter()
            .enumerate()
            .map(|(i, f)| self.face_input(topo, &params, i as u64 + 1, f, face_tol[i], target[i]))
            .unzip();
        let outputs = mesh_faces_parallel(&inputs)
            .map_err(|e| Error(format!("transport-mesher could not mesh a face: {e}")))?;

        let per_face: Vec<FaceTriangles> = outputs
            .into_par_iter()
            .map(|o| {
                let i = o.face_id as usize - 1;
                let f = &topo.faces[i];
                let surface = &self.parts[f.part].face(f.face).surface;
                let [su, sv] = scales[i];
                let on_surface = |uvs: &[[f64; 2]]| -> Vec<[f64; 3]> {
                    uvs.iter()
                        .map(|&[u, v]| {
                            let p = surface.eval(u * su, v * sv);
                            [p.x, p.y, p.z]
                        })
                        .collect()
                };
                let mut uvs = o.boundary_uv_vertices;
                uvs.extend(o.interior_uv_vertices);
                let mut verts = on_surface(&uvs);
                let mut triangles = o.triangles;
                if let (Some(h), true) = (target[i], even[i]) {
                    // Where the grid's rows shrink, as towards the pole of a sphere or the tip
                    // of a cone, its triangles are thin, and the tets on them flat. A flat face
                    // has a square grid, of right-angled triangles.
                    let quality = low_quality(&verts, &triangles);
                    if (f.flat || quality < EVEN_QUALITY)
                        && let Some((even_uvs, even)) =
                            remesh_evenly(surface, &uvs, &triangles, scales[i], face_tol[i], h)
                    {
                        let even_verts = on_surface(&even_uvs);
                        if low_quality(&even_verts, &even) > quality {
                            (uvs, verts, triangles) = (even_uvs, even_verts, even);
                        }
                    }
                    // Even in its parameters, a face can leave diagonals that are not Delaunay
                    // in space, which the tet mesher would have to recover one by one.
                    flip_to_delaunay(&verts, &mut triangles, 0.25 * face_tol[i].0);
                }
                let tris: Vec<[u32; 3]> = triangles
                    .iter()
                    .filter(|t| cross_sq(&verts, t) >= MIN_TRI_CROSS_SQ)
                    .map(|t| t.map(|k| k as u32))
                    .collect();
                let uvs = uvs.iter().map(|&[u, v]| [u * su, v * sv]).collect();
                (o.face_id as u32, verts, tris, uvs)
            })
            .filter(|(_, _, t, _)| !t.is_empty())
            .collect();
        let (mut vertices, mut vertex_faces) = (Vec::new(), Vec::new());
        let (mut triangles, mut face_ids) = (Vec::new(), Vec::new());
        let mut uvs: Vec<[[f32; 2]; 3]> = Vec::new();
        for (face, verts, tris, uv) in per_face {
            uvs.extend(
                tris.iter()
                    .map(|t| t.map(|k| uv[k as usize].map(|x| x as f32))),
            );
            if let Some(p) = verts.iter().find(|p| !p.iter().all(|x| x.is_finite())) {
                return Err(Error(format!(
                    "face {face} has a vertex that is not finite: {p:?}"
                )));
            }
            let base = vertices.len() as u32;
            vertex_faces.extend(std::iter::repeat_n(face, verts.len()));
            vertices.extend(verts);
            face_ids.extend(std::iter::repeat_n(face, tris.len()));
            triangles.extend(tris.iter().map(|t| t.map(|k| k + base)));
        }
        let (vertices, triangles, kept) = weld_vertices(
            &vertices,
            &triangles,
            &vertex_faces,
            WELD_REL_TOL,
            SEAM_WELD_REL_TOL,
        );
        Ok(SurfaceMesh {
            vertices,
            triangles,
            triangle_face_ids: kept.iter().map(|&t| face_ids[t]).collect(),
            triangle_uvs: kept.iter().map(|&t| uvs[t]).collect(),
            edge_params: params,
        })
    }

    /// The longest the chords of a face's edges may be for its twist (see [`twist_chord`]), and no
    /// shorter than the finest grid would have them.
    fn across_twist(&self, p: usize, f: FaceId, area: f64, lin: f64, ang: f64) -> f64 {
        let part = &self.parts[p];
        let face = part.face(f);
        if !can_twist(&face.surface) {
            return f64::INFINITY;
        }
        let uv: Vec<[f64; 2]> = (face.loops.iter())
            .flat_map(|&lp| part.lp(lp).coedges.iter().copied())
            .filter(|&c| part.edge(part.coedge(c).edge).curve.is_some())
            .flat_map(|c| {
                let (t0, t1) = part.edge(part.coedge(c).edge).range;
                let ts: Vec<f64> = (0..=8).map(|k| t0 + (t1 - t0) * k as f64 / 8.0).collect();
                part.coedge_uvs(c, &ts)
            })
            .map(|q| [q.x, q.y])
            .collect();
        if uv.is_empty() {
            return f64::INFINITY;
        }
        let (lo, hi) = bounds(uv.iter());
        twist_chord(&face.surface, lo, hi, lin, ang).max(area.sqrt() / MAX_GRID as f64)
    }

    /// A face for transport-mesher, with the scale of each parameter its points are given in.
    ///
    /// The loops are polylines in the face's parameter plane, each edge at the parameters its
    /// class was sampled at, so every face on an edge meets the others on the same points. A
    /// plane needs nothing more. A curved face gets a grid of points inside it at the spacing its
    /// surface needs (see [`spacing`]), clear of its loops, and its parameters are given in units
    /// of that spacing, so the triangulation of the loops and the grid is as even on the surface
    /// as it is in the plane. An edge with no curve is a pole, all of it one point: it is laid
    /// along its side of the plane at the same spacing, so the grid's columns run into it.
    pub(super) fn face_input(
        &self,
        topo: &Topology,
        params: &[Vec<f64>],
        face_id: u64,
        f: &MeshFace,
        (lin, ang): (f64, f64),
        target: Option<f64>,
    ) -> (FaceInput, [f64; 2]) {
        let part = &self.parts[f.part];
        let face = part.face(f.face);
        let mut wires: Vec<Vec<EdgeInput>> = Vec::new();
        let mut poles = 0;
        for (k, &lp) in face.loops.iter().enumerate() {
            if part.is_vertex_loop(lp) {
                continue;
            }
            let mut wire = Vec::new();
            for &c in &part.lp(lp).coedges {
                let co = part.coedge(c);
                if part.edge(co.edge).curve.is_none() {
                    // Filled in below, once its neighbours' ends are known.
                    poles += 1;
                    wire.push(EdgeInput {
                        edge_id: u64::MAX - poles,
                        reversed: false,
                        uv_points: vec![],
                    });
                    continue;
                }
                let class = topo.class_of[f.part][co.edge.index()];
                let ts = &params[class];
                if ts.len() < 2 {
                    continue;
                }
                // The parameters go in the coedge's own direction, and the polyline back in the
                // edge's, which `reversed` turns round.
                let uv = if co.reversed {
                    let back: Vec<f64> = ts.iter().rev().copied().collect();
                    let mut uv = part.coedge_uvs(c, &back);
                    uv.reverse();
                    uv
                } else {
                    part.coedge_uvs(c, ts)
                };
                wire.push(EdgeInput {
                    edge_id: class as u64,
                    reversed: co.reversed,
                    uv_points: uv.iter().map(|q| [q.x, q.y]).collect(),
                });
            }
            if wire.iter().all(|e| e.uv_points.is_empty()) {
                continue;
            }
            // The first loop is the outer one.
            if k == 0 {
                wires.insert(0, wire);
            } else {
                wires.push(wire);
            }
        }
        // A plane's parameters are lengths.
        let scale = match (f.planar, target) {
            (true, None) => [1.0; 2],
            (true, Some(h)) => [h; 2],
            (false, None) => spacing(&face.surface, &wires, lin, ang, f64::INFINITY),
            (false, Some(h)) => {
                let [u, v] = spacing(&face.surface, &wires, lin, ang, h);
                [u, ROW_SPACING * v]
            }
        };
        for wire in &mut wires {
            for e in wire.iter_mut() {
                for p in &mut e.uv_points {
                    *p = [p[0] / scale[0], p[1] / scale[1]];
                }
            }
            fill_poles(wire);
            join_ends(wire);
        }
        snap_isolines(&mut wires);
        let (points, lines) = if f.planar && target.is_none() {
            Default::default()
        } else {
            interior_points(&wires, target.is_some() && !f.planar)
        };
        let mode = if points.is_empty() {
            MeshMode::Coarse
        } else {
            MeshMode::Steiner { points, lines }
        };
        let mut wires = wires.into_iter();
        let face = FaceInput {
            face_id,
            boundary_edges: wires.next().unwrap_or_default(),
            holes: wires.collect(),
            is_planar: f.planar,
            mode,
        };
        (face, scale)
    }
}

/// Whether a face is flat, or is straight one way and fills a rectangle of its parameters, as the
/// side of a cylinder between two planes does. With anything cut into it, such as the outline of
/// a smaller solid it touches, it needs vertices inside it to enclose its CAD volume.
///
/// Returns how tightly it bends, 0 for a flat face, or None for any other face.
pub(super) fn cut_square(part: &Brep, f: FaceId) -> Option<f64> {
    let face = part.face(f);
    if is_flat(&face.surface) {
        return Some(0.0);
    }
    if curved_both_ways(&face.surface) {
        return None;
    }
    let coedges: Vec<_> = (face.loops.iter())
        .flat_map(|&lp| part.lp(lp).coedges.iter().copied())
        .collect();
    // A seam, which bounds the face on both sides, cuts nothing out of it.
    let seam = |e| {
        coedges
            .iter()
            .filter(|&&c| part.coedge(c).edge == e)
            .count()
            > 1
    };
    let mut sides: Vec<Vec<[f64; 2]>> = (coedges.iter())
        .filter(|&&c| {
            let e = part.coedge(c).edge;
            part.edge(e).curve.is_some() && !seam(e)
        })
        .map(|&c| {
            let (t0, t1) = part.edge(part.coedge(c).edge).range;
            let ts: Vec<f64> = (0..=8).map(|k| t0 + (t1 - t0) * k as f64 / 8.0).collect();
            let uv = part.coedge_uvs(c, &ts);
            uv.iter().map(|p| [p.x, p.y]).collect()
        })
        .collect();
    // Each side is given in whichever turn around the surface its edge is in: bring them into one.
    let periods = [face.surface.u_period(), face.surface.v_period()];
    for i in 1..sides.len() {
        let (placed, rest) = sides.split_at_mut(i);
        for k in 0..2 {
            let Some(period) = periods[k] else { continue };
            let turn = (rest[0].iter())
                .flat_map(|p| placed.iter().flatten().map(move |q| (q[k] - p[k]) / period))
                .min_by(|a, b| (a - a.round()).abs().total_cmp(&(b - b.round()).abs()))
                .map_or(0.0, f64::round);
            rest[0].iter_mut().for_each(|p| p[k] += turn * period);
        }
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in sides.iter().flatten() {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let square = sides.iter().all(|side| {
        (0..2).any(|k| {
            let near = 1e-6 * (hi[k] - lo[k]);
            [lo[k], hi[k]]
                .iter()
                .any(|end| side.iter().all(|p| (p[k] - end).abs() <= near))
        })
    });
    if !square {
        return None;
    }
    let (mut tightest, mut bends) = (0f64, [false; 2]);
    for i in 0..9 {
        for j in 0..9 {
            let at = |i: usize, k: usize| lo[k] + (i as f64 + 0.5) / 9.0 * (hi[k] - lo[k]);
            let (u, v) = (at(i, 0), at(j, 1));
            let (_, su, sv) = face.surface.d1(u, v);
            let (suu, _, svv) = face.surface.d2(u, v);
            for (k, d, dd) in [(0, su, suu), (1, sv, svv)] {
                let speed = d.norm();
                let bend = d.cross(dd).norm() / speed.powi(3);
                tightest = tightest.max(bend);
                bends[k] |= bend * speed * (hi[k] - lo[k]) > 1e-6;
            }
        }
    }
    (tightest.is_finite() && bends != [true; 2]).then_some(tightest)
}

/// The parameters to sample an edge at, no two further apart than `longest`.
///
/// `even` spaces them evenly at the step its tightest bend needs, as [`spacing`] does the grid of
/// a face. Where the edge bends less, wider steps would leave it coarser than the grid beside it,
/// and the triangles between the two would fold over it, as along the seam of an ellipsoid near
/// its poles.
pub(super) fn sample_edge(
    curve: &Curve,
    (t0, t1): (f64, f64),
    lin: f64,
    ang: f64,
    longest: f64,
    even: bool,
) -> Vec<f64> {
    let array = |p: Vec3| [p.x, p.y, p.z];
    let params = if matches!(curve, Curve::Line(_)) {
        vec![t0, t1]
    } else {
        let mut breaks = vec![t0];
        breaks.extend(curve.breakpoints(t0, t1));
        breaks.push(t1);
        let derivatives = |t: f64| {
            let (p, d1, d2) = curve.d2(t);
            [array(p), array(d1), array(d2)]
        };
        let mut params = sample_curve(derivatives, &breaks, lin, ang);
        if even {
            let step = params
                .windows(2)
                .map(|w| w[1] - w[0])
                .fold(f64::INFINITY, f64::min)
                .max((t1 - t0) / MAX_GRID as f64);
            params = params
                .windows(2)
                .flat_map(|w| {
                    let n = ((w[1] - w[0]) / step - 1e-6).ceil().max(1.0) as usize;
                    (0..n).map(move |i| w[0] + (w[1] - w[0]) * i as f64 / n as f64)
                })
                .chain([t1])
                .collect();
        }
        params
    };
    if longest.is_infinite() {
        return params;
    }
    let mut cut = vec![params[0]];
    for w in params.windows(2) {
        let n = (curve.eval(w[0]).dist(curve.eval(w[1])) / longest)
            .ceil()
            .max(1.0) as usize;
        cut.extend((1..n).map(|i| w[0] + (w[1] - w[0]) * i as f64 / n as f64));
        cut.push(w[1]);
    }
    cut
}

/// The unit vector away from the centre of curvature of `curve` at `t`, or None where it is
/// straight.
pub(super) fn outward(curve: &Curve, t: f64) -> Option<[f64; 3]> {
    let (_, d1, d2) = curve.d2(t);
    let speed_sq = d1.dot(d1);
    let normal = d2 - d1 * (d2.dot(d1) / speed_sq);
    let length = normal.norm();
    // A NaN (a point where the curve stops) is no curvature either.
    (length / speed_sq > 1e-12).then_some([
        -normal.x / length,
        -normal.y / length,
        -normal.z / length,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangles_back_to_back_go_unless_they_bound_different_solids() {
        let mesh = || SurfaceMesh {
            vertices: vec![[0.0; 3]; 5],
            triangles: vec![[0, 1, 2], [1, 2, 3], [2, 1, 0], [1, 2, 4]],
            triangle_face_ids: vec![1, 1, 2, 2],
            triangle_uvs: vec![[[0.0; 2]; 3]; 4],
            edge_params: vec![],
        };
        let mut one = mesh();
        one.drop_fins(&[vec![1], vec![1]]);
        assert_eq!(one.triangles, [[1, 2, 3], [1, 2, 4]]);
        assert_eq!(one.triangle_face_ids, [1, 2]);
        let mut two = mesh();
        two.drop_fins(&[vec![1, 2], vec![1]]);
        assert_eq!(two.triangles.len(), 4);
    }
}
