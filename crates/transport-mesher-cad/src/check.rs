//! Checking the mesh against the CAD.

use std::collections::HashMap;

use rayon::prelude::*;
use springrep::geom::Surface;
use springrep::math::Vec3;
use springrep::measure;
use transport_mesher::self_intersection::SelfIntersection;

use super::surface::SurfaceMesh;
use super::topology::Topology;
use super::{CadModel, FLAT_REL_TOL};

impl CadModel {
    /// Faces with facets folded against the CAD, as `{face_id: count}`.
    ///
    /// Every face's facets are wound along its surface's parametric normal. A facet is folded
    /// when it faces against that normal at each of its three vertices and at its middle, all
    /// taken at the parameters it was triangulated at. A facet spanning a bend it does not
    /// resolve faces against the normal at some of these points but not all, and a point where
    /// the normal vanishes (a sphere's pole) faces neither way.
    pub(super) fn find_folds(&self, topo: &Topology, mesh: &SurfaceMesh) -> HashMap<u32, usize> {
        let folded: Vec<u32> = (0..mesh.triangles.len())
            .into_par_iter()
            .filter_map(|t| {
                let fid = mesh.triangle_face_ids[t];
                let f = &topo.faces[fid as usize - 1];
                let surface = &self.parts[f.part].face(f.face).surface;
                let [a, b, c] = mesh.triangles[t].map(|k| mesh.vertices[k as usize]);
                let n = Vec3::new(
                    (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
                    (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
                    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]),
                );
                let longest = [(a, b), (b, c), (c, a)]
                    .map(|(p, q)| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>())
                    .into_iter()
                    .fold(0.0, f64::max);
                if n.dot(n) <= (FLAT_REL_TOL * longest).powi(2) {
                    return None;
                }
                let uv = mesh.triangle_uvs[t].map(|q| q.map(f64::from));
                let against = |q: [f64; 2]| n.dot(parametric_normal(surface, q)) < 0.0;
                let folded = if f.planar {
                    against(uv[0])
                } else {
                    let middle = [0, 1].map(|k| (uv[0][k] + uv[1][k] + uv[2][k]) / 3.0);
                    against(middle) && uv.into_iter().all(against)
                };
                folded.then_some(fid)
            })
            .collect();
        let mut count = HashMap::new();
        for fid in folded {
            *count.entry(fid).or_insert(0) += 1;
        }
        count
    }

    /// The mesh against the exact CAD: every face's area, every solid's volume, and every
    /// solid's boundary closed. The allowances grow with the deflection asked for, so a coarse
    /// mesh of a small part passes; a solid whose mesh encloses next to nothing has collapsed
    /// whatever the deflection.
    pub(super) fn check_fidelity(
        &self,
        topo: &Topology,
        mesh: &SurfaceMesh,
        solid_faces: &[(u32, Vec<i64>)],
        reversed: &HashMap<(u32, i64), bool>,
        lin: &[f64],
    ) -> Vec<String> {
        let mut problems = Vec::new();
        let mut area: HashMap<u32, f64> = HashMap::new();
        let mut signed: HashMap<u32, f64> = HashMap::new();
        let mut tris_of: HashMap<u32, Vec<[u32; 3]>> = HashMap::new();
        for (t, &f) in mesh.triangles.iter().zip(&mesh.triangle_face_ids) {
            let [a, b, c] = t.map(|i| mesh.vertices[i as usize]);
            *area.entry(f).or_default() += 0.5 * cross_sq(&[a, b, c], &[0, 1, 2]).sqrt();
            let bxc = [
                b[1] * c[2] - b[2] * c[1],
                b[2] * c[0] - b[0] * c[2],
                b[0] * c[1] - b[1] * c[0],
            ];
            *signed.entry(f).or_default() += (a[0] * bxc[0] + a[1] * bxc[1] + a[2] * bxc[2]) / 6.0;
            tris_of.entry(f).or_default().push(*t);
        }
        for (i, f) in topo.faces.iter().enumerate() {
            let fid = i as u32 + 1;
            if f.area <= 0.0 {
                continue;
            }
            let tolerance = f
                .owners
                .iter()
                .map(|o| lin[o.0 as usize - 1])
                .fold(f64::INFINITY, f64::min);
            let got = area.get(&fid).copied().unwrap_or(0.0);
            let allowed = (4.0 * tolerance / f.area.sqrt()).max(0.02);
            let rel = (got - f.area).abs() / f.area;
            if rel > allowed {
                problems.push(format!(
                    "face {fid} of {}: mesh area {got:.6} vs CAD {:.6} ({:.1}% off, allowed \
                     {:.1}%)",
                    self.name(f.owners[0].0),
                    f.area,
                    rel * 100.0,
                    allowed * 100.0
                ));
            }
        }
        for (sid, fids) in solid_faces {
            let cad = measure::volume(&self.parts[*sid as usize - 1]);
            let tolerance = lin[*sid as usize - 1];
            let mut total = 0.0;
            let mut area_sum = 0.0;
            let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
            for &f in fids {
                let flip = reversed.get(&(*sid, f)).copied().unwrap_or(false);
                let f = f as u32;
                total += if flip { -1.0 } else { 1.0 } * signed.get(&f).copied().unwrap_or(0.0);
                area_sum += area.get(&f).copied().unwrap_or(0.0);
                for t in tris_of.get(&f).map(Vec::as_slice).unwrap_or(&[]) {
                    for k in 0..3 {
                        let (u, v) = (t[k], t[(k + 1) % 3]);
                        *edges.entry((u.min(v), u.max(v))).or_default() += 1;
                    }
                }
            }
            let open = edges.values().filter(|&&n| n != 2).count();
            if open > 0 {
                problems.push(format!(
                    "{}: its surface is open along {open} mesh edge(s): transport loses \
                     particles that cross there",
                    self.name(*sid)
                ));
            }
            if cad <= 0.0 {
                continue;
            }
            if total.abs() < 0.01 * cad {
                problems.push(format!(
                    "{}: collapsed, its mesh encloses {total:.3} of its CAD volume of {cad:.6}",
                    self.name(*sid)
                ));
                continue;
            }
            if total < 0.0 {
                problems.push(format!(
                    "{}: mesh volume {total:.6} vs CAD {cad:.6} is negative: its surfaces cross, \
                     or its facets point into it",
                    self.name(*sid)
                ));
                continue;
            }
            let r_eff = 3.0 * cad / area_sum.max(1e-12);
            let allowed = (8.0 * tolerance / r_eff.max(1e-12)).max(0.02);
            let rel = (total - cad).abs() / cad;
            if rel > allowed {
                problems.push(format!(
                    "{}: mesh volume {total:.6} vs CAD {cad:.6} ({:.1}% off, allowed {:.1}%)",
                    self.name(*sid),
                    rel * 100.0,
                    allowed * 100.0
                ));
            }
        }
        problems
    }

    /// One problem per solid whose surface crosses itself: a wall thinner than the faceting whose
    /// two faces have been meshed through each other.
    pub(super) fn describe_crossings(
        &self,
        crossings: transport_mesher::Result<Vec<SelfIntersection>>,
        ang: &[f64],
    ) -> Vec<String> {
        let found = match crossings {
            Ok(found) => found,
            Err(e) => return vec![format!("the self-crossing check failed: {e}")],
        };
        found
            .into_iter()
            .map(|s| {
                let p = s.samples.first().map_or([0.0; 3], |c| c.point);
                format!(
                    "{}: its surface crosses itself ({} pairs of facets, up to {:.3} deep, \
                     near ({:.4}, {:.4}, {:.4})): a wall thinner than the faceting has had \
                     its faces meshed through each other; mesh it at an angular_tolerance \
                     tighter than {}",
                    self.name(s.solid as u32),
                    s.pairs,
                    s.max_depth,
                    p[0],
                    p[1],
                    p[2],
                    ang[s.solid - 1]
                )
            })
            .collect()
    }

    /// One problem per solid holding a face in `folds`, quoting the tolerances its faces were
    /// last meshed at.
    pub(super) fn describe_folds(
        &self,
        folds: &HashMap<u32, usize>,
        face_tol: &[(f64, f64)],
        solid_faces: &[(u32, Vec<i64>)],
    ) -> Vec<String> {
        solid_faces
            .iter()
            .filter_map(|(sid, fids)| {
                let fids: Vec<u32> = fids
                    .iter()
                    .map(|&f| f as u32)
                    .filter(|f| folds.contains_key(f))
                    .collect();
                if fids.is_empty() {
                    return None;
                }
                let count: usize = fids.iter().map(|f| folds[f]).sum();
                let faces: Vec<String> = fids
                    .iter()
                    .map(|&f| {
                        let (l, a) = face_tol[f as usize - 1];
                        format!("{f} (meshed at {l}, {a} rad)")
                    })
                    .collect();
                Some(format!(
                    "{}: {count} of its facets fold against the CAD surface they approximate, \
                     on faces {}: transport crosses them without losing a particle and scores \
                     the wrong side of them; mesh the solid at a tighter tolerance",
                    self.name(*sid),
                    faces.join(", ")
                ))
            })
            .collect()
    }
}

/// The parametric normal of a surface, not of unit length, where `p` projects onto it.
pub(super) fn normal_at(surface: &Surface, p: [f64; 3]) -> Vec3 {
    let uv = surface.project(Vec3::new(p[0], p[1], p[2]));
    parametric_normal(surface, [uv.x, uv.y])
}

/// The parametric normal of a surface, not of unit length, at its parameters `uv`.
pub(super) fn parametric_normal(surface: &Surface, [u, v]: [f64; 2]) -> Vec3 {
    let (_, du, dv) = surface.d1(u, v);
    du.cross(dv)
}

/// The squared cross product of triangle `t`'s sides.
pub(super) fn cross_sq(verts: &[[f64; 3]], t: &[usize; 3]) -> f64 {
    let [a, b, c] = t.map(|k| verts[k]);
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let x = e1[1] * e2[2] - e1[2] * e2[1];
    let y = e1[2] * e2[0] - e1[0] * e2[2];
    let z = e1[0] * e2[1] - e1[1] * e2[0];
    x * x + y * y + z * z
}
