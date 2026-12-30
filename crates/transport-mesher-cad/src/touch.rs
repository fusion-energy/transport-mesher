//! Whether any faces the imprint left apart nearly touch.

use std::collections::HashSet;

use rayon::prelude::*;
use springrep::geom::{Curve, Surface};
use springrep::math::Vec3;
use springrep::topo::{Brep, FaceId};
use springrep::{boolean, measure};

use super::CONTACT_TOLERANCE;
use super::check::parametric_normal;

/// Points each edge is tried at to find faces that nearly touch.
const TOUCH_SAMPLES: usize = 64;

/// A face the exact imprint joined to no other, for [`faces_nearly_touch`].
pub(super) struct LooseFace<'a> {
    pub(super) part: usize,
    pub(super) surface: &'a Surface,
    pub(super) reversed: bool,
    pub(super) lo: [f64; 3],
    pub(super) hi: [f64; 3],
    /// Each edge's curve with the parameters it is tried at.
    pub(super) edges: Vec<(&'a Curve, Vec<f64>)>,
    /// Its loops' sides in its parameter plane.
    pub(super) sides: Vec<([f64; 2], [f64; 2])>,
    /// Points on its edges and inside them.
    pub(super) points: Vec<Vec3>,
}

impl<'a> LooseFace<'a> {
    pub(super) fn new(p: usize, part: &'a Brep, f: FaceId) -> Self {
        let face = part.face(f);
        let (mut edges, mut sides, mut points) = (Vec::new(), Vec::new(), Vec::new());
        let (mut a, mut b) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for &lp in &face.loops {
            let mut around: Vec<[f64; 2]> = Vec::new();
            for &c in &part.lp(lp).coedges {
                let co = part.coedge(c);
                let edge = part.edge(co.edge);
                let Some(curve) = &edge.curve else { continue };
                let (t0, t1) = edge.range;
                let ts: Vec<f64> = (0..=TOUCH_SAMPLES)
                    .map(|k| t0 + (t1 - t0) * k as f64 / TOUCH_SAMPLES as f64)
                    .collect();
                points.extend(ts.iter().map(|&t| curve.eval(t)));
                let along = if co.reversed {
                    ts.iter().rev().copied().collect()
                } else {
                    ts.clone()
                };
                for uv in part.coedge_uvs(c, &along) {
                    a = [a[0].min(uv.x), a[1].min(uv.y)];
                    b = [b[0].max(uv.x), b[1].max(uv.y)];
                    around.push([uv.x, uv.y]);
                }
                edges.push((curve, ts));
            }
            let n = around.len();
            sides.extend((0..n).map(|k| (around[k], around[(k + 1) % n])));
        }
        let [lo, hi] = touch_box(part, f);
        let mut loose = LooseFace {
            part: p,
            surface: &face.surface,
            reversed: face.reversed,
            lo,
            hi,
            edges,
            sides,
            points,
        };
        if !loose.points.is_empty() {
            for k in 0..64 {
                let at = |k: usize, i: usize| a[i] + (k as f64 + 0.5) / 8.0 * (b[i] - a[i]);
                let uv = [at(k % 8, 0), at(k / 8, 1)];
                let p = face.surface.eval(uv[0], uv[1]);
                if loose.holds(uv, p) {
                    loose.points.push(p);
                }
            }
        }
        loose
    }

    pub(super) fn outward(&self, uv: [f64; 2]) -> Vec3 {
        let n = parametric_normal(self.surface, uv);
        if self.reversed { n * -1.0 } else { n }
    }

    /// Whether `uv`, a point on its surface at `p`, is inside its loops, and not on an edge.
    pub(super) fn holds(&self, uv: [f64; 2], p: Vec3) -> bool {
        let (du, dv) = (
            self.surface.u_period().unwrap_or(0.0),
            self.surface.v_period().unwrap_or(0.0),
        );
        let inside = (-1..=1).any(|i| {
            (-1..=1).any(|j| {
                let q = [uv[0] + i as f64 * du, uv[1] + j as f64 * dv];
                let left = self.sides.iter().filter(|(a, b)| {
                    (a[1] > q[1]) != (b[1] > q[1])
                        && a[0] + (q[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]) < q[0]
                });
                left.count() % 2 == 1
            })
        });
        inside
            && self.edges.iter().all(|(curve, ts)| {
                let far = |t: f64| (curve.eval(t) - p).norm();
                let k = (0..ts.len())
                    .min_by(|&a, &b| far(ts[a]).total_cmp(&far(ts[b])))
                    .unwrap_or(0);
                let (mut lo, mut hi) = (ts[k.saturating_sub(1)], ts[(k + 1).min(ts.len() - 1)]);
                for _ in 0..40 {
                    let (a, b) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
                    if far(a) < far(b) { hi = b } else { lo = a }
                }
                far(0.5 * (lo + hi)) > 10.0 * CONTACT_TOLERANCE
            })
    }

    /// Whether one of its points lies within [`CONTACT_TOLERANCE`] of `other`, which faces it
    /// there.
    pub(super) fn nearly_touches(&self, other: &LooseFace) -> bool {
        self.points.par_iter().any(|&p| {
            let q = [p.x, p.y, p.z];
            if (0..3).any(|k| q[k] < other.lo[k] || q[k] > other.hi[k]) {
                return false;
            }
            let there = other.surface.project(p);
            if (other.surface.eval(there.x, there.y) - p).norm() > CONTACT_TOLERANCE {
                return false;
            }
            let here = self.surface.project(p);
            let (m, n) = (
                self.outward([here.x, here.y]),
                other.outward([there.x, there.y]),
            );
            // Within a few degrees of facing each other, or at a pole, which has no normal.
            m.dot(n) <= -0.99 * m.norm() * n.norm() && other.holds([there.x, there.y], p)
        })
    }
}

/// The corners of a face's box, [`CONTACT_TOLERANCE`] larger each way.
pub(super) fn touch_box(part: &Brep, f: FaceId) -> [[f64; 3]; 2] {
    let (b, t) = (measure::face_bbox(part, f), CONTACT_TOLERANCE);
    [
        [b.min.x - t, b.min.y - t, b.min.z - t],
        [b.max.x + t, b.max.y + t, b.max.z + t],
    ]
}

/// Whether faces of two parts that the exact imprint did not join lie within
/// [`CONTACT_TOLERANCE`] of each other over an area.
///
/// Where they do, an edge of one runs inside the other, or their edges coincide and a point
/// inside one is inside the other: each face's edges and a grid of points on it are tried
/// against every face whose box they are in.
pub(super) fn faces_nearly_touch(imprinted: &boolean::Imprinted) -> bool {
    let joined: HashSet<(usize, usize)> = imprinted
        .contacts
        .iter()
        .flat_map(|c| [(c.a.0, c.a.1.index()), (c.b.0, c.b.1.index())])
        .collect();
    let loose: Vec<_> = imprinted
        .parts
        .iter()
        .enumerate()
        .flat_map(|(p, part)| part.face_ids().map(move |f| (p, part, f)))
        .filter(|(p, _, f)| !joined.contains(&(*p, f.index())))
        .collect();
    let boxes: Vec<_> = (loose.par_iter())
        .map(|&(p, part, f)| (p, touch_box(part, f)))
        .collect();
    let apart = |(p, a): &(usize, [[f64; 3]; 2]), (q, b): &(usize, [[f64; 3]; 2])| {
        p == q || (0..3).any(|k| a[0][k] > b[1][k] || b[0][k] > a[1][k])
    };
    // Only faces near one of another solid are worth sampling.
    let faces: Vec<LooseFace> = (loose.into_par_iter().zip(&boxes))
        .with_max_len(1)
        .filter(|(_, a)| boxes.iter().any(|b| !apart(a, b)))
        .map(|((p, part, f), _)| LooseFace::new(p, part, f))
        .collect();
    faces.par_iter().with_max_len(1).any(|a| {
        faces.iter().any(|b| {
            !apart(&(a.part, [a.lo, a.hi]), &(b.part, [b.lo, b.hi]))
                // A closed face with no edges has nothing to try: leave it to the imprint.
                && (a.points.is_empty() || a.nearly_touches(b))
        })
    })
}
