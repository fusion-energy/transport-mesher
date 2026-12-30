//! Isotropic remeshing of a trimmed parametric face.
//!
//! Botsch and Kobbelt's explicit scheme ("A Remeshing Approach to
//! Multiresolution Modeling", Symposium on Geometry Processing, 2004): split
//! the edges longer than 4/3 of the target, collapse those shorter than 4/5,
//! flip edges, relax the points, repeat. Here the mesh lives in the face's
//! (u, v) plane and is measured on the surface through the first fundamental
//! form in a [`SizeField`], so:
//!
//! - an edge is flipped where the pair of triangles is not Delaunay on the
//!   surface, which gives them their largest smallest angle, and
//! - a point relaxes to the centroid of its star weighted as in a centroidal
//!   Voronoi tessellation of density h⁻⁴, whose cells take the size h (Du and
//!   Wang, "Tetrahedral mesh generation and optimization based on centroidal
//!   Voronoi tessellations", 2003, for the density to size relation).
//!
//! The boundary's points and edges are shared with the neighbouring faces, so
//! none is ever moved, added or removed.

use crate::cdt::{BoundarySplits, CDTInput, triangulate};
use crate::size_field::SizeField;

/// Split an edge longer than this many targets: halving it then leaves both
/// halves closer to the target than it was.
const SPLIT: f64 = 4.0 / 3.0;
/// Collapse an edge shorter than this many targets, for the same reason.
const COLLAPSE: f64 = 4.0 / 5.0;
/// Rounds of split, collapse, flip and relax. The paper finds 5 to 10 enough.
const ROUNDS: usize = 10;
/// Sweeps of one operation in a round, each over edges with no triangle in
/// common.
const SWEEPS: usize = 30;

type Tri = [usize; 3];

/// Mesh the face inside `boundary` and outside `holes`, all in (u, v), to the
/// sizes in `sf`.
///
/// The vertices returned begin with the boundary's points and then each
/// hole's, a repeated point once.
pub fn remesh_face(
    boundary: &[[f64; 2]],
    holes: &[Vec<[f64; 2]>],
    sf: &SizeField,
) -> (Vec<[f64; 2]>, Vec<Tri>) {
    let mut input = CDTInput {
        vertices: Vec::new(),
        constraints: Vec::new(),
        boundary_loops: Vec::new(),
        max_edge_length: None,
        min_angle: None,
        size_field: None,
        periodic_seams: false,
        boundary_splits: BoundarySplits::Never,
    };
    for wire in std::iter::once(boundary).chain(holes.iter().map(Vec::as_slice)) {
        let (start, n) = (input.vertices.len(), wire.len());
        if n < 3 {
            continue;
        }
        input.vertices.extend_from_slice(wire);
        input
            .constraints
            .extend((0..n).map(|i| [start + i, start + (i + 1) % n]));
        input.boundary_loops.push(start..start + n);
    }
    if boundary.len() < 3 {
        return (Vec::new(), Vec::new());
    }
    let cdt = triangulate(&input);
    let mut mesh = Mesh {
        fixed: cdt.vertices.len(),
        points: cdt.vertices,
        tris: cdt.triangles,
        sf,
    };
    for _ in 0..ROUNDS {
        let changed = mesh.split() | mesh.collapse();
        mesh.flip();
        mesh.relax();
        if !changed {
            break;
        }
    }
    mesh.flip();
    mesh.compact();
    (mesh.points, mesh.tris)
}

struct Mesh<'a> {
    points: Vec<[f64; 2]>,
    /// Counter-clockwise in (u, v).
    tris: Vec<Tri>,
    /// The first `fixed` points are the boundary's.
    fixed: usize,
    sf: &'a SizeField,
}

/// Twice the signed area of a triangle in (u, v).
fn cross(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn mid(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])]
}

/// The corner of `t` on neither `a` nor `b`.
fn opposite(t: Tri, a: usize, b: usize) -> usize {
    if t[0] != a && t[0] != b {
        t[0]
    } else if t[1] != a && t[1] != b {
        t[1]
    } else {
        t[2]
    }
}

impl Mesh<'_> {
    /// The interior edges, each `[a, b, t, s]`: `t` is the triangle it runs
    /// from `a` to `b` in and `s` the one on its other side. In the order of
    /// their ends, so that the mesh does not depend on a hash.
    fn edges(&self) -> Vec<[usize; 4]> {
        let mut half: Vec<(usize, usize, usize, usize)> = self
            .tris
            .iter()
            .enumerate()
            .flat_map(|(i, t)| {
                (0..3).map(move |k| {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    (a.min(b), a.max(b), a, i)
                })
            })
            .collect();
        half.sort_unstable();
        half.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1))
            .filter(|c| c.len() == 2 && c[0].2 != c[1].2)
            .map(|c| [c[0].0, c[0].1, c[0].3, c[1].3])
            .collect()
    }

    /// An edge's length on the surface over the target at its middle.
    fn ratio(&self, a: [f64; 2], b: [f64; 2]) -> f64 {
        let m = mid(a, b);
        self.sf.edge_length_3d(a, b) / self.sf.target_h_at(m[0], m[1]).max(1e-30)
    }

    fn area(&self, t: Tri) -> f64 {
        let [a, b, c] = t.map(|v| self.points[v]);
        cross(a, b, c)
    }

    /// 1 for a triangle equilateral on the surface, 0 for a flat one.
    fn quality(&self, t: Tri) -> f64 {
        let [a, b, c] = t.map(|v| self.points[v]);
        let (e, f, g) = self
            .sf
            .metric_at((a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0);
        let sq = |p: [f64; 2], q: [f64; 2]| {
            let (u, v) = (q[0] - p[0], q[1] - p[1]);
            e * u * u + 2.0 * f * u * v + g * v * v
        };
        let area2 = (e * g - f * f).max(0.0).sqrt() * cross(a, b, c);
        2.0 * 3f64.sqrt() * area2 / (sq(a, b) + sq(b, c) + sq(c, a)).max(1e-300)
    }

    /// Split the long edges at their middles, longest first. A split is made
    /// only where it leaves no edge as long as the one split: beside a long
    /// boundary edge, which stays whole, splitting would never end. There the
    /// triangles are filled instead.
    fn split(&mut self) -> bool {
        let mut changed = false;
        for _ in 0..SWEEPS {
            let mut long: Vec<(f64, [usize; 4])> = self
                .edges()
                .into_iter()
                .map(|e| (self.ratio(self.points[e[0]], self.points[e[1]]), e))
                .filter(|x| x.0 > SPLIT)
                .collect();
            long.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
            let mut used = vec![false; self.tris.len()];
            let before = self.tris.len();
            for (_, [a, b, t, s]) in long {
                if used[t] || used[s] {
                    continue;
                }
                let (pa, pb) = (self.points[a], self.points[b]);
                let m = mid(pa, pb);
                let (c, d) = (opposite(self.tris[t], a, b), opposite(self.tris[s], a, b));
                let length = self.sf.edge_length_3d(pa, pb);
                if [c, d]
                    .iter()
                    .any(|&o| self.sf.edge_length_3d(m, self.points[o]) >= length)
                {
                    for t in [t, s] {
                        used[t] = used[t] || self.fill(t);
                    }
                    continue;
                }
                (used[t], used[s]) = (true, true);
                let v = self.points.len();
                self.points.push(m);
                self.tris[t] = [a, v, c];
                self.tris[s] = [b, v, d];
                self.tris.extend([[v, b, c], [v, a, d]]);
            }
            if self.tris.len() == before {
                break;
            }
            // Splitting the edges of a thin triangle leaves thin ones, whose
            // edges would be split in turn.
            self.flip();
            changed = true;
        }
        changed
    }

    /// Put a point in the middle of a triangle whose corners are all further
    /// than the target from it.
    fn fill(&mut self, t: usize) -> bool {
        let [a, b, c] = self.tris[t];
        let p = [a, b, c].map(|v| self.points[v]);
        let m = [0, 1].map(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.0);
        let far = p.iter().all(|&q| self.ratio(m, q) > 1.0);
        if far {
            let v = self.points.len();
            self.points.push(m);
            self.tris[t] = [a, b, v];
            self.tris.extend([[b, c, v], [c, a, v]]);
        }
        far
    }

    /// The triangles round each point.
    fn stars(&self) -> Vec<Vec<usize>> {
        let mut stars = vec![Vec::new(); self.points.len()];
        for (i, t) in self.tris.iter().enumerate() {
            t.iter().for_each(|&v| stars[v].push(i));
        }
        stars
    }

    /// Collapse the short edges with an interior end into their other end,
    /// shortest first, unless that would turn a triangle over, leave an edge
    /// long enough to split, or leave a triangle worse than all of the star's
    /// and below half of equilateral.
    fn collapse(&mut self) -> bool {
        let mut changed = false;
        for _ in 0..SWEEPS {
            let mut short: Vec<(f64, usize, usize)> = self
                .edges()
                .into_iter()
                .filter(|e| e[1] >= self.fixed)
                .map(|e| (self.ratio(self.points[e[0]], self.points[e[1]]), e[0], e[1]))
                .filter(|x| x.0 < COLLAPSE)
                .collect();
            short.sort_by(|x, y| x.0.total_cmp(&y.0).then((x.1, x.2).cmp(&(y.1, y.2))));
            let stars = self.stars();
            let mut used = vec![false; self.tris.len()];
            let mut dead = vec![false; self.tris.len()];
            for (_, a, b) in short {
                // Either end may go if both are interior.
                for (keep, gone) in [(a, b), (b, a)] {
                    if gone < self.fixed
                        || stars[a].iter().chain(&stars[b]).any(|&t| used[t])
                        || !self.collapses(keep, gone, &stars)
                    {
                        continue;
                    }
                    for &t in stars[a].iter().chain(&stars[b]) {
                        used[t] = true;
                    }
                    for &t in &stars[gone] {
                        dead[t] = self.tris[t].contains(&keep);
                        self.tris[t] = self.tris[t].map(|v| if v == gone { keep } else { v });
                    }
                    break;
                }
            }
            if !dead.contains(&true) {
                break;
            }
            let mut i = 0;
            self.tris.retain(|_| {
                i += 1;
                !dead[i - 1]
            });
            changed = true;
        }
        changed
    }

    fn collapses(&self, keep: usize, gone: usize, stars: &[Vec<usize>]) -> bool {
        // The ends may share only the two corners across the edge, or two
        // triangles would come to lie on the same three points.
        let ring = |v: usize| {
            let mut r: Vec<usize> = stars[v]
                .iter()
                .flat_map(|&t| self.tris[t])
                .filter(|&w| w != v)
                .collect();
            r.sort_unstable();
            r.dedup();
            r
        };
        let (around, kept) = (ring(gone), ring(keep));
        if around
            .iter()
            .filter(|w| kept.binary_search(w).is_ok())
            .count()
            != 2
        {
            return false;
        }
        let worst = stars[gone]
            .iter()
            .map(|&t| self.quality(self.tris[t]))
            .fold(0.5, f64::min);
        let to = self.points[keep];
        around
            .iter()
            .all(|&w| w == keep || self.ratio(to, self.points[w]) <= SPLIT)
            && stars[gone]
                .iter()
                .map(|&t| self.tris[t])
                .filter(|t| !t.contains(&keep))
                .map(|t| t.map(|v| if v == gone { keep } else { v }))
                .all(|t| self.area(t) > 0.0 && self.quality(t) >= worst)
    }

    /// Flip the edges whose two triangles are not Delaunay on the surface:
    /// where the cotangents of the angles across the edge sum below zero.
    fn flip(&mut self) {
        for _ in 0..SWEEPS {
            let mut used = vec![false; self.tris.len()];
            let mut changed = false;
            for [a, b, t, s] in self.edges() {
                if used[t] || used[s] {
                    continue;
                }
                let (c, d) = (opposite(self.tris[t], a, b), opposite(self.tris[s], a, b));
                let [pa, pb, pc, pd] = [a, b, c, d].map(|v| self.points[v]);
                // `a` to `b` is with `c` on its left or on its right.
                let (c, d, pc, pd) = if cross(pa, pb, pc) > 0.0 {
                    (c, d, pc, pd)
                } else {
                    (d, c, pd, pc)
                };
                if cross(pd, pb, pc) <= 0.0 || cross(pc, pa, pd) <= 0.0 {
                    continue;
                }
                // One metric for the four corners, so that the flipped edge is
                // judged as this one is and cannot flip back.
                let m = mid(mid(pa, pb), mid(pc, pd));
                let (e, f, g) = self.sf.metric_at(m[0], m[1]);
                let cot = |o: [f64; 2], p: [f64; 2], q: [f64; 2]| {
                    let (x, y) = ([p[0] - o[0], p[1] - o[1]], [q[0] - o[0], q[1] - o[1]]);
                    (e * x[0] * y[0] + f * (x[0] * y[1] + x[1] * y[0]) + g * x[1] * y[1])
                        / cross(o, p, q)
                };
                // The factor sqrt(EG - F²) both areas carry only scales the
                // sum. A pair on one circle, as in a square, stays.
                let (at_c, at_d) = (cot(pc, pa, pb), cot(pd, pb, pa));
                if at_c + at_d >= -1e-9 * (at_c.abs() + at_d.abs()) {
                    continue;
                }
                (used[t], used[s]) = (true, true);
                self.tris[t] = [d, b, c];
                self.tris[s] = [c, a, d];
                changed = true;
            }
            if !changed {
                break;
            }
        }
    }

    /// Move each interior point to the weighted centroid of its star, or part
    /// of the way there, where that leaves the star's worst triangle no worse
    /// than it was, or better than half of equilateral.
    fn relax(&mut self) {
        let stars = self.stars();
        for v in self.fixed..self.points.len() {
            let (mut sum, mut total) = ([0.0; 2], 0.0);
            for &t in &stars[v] {
                let [a, b, c] = self.tris[t].map(|w| self.points[w]);
                let g = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0];
                let (e, f, gg) = self.sf.metric_at(g[0], g[1]);
                let weight = (e * gg - f * f).max(0.0).sqrt() * cross(a, b, c)
                    / self.sf.target_h_at(g[0], g[1]).max(1e-30).powi(4);
                sum = [sum[0] + weight * g[0], sum[1] + weight * g[1]];
                total += weight;
            }
            if total.is_nan() || total <= 0.0 {
                continue;
            }
            let worst = |mesh: &Self| {
                stars[v].iter().fold(0.5, |q: f64, &t| {
                    let t = mesh.tris[t];
                    if mesh.area(t) > 0.0 {
                        q.min(mesh.quality(t))
                    } else {
                        -1.0
                    }
                })
            };
            let (from, before) = (self.points[v], worst(self));
            let to = [sum[0] / total, sum[1] / total];
            for step in [1.0, 0.5, 0.25] {
                self.points[v] = [
                    from[0] + step * (to[0] - from[0]),
                    from[1] + step * (to[1] - from[1]),
                ];
                if worst(self) >= before {
                    break;
                }
                self.points[v] = from;
            }
        }
    }

    /// Drop the points no triangle uses, keeping the boundary's.
    fn compact(&mut self) {
        let mut used = vec![false; self.points.len()];
        used[..self.fixed].fill(true);
        self.tris.iter().flatten().for_each(|&v| used[v] = true);
        let mut to = vec![0; used.len()];
        let mut n = 0;
        for v in 0..used.len() {
            if used[v] {
                to[v] = n;
                self.points[n] = self.points[v];
                n += 1;
            }
        }
        self.points.truncate(n);
        self.tris.iter_mut().flatten().for_each(|v| *v = to[*v]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A field over the unit square with the target and first fundamental
    /// form `at` gives at each of 21 x 21 points.
    fn field(at: impl Fn(f64, f64) -> [f64; 4]) -> SizeField {
        let n = 21;
        let of = |k: usize| {
            (0..n * n)
                .map(|i| at((i % n) as f64 / 20.0, (i / n) as f64 / 20.0)[k])
                .collect()
        };
        SizeField {
            nu: n,
            nv: n,
            u_min: 0.0,
            u_max: 1.0,
            v_min: 0.0,
            v_max: 1.0,
            target_h: of(0),
            metric_e: of(1),
            metric_f: of(2),
            metric_g: of(3),
        }
    }

    /// The square from `lo` to `hi` with `n` points a side.
    fn square(lo: f64, hi: f64, n: usize) -> Vec<[f64; 2]> {
        let at = |i: usize| lo + (hi - lo) * i as f64 / n as f64;
        let mut p: Vec<[f64; 2]> = (0..n).map(|i| [at(i), lo]).collect();
        p.extend((0..n).map(|i| [hi, at(i)]));
        p.extend((0..n).map(|i| [at(n - i), hi]));
        p.extend((0..n).map(|i| [lo, at(n - i)]));
        p
    }

    /// Mesh, and check what every mesh must keep: the boundary, the area, no
    /// triangle turned over, and each edge's size and each triangle's shape.
    fn check(boundary: &[[f64; 2]], holes: &[Vec<[f64; 2]>], sf: &SizeField, area: f64) -> usize {
        let (points, tris) = remesh_face(boundary, holes, sf);
        let wires: Vec<[f64; 2]> = boundary
            .iter()
            .chain(holes.iter().flatten())
            .copied()
            .collect();
        assert_eq!(points[..wires.len()], wires);
        let fixed = wires.len();
        let mesh = Mesh {
            points,
            tris,
            fixed,
            sf,
        };
        assert!(mesh.tris.iter().all(|&t| mesh.area(t) > 0.0));
        let total: f64 = mesh.tris.iter().map(|&t| 0.5 * mesh.area(t)).sum();
        assert!((total - area).abs() < 1e-12, "area {total}, not {area}");
        // Every boundary edge once, every other twice: Euler's count.
        assert_eq!(3 * mesh.tris.len(), 2 * mesh.edges().len() + fixed);
        for e in mesh.edges() {
            let r = mesh.ratio(mesh.points[e[0]], mesh.points[e[1]]);
            assert!(r < 1.5, "an edge is {r} times its target");
        }
        let worst = mesh
            .tris
            .iter()
            .map(|&t| mesh.quality(t))
            .fold(1.0, f64::min);
        assert!(worst > 0.5, "a triangle has quality {worst}");
        mesh.tris.len()
    }

    #[test]
    fn fills_a_square_at_the_target_size() {
        let n = check(
            &square(0.0, 1.0, 10),
            &[],
            &field(|_, _| [0.1, 1.0, 0.0, 1.0]),
            1.0,
        );
        // 231 equilateral triangles of side 0.1 cover it.
        assert!((200..=320).contains(&n), "{n} triangles");
    }

    #[test]
    fn keeps_a_hole_open() {
        let mut hole = square(0.4, 0.6, 2);
        hole.reverse();
        check(
            &square(0.0, 1.0, 10),
            &[hole],
            &field(|_, _| [0.1, 1.0, 0.0, 1.0]),
            0.96,
        );
    }

    #[test]
    fn measures_on_the_surface() {
        // u runs three times as far on the surface at v = 1 as at v = 0, and
        // the target grows with it.
        let sf = field(|_, v| [0.1 + 0.05 * v, (1.0 + 2.0 * v).powi(2), 0.0, 1.0]);
        let mut boundary: Vec<[f64; 2]> = (0..10).map(|i| [i as f64 / 10.0, 0.0]).collect();
        boundary.extend((0..8).map(|i| [1.0, i as f64 / 8.0]));
        boundary.extend((0..20).map(|i| [1.0 - i as f64 / 20.0, 1.0]));
        boundary.extend((0..8).map(|i| [0.0, 1.0 - i as f64 / 8.0]));
        check(&boundary, &[], &sf, 1.0);
    }

    #[test]
    fn a_boundary_coarser_than_the_target_ends() {
        let (points, tris) = remesh_face(
            &square(0.0, 1.0, 1),
            &[],
            &field(|_, _| [0.05, 1.0, 0.0, 1.0]),
        );
        assert_eq!(points[..4], square(0.0, 1.0, 1));
        assert!((500..2000).contains(&tris.len()), "{}", tris.len());
    }

    #[test]
    fn too_few_points_make_no_mesh() {
        let sf = field(|_, _| [0.1, 1.0, 0.0, 1.0]);
        assert!(
            remesh_face(&[[0.0, 0.0], [1.0, 0.0]], &[], &sf)
                .1
                .is_empty()
        );
    }
}
