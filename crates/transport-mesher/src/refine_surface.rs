//! Splitting the edges of a triangle surface that are longer than its limits,
//! with each flat facet kept Delaunay in its plane.

use std::collections::HashMap;

use crate::vec3::{cross, dot, sub};
use rayon::prelude::*;
use smallvec::SmallVec;

/// Split `t` at the midpoints of its marked edges, keeping its orientation,
/// and append the pieces to `out`. Returns how many were appended.
///
/// `mid` gives the midpoint vertex of a marked edge, keyed `(min, max)`. With
/// two edges marked, the quadrilateral left beside the corner triangle is cut
/// along its shorter diagonal, ties going to the lexicographically smaller
/// one. The choice depends only on coordinates, so two solids that share a
/// face, and list its triangles in different orders and orientations, cut it
/// the same way and their surfaces still match.
pub(crate) fn bisect_triangle(
    t: &[usize; 3],
    mid: impl Fn((usize, usize)) -> Option<usize>,
    verts: &[[f64; 3]],
    out: &mut Vec<[usize; 3]>,
) -> usize {
    let m: [Option<usize>; 3] = std::array::from_fn(|i| {
        let (a, b) = (t[i], t[(i + 1) % 3]);
        mid((a.min(b), a.max(b)))
    });
    let before = out.len();
    match m.iter().filter(|x| x.is_some()).count() {
        0 => out.push(*t),
        1 => {
            let i = m.iter().position(Option::is_some).expect("one marked edge");
            let (a, b, c, mi) = (t[i], t[(i + 1) % 3], t[(i + 2) % 3], m[i].expect("marked"));
            out.extend([[a, mi, c], [mi, b, c]]);
        }
        2 => {
            // u-v is the unmarked edge, so v-w and w-u carry the split points.
            let k = m
                .iter()
                .position(Option::is_none)
                .expect("one unmarked edge");
            let (u, v, w) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
            let (mvw, mwu) = (
                m[(k + 1) % 3].expect("marked"),
                m[(k + 2) % 3].expect("marked"),
            );
            out.push([mvw, w, mwu]);
            if shorter_diagonal(verts, (v, mwu), (u, mvw)) {
                out.extend([[u, v, mwu], [v, mvw, mwu]]);
            } else {
                out.extend([[u, v, mvw], [u, mvw, mwu]]);
            }
        }
        _ => {
            let [m0, m1, m2] = m.map(|x| x.expect("marked"));
            let [a, b, c] = *t;
            out.extend([[a, m0, m2], [m0, b, m1], [m2, m1, c], [m0, m1, m2]]);
        }
    }
    out.len() - before
}

/// Whether diagonal `p` is shorter than `q`, ties broken by their sorted
/// endpoint coordinates so the answer does not depend on vertex numbering.
fn shorter_diagonal(verts: &[[f64; 3]], p: (usize, usize), q: (usize, usize)) -> bool {
    use std::cmp::Ordering;
    fn lex(x: &[f64; 3], y: &[f64; 3]) -> Ordering {
        x[0].total_cmp(&y[0])
            .then(x[1].total_cmp(&y[1]))
            .then(x[2].total_cmp(&y[2]))
    }
    let key = |(a, b): (usize, usize)| {
        let (pa, pb) = (verts[a], verts[b]);
        let d2: f64 = (0..3).map(|i| (pa[i] - pb[i]).powi(2)).sum();
        if lex(&pa, &pb).is_le() {
            (d2, pa, pb)
        } else {
            (d2, pb, pa)
        }
    };
    let ((dp, plo, phi), (dq, qlo, qhi)) = (key(p), key(q));
    dp.total_cmp(&dq)
        .then(lex(&plo, &qlo))
        .then(lex(&phi, &qhi))
        .is_lt()
}

/// Where [`refine_surface_to_edge_lengths`] splits the edge `a`-`b`: near its
/// middle, 45-55% of the way from its lexicographically smaller end, the
/// fraction set by a hash of the two ends' coordinates.
///
/// Exact midpoints of a grid of right triangles are a grid again, and every
/// quad of it is cocircular, so a Delaunay tetrahedralisation is free to cut
/// it along either diagonal and joins the two with zero-volume tets, which
/// leave a seam when they are dropped. Off-centre points leave no ties. The
/// point stays on the edge, so on its facet, and depends only on the edge, so
/// two solids sharing it split it at the same place.
pub(crate) fn split_point(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let lex = |x: &[f64; 3], y: &[f64; 3]| {
        x[0].total_cmp(&y[0])
            .then(x[1].total_cmp(&y[1]))
            .then(x[2].total_cmp(&y[2]))
    };
    let (lo, hi) = if lex(&a, &b).is_le() { (a, b) } else { (b, a) };
    // splitmix64 over the six coordinates' bits
    let mut h: u64 = 0;
    for x in lo.iter().chain(&hi) {
        h = h
            .wrapping_add(x.to_bits())
            .wrapping_add(0x9e37_79b9_7f4a_7c15);
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
    }
    let t = 0.45 + 0.1 * (h >> 11) as f64 / (1u64 << 53) as f64;
    std::array::from_fn(|i| lo[i] + t * (hi[i] - lo[i]))
}

/// Flip edges between coplanar triangles of one group, at least one of them
/// made by refinement (not one of `input`), until each such pair is Delaunay
/// in its plane. Refinement cuts a quad along a diagonal that a Delaunay
/// tetrahedralisation of the points need not share, and every face it lacks
/// has to be recovered; a surface that is Delaunay in its planes is already
/// there. Original triangles are not flipped, so a surface that needed no
/// refinement comes back unchanged, and no flip makes an edge longer than the
/// pair's limit, so refining the result again changes nothing.
///
/// `changed` marks the triangles made since the last time, or is empty for all
/// that refinement made: two that have not changed have no more to flip.
pub(crate) fn delaunay_flip_coplanar(
    verts: &[[f64; 3]],
    tris: &mut [[usize; 3]],
    parent: &mut [usize],
    groups: &[usize],
    input: &[[usize; 3]],
    limits: &[f64],
    mut changed: Vec<bool>,
) {
    let angle = |at: [f64; 3], p: [f64; 3], q: [f64; 3]| {
        let (u, v) = (sub(p, at), sub(q, at));
        dot(cross(u, v), cross(u, v)).sqrt().atan2(dot(u, v))
    };
    if changed.is_empty() {
        changed = tris
            .iter()
            .zip(parent.iter())
            .map(|(t, &p)| *t != input[p])
            .collect();
    }
    for _ in 0..100 {
        let mut near = vec![false; verts.len()];
        for (t, _) in tris.iter().zip(&changed).filter(|(_, c)| **c) {
            t.iter().for_each(|&v| near[v] = true);
        }
        let mut sides: Vec<((usize, usize), usize)> = tris
            .par_iter()
            .enumerate()
            .flat_map_iter(|(i, t)| {
                [0, 1, 2].map(|k| {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    ((a.min(b), a.max(b)), i)
                })
            })
            .filter(|&((a, b), _)| near[a] && near[b])
            .collect();
        sides.par_sort_unstable();
        let edges: Vec<_> = sides
            .chunk_by(|x, y| x.0 == y.0)
            .filter(|on| on.len() == 2 && (changed[on[0].1] || changed[on[1].1]))
            .map(|on| (on[0].0, [on[0].1, on[1].1]))
            .collect();
        let mut touched = vec![false; tris.len()];
        let mut flips = 0;
        for ((lo, hi), ts) in edges {
            let (i, j) = (ts[0], ts[1]);
            if touched[i] || touched[j] || groups[parent[i]] != groups[parent[j]] {
                continue;
            }
            // t_i = (a, b, c) with a -> b along the edge, t_j = (b, a, d)
            let k = (0..3)
                .find(|&k| {
                    [tris[i][k], tris[i][(k + 1) % 3]] == [lo, hi]
                        || [tris[i][k], tris[i][(k + 1) % 3]] == [hi, lo]
                })
                .expect("shared edge");
            let (a, b, c) = (tris[i][k], tris[i][(k + 1) % 3], tris[i][(k + 2) % 3]);
            let Some(d) = tris[j].iter().copied().find(|&v| v != a && v != b) else {
                continue;
            };
            if !(0..3).any(|m| tris[j][m] == b && tris[j][(m + 1) % 3] == a) {
                continue;
            }
            let [pa, pb, pc, pd] = [a, b, c, d].map(|v| verts[v]);
            let n = cross(sub(pb, pa), sub(pc, pa));
            let nn = dot(n, n).sqrt();
            let size = dot(sub(pd, pa), sub(pd, pa))
                .sqrt()
                .max(dot(sub(pb, pa), sub(pb, pa)).sqrt());
            let coplanar = dot(n, sub(pd, pa)).abs() <= 1e-12 * nn * size;
            let convex = dot(cross(sub(pd, pa), sub(pc, pa)), n) > 0.0
                && dot(cross(sub(pb, pd), sub(pc, pd)), n) > 0.0;
            let limit = limits[parent[i]].min(limits[parent[j]]);
            let short = dot(sub(pd, pc), sub(pd, pc)) <= limit * limit;
            if coplanar
                && convex
                && short
                && angle(pc, pa, pb) + angle(pd, pb, pa) > std::f64::consts::PI * (1.0 + 1e-12)
            {
                tris[i] = [a, d, c];
                tris[j] = [d, b, c];
                parent[j] = parent[i];
                touched[i] = true;
                touched[j] = true;
                flips += 1;
            }
        }
        if flips == 0 {
            return;
        }
        changed = touched;
    }
}

/// Refine a triangle mesh with a limit per triangle.
///
/// Edges are split near their middle (45-55% along) while longer than the
/// smallest limit of the triangles sharing them, so an edge two triangles
/// share splits the same way for both. Each piece keeps its parent's limit. An
/// infinite limit leaves a triangle alone unless a neighbour splits a shared
/// edge. The input vertices keep their indices and new ones follow them.
///
/// The edges between flat facets go first, then each facet is made Delaunay in
/// its plane, and only then are edges inside it split, the longest first and
/// Delaunay again after each round. Splitting them all at once keeps the small
/// angles of a long, thin triangle, and makes several times the triangles: the
/// strips of a cylinder's side need no points between their long edges.
///
/// Returns `(vertices, triangles, parent)`, `parent` giving the input
/// triangle each output triangle came from.
pub fn refine_surface_to_edge_lengths(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    max_edge_lengths: &[f64],
    groups: &[usize],
) -> (Vec<[f64; 3]>, Vec<[usize; 3]>, Vec<usize>) {
    assert_eq!(
        triangles.len(),
        max_edge_lengths.len(),
        "one limit per triangle"
    );
    assert_eq!(triangles.len(), groups.len(), "one group per triangle");
    let mut verts = vertices.to_vec();
    let mut tris = triangles.to_vec();
    let mut parent: Vec<usize> = (0..tris.len()).collect();
    let facet = flat_facets(vertices, triangles, groups);
    let no_limit = vec![f64::INFINITY; triangles.len()];
    let too_long = |verts: &[[f64; 3]], e: &SurfaceEdge| e.length_sq(verts) > e.limit.powi(2);

    loop {
        let long: Vec<(usize, usize)> = surface_edges(&tris, &parent, max_edge_lengths)
            .iter()
            .filter(|e| !e.inside(&parent, &facet) && too_long(&verts, e))
            .map(|e| e.ends)
            .collect();
        if long.is_empty() {
            break;
        }
        split_edges(&mut verts, &mut tris, &mut parent, &long);
    }
    if tris.len() > triangles.len() {
        delaunay_flip_coplanar(
            &verts,
            &mut tris,
            &mut parent,
            &facet,
            triangles,
            &no_limit,
            Vec::new(),
        );
    }

    // What is left lies inside facets, so each is refined on its own.
    let mut refine: Vec<usize> = surface_edges(&tris, &parent, max_edge_lengths)
        .iter()
        .filter(|e| too_long(&verts, e))
        .map(|e| facet[parent[e.on[0]]])
        .collect();
    refine.sort_unstable();
    refine.dedup();
    let mut pieces: Vec<(Vec<[usize; 3]>, Vec<usize>)> = vec![Default::default(); refine.len()];
    let mut rest: (Vec<[usize; 3]>, Vec<usize>) = Default::default();
    for (&t, &p) in tris.iter().zip(&parent) {
        let to = match refine.binary_search(&facet[p]) {
            Ok(i) => &mut pieces[i],
            Err(_) => &mut rest,
        };
        to.0.push(t);
        to.1.push(p);
    }
    for (mut tris, mut parent) in pieces {
        loop {
            let edges = surface_edges(&tris, &parent, max_edge_lengths);
            // The longest edge of each triangle; an edge that is so for both
            // of its triangles is split, which some edge always is.
            let mut longest = vec![(0.0, (0, 0)); tris.len()];
            for e in &edges {
                let of = (e.length_sq(&verts), e.ends);
                for &t in &e.on {
                    if of > longest[t] {
                        longest[t] = of;
                    }
                }
            }
            let long: Vec<(usize, usize)> = edges
                .iter()
                .filter(|e| too_long(&verts, e) && e.on.iter().all(|&t| longest[t].1 == e.ends))
                .map(|e| e.ends)
                .collect();
            if long.is_empty() {
                break;
            }
            split_edges(&mut verts, &mut tris, &mut parent, &long);
            delaunay_flip_coplanar(
                &verts,
                &mut tris,
                &mut parent,
                &facet,
                triangles,
                &no_limit,
                Vec::new(),
            );
        }
        rest.0.append(&mut tris);
        rest.1.append(&mut parent);
    }
    (verts, rest.0, rest.1)
}

/// An edge of a surface, the triangles on it, and the smallest of their limits.
struct SurfaceEdge {
    ends: (usize, usize),
    on: SmallVec<[usize; 2]>,
    limit: f64,
}

impl SurfaceEdge {
    fn length_sq(&self, verts: &[[f64; 3]]) -> f64 {
        let (a, b) = (verts[self.ends.0], verts[self.ends.1]);
        (0..3).map(|i| (a[i] - b[i]).powi(2)).sum()
    }

    /// Whether the edge lies inside a flat facet, given each input triangle's.
    fn inside(&self, parent: &[usize], facet: &[usize]) -> bool {
        matches!(self.on[..], [i, j] if facet[parent[i]] == facet[parent[j]])
    }
}

/// The edges of `tris`, in the order of their ends.
fn surface_edges(tris: &[[usize; 3]], parent: &[usize], limits: &[f64]) -> Vec<SurfaceEdge> {
    let mut sides: Vec<((usize, usize), usize)> = tris
        .iter()
        .enumerate()
        .flat_map(|(i, t)| {
            (0..3).map(move |k| {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                ((a.min(b), a.max(b)), i)
            })
        })
        .collect();
    sides.sort_unstable();
    sides
        .chunk_by(|a, b| a.0 == b.0)
        .map(|c| SurfaceEdge {
            ends: c[0].0,
            on: c.iter().map(|s| s.1).collect(),
            limit: c
                .iter()
                .map(|s| limits[parent[s.1]])
                .fold(f64::INFINITY, f64::min),
        })
        .collect()
}

/// Split each of `edges` at its [`split_point`], and the triangles on them.
fn split_edges(
    verts: &mut Vec<[f64; 3]>,
    tris: &mut Vec<[usize; 3]>,
    parent: &mut Vec<usize>,
    edges: &[(usize, usize)],
) {
    let mut middle: HashMap<(usize, usize), usize> = HashMap::with_capacity(edges.len());
    for &(a, b) in edges {
        middle.insert((a, b), verts.len());
        verts.push(split_point(verts[a], verts[b]));
    }
    let mut pieces = Vec::with_capacity(tris.len() + 2 * edges.len());
    let mut pieces_parent = Vec::with_capacity(pieces.capacity());
    for (t, &p) in tris.iter().zip(parent.iter()) {
        let n = bisect_triangle(t, |e| middle.get(&e).copied(), verts, &mut pieces);
        pieces_parent.extend(std::iter::repeat_n(p, n));
    }
    (*tris, *parent) = (pieces, pieces_parent);
}

/// The flat facet of each triangle, named by its first triangle: those joined
/// through edges only two triangles share, in one plane and of one group.
fn flat_facets(verts: &[[f64; 3]], tris: &[[usize; 3]], groups: &[usize]) -> Vec<usize> {
    let parent: Vec<usize> = (0..tris.len()).collect();
    let mut facet = parent.clone();
    fn root(facet: &mut [usize], mut t: usize) -> usize {
        while facet[t] != t {
            facet[t] = facet[facet[t]];
            t = facet[t];
        }
        t
    }
    for e in surface_edges(tris, &parent, &vec![f64::INFINITY; tris.len()]) {
        if let [i, j] = e.on[..]
            && groups[i] == groups[j]
            && coplanar(verts, tris[i], tris[j])
        {
            let (a, b) = (root(&mut facet, i), root(&mut facet, j));
            facet[a.max(b)] = a.min(b);
        }
    }
    (0..tris.len()).map(|t| root(&mut facet, t)).collect()
}

/// Whether two triangles sharing an edge lie in one plane, to round-off.
pub(crate) fn coplanar(verts: &[[f64; 3]], s: [usize; 3], t: [usize; 3]) -> bool {
    let Some(&d) = t.iter().find(|v| !s.contains(v)) else {
        return true;
    };
    let [a, b, c] = s.map(|v| verts[v]);
    let [u, v, w] = [b, c, verts[d]].map(|p| [0, 1, 2].map(|k| p[k] - a[k]));
    let n = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    dot(n, w).abs() <= 1e-10 * (dot(n, n) * dot(w, w)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A long, thin strip, as on the side of a cylinder: splitting its long
    /// edges leaves no thin triangle, and no point off them.
    #[test]
    fn a_strip_is_refined_along_its_length() {
        let v = [
            [0.0; 3],
            [10.0, 0.0, 0.0],
            [10.0, 0.5, 0.0],
            [0.0, 0.5, 0.0],
        ];
        let (verts, tris, parent) =
            refine_surface_to_edge_lengths(&v, &[[0, 1, 2], [0, 2, 3]], &[1.0; 2], &[0; 2]);
        assert_eq!(verts[..4], v);
        assert!(verts.iter().all(|p| p[1] == 0.0 || p[1] == 0.5));
        assert!(parent.iter().all(|&p| p < 2));
        assert!((30..=36).contains(&tris.len()), "{}", tris.len());
        let (mut area, mut least) = (0.0, 180.0f64);
        for t in &tris {
            let [a, b, c] = t.map(|i| verts[i]);
            let twice = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            assert!(twice > 0.0, "{t:?} is turned over");
            area += twice / 2.0;
            for (p, q, r) in [(a, b, c), (b, c, a), (c, a, b)] {
                let angle = |s: [f64; 3]| (s[1] - p[1]).atan2(s[0] - p[0]).to_degrees();
                least = least.min((angle(r) - angle(q)).rem_euclid(360.0));
            }
        }
        assert!((area - 5.0).abs() < 1e-12, "{area}");
        assert!(least > 25.0, "{least}");
    }
}
