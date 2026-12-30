//! Flipping the edges of a triangle mesh in space until it is Delaunay.

use crate::vec3::dot;
use std::collections::HashMap;

#[inline]
fn tri_normal(verts: &[[f64; 3]], t: &[usize; 3]) -> [f64; 3] {
    let [a, b, c] = *t;
    let [ax, ay, az] = verts[a];
    let [bx, by, bz] = verts[b];
    let [cx, cy, cz] = verts[c];
    let abx = bx - ax;
    let aby = by - ay;
    let abz = bz - az;
    let acx = cx - ax;
    let acy = cy - ay;
    let acz = cz - az;
    [
        aby * acz - abz * acy,
        abz * acx - abx * acz,
        abx * acy - aby * acx,
    ]
}

fn edge_len(verts: &[[f64; 3]], a: usize, b: usize) -> f64 {
    let d: [f64; 3] = std::array::from_fn(|k| verts[a][k] - verts[b][k]);
    dot(d, d).sqrt()
}

/// Canonical edge key (smaller index first).
#[inline]
fn edge_key(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

/// The angle at `p` between the directions to `q` and `r`.
fn angle_at(p: [f64; 3], q: [f64; 3], r: [f64; 3]) -> f64 {
    let u = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
    let v = [r[0] - p[0], r[1] - p[1], r[2] - p[2]];
    let c = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    dot(c, c).sqrt().atan2(dot(u, v))
}

/// The unit normal of a triangle, or zero for a degenerate one.
fn unit_normal(verts: &[[f64; 3]], t: &[usize; 3]) -> [f64; 3] {
    let n = tri_normal(verts, t);
    let l = dot(n, n).sqrt();
    if l > 0.0 {
        [n[0] / l, n[1] / l, n[2] / l]
    } else {
        [0.0; 3]
    }
}

/// Flip each edge whose two opposite angles, measured in 3D, sum to more than
/// a half turn, until no edge does, and return the number of flips. The
/// vertices stay where they are and each triangle keeps its orientation.
///
/// The volume mesher recovers a solid's boundary from a Delaunay
/// tetrahedralisation of its points, and an edge of that is usually an edge of
/// the 3D Delaunay surface on them too. A face triangulated in its parameter
/// space can have diagonals that are not, where the surface is stretched
/// against the parameters (near a sphere's pole): on a thin wall, recovering
/// each such edge splits it into many, and the recovery can give up.
///
/// No flip takes the mesh off the surface by more than `tolerance`, or by
/// more than it already is there: a chord between two points lies about its
/// length times the angle between the surface's normals at its ends, over 8,
/// off the surface (the sagitta of the arc), and a quad whose other diagonal
/// would lie further off than both is left as it is. On a face whose cells
/// are much longer one way than the other (a torus's, around its axis and
/// around its tube) the Delaunay diagonal can span two rows across the
/// tighter curve. The normals are the mesh's own, averaged at each vertex
/// over its triangles.
///
/// An edge of other than two triangles (the mesh's rim) is never flipped
/// either, nor one whose flip would join two vertices already joined, or leave
/// a new triangle facing more than 84 degrees away from the two it replaces.
pub fn flip_to_delaunay(verts: &[[f64; 3]], tris: &mut [[usize; 3]], tolerance: f64) -> usize {
    let mut vertex_normals = vec![[0.0; 3]; verts.len()];
    for t in tris.iter() {
        let n = tri_normal(verts, t);
        for &v in t {
            for k in 0..3 {
                vertex_normals[v][k] += n[k];
            }
        }
    }
    for n in &mut vertex_normals {
        let l = dot(*n, *n).sqrt();
        if l > 0.0 {
            *n = [n[0] / l, n[1] / l, n[2] / l];
        }
    }
    let sagitta = |p: usize, q: usize| {
        let (a, b) = (vertex_normals[p], vertex_normals[q]);
        let c = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        edge_len(verts, p, q) * dot(c, c).sqrt().atan2(dot(a, b)) / 8.0
    };
    let mut edge_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::with_capacity(tris.len() * 3);
    for (i, t) in tris.iter().enumerate() {
        for k in 0..3 {
            edge_tris
                .entry(edge_key(t[k], t[(k + 1) % 3]))
                .or_default()
                .push(i);
        }
    }
    let mut stack: Vec<(usize, usize)> = edge_tris.keys().copied().collect();
    stack.sort_unstable_by(|a, b| b.cmp(a));
    // A flip makes its quad Delaunay; on a curved mesh flips could in principle
    // undo each other, so the work is bounded.
    let mut budget = 10 * stack.len();
    let mut flips = 0;
    while let Some((a, b)) = stack.pop() {
        if budget == 0 {
            break;
        }
        budget -= 1;
        let (i, j) = match edge_tris.get(&(a, b)).map(Vec::as_slice) {
            Some(&[i, j]) => (i, j),
            _ => continue,
        };
        // Rotate ti to [c, x, y], the edge running x -> y; then tj runs y -> x.
        let ti = tris[i];
        let k = match (0..3).find(|&k| ti[k] != a && ti[k] != b) {
            Some(k) => k,
            None => continue,
        };
        let (c, x, y) = (ti[k], ti[(k + 1) % 3], ti[(k + 2) % 3]);
        let tj = tris[j];
        let d = match (0..3).find(|&m| tj[(m + 1) % 3] == y && tj[(m + 2) % 3] == x) {
            Some(m) => tj[m],
            None => continue,
        };
        if c == d || edge_tris.contains_key(&edge_key(c, d)) {
            continue;
        }
        let (vc, vd, vx, vy) = (verts[c], verts[d], verts[x], verts[y]);
        if angle_at(vc, vx, vy) + angle_at(vd, vx, vy) <= std::f64::consts::PI + 1e-9 {
            continue;
        }
        if sagitta(c, d) > sagitta(x, y).max(tolerance) {
            continue;
        }
        let (new_i, new_j) = ([c, x, d], [d, y, c]);
        let (ni, nj) = (unit_normal(verts, &ti), unit_normal(verts, &tj));
        let old = [ni[0] + nj[0], ni[1] + nj[1], ni[2] + nj[2]];
        let l = dot(old, old).sqrt();
        if l == 0.0 {
            continue;
        }
        let old = [old[0] / l, old[1] / l, old[2] / l];
        if dot(unit_normal(verts, &new_i), old) <= 0.1
            || dot(unit_normal(verts, &new_j), old) <= 0.1
        {
            continue;
        }
        tris[i] = new_i;
        tris[j] = new_j;
        edge_tris.remove(&(a, b));
        edge_tris.insert(edge_key(c, d), vec![i, j]);
        // Edge x-d moves from tj to ti, and edge y-c from ti to tj.
        for (e, from, to) in [(edge_key(x, d), j, i), (edge_key(y, c), i, j)] {
            if let Some(list) = edge_tris.get_mut(&e) {
                for t in list.iter_mut() {
                    if *t == from {
                        *t = to;
                    }
                }
            }
        }
        stack.extend([
            edge_key(c, x),
            edge_key(x, d),
            edge_key(d, y),
            edge_key(y, c),
        ]);
        flips += 1;
    }
    flips
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kite_flips_to_its_short_diagonal() {
        // The long diagonal 0-1 faces angles of 152 degrees on either side.
        let verts = vec![
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [2.0, 0.5, 0.0],
            [2.0, -0.5, 0.0],
        ];
        let mut tris = vec![[0, 1, 2], [1, 0, 3]];
        assert_eq!(flip_to_delaunay(&verts, &mut tris, 0.0), 1);
        assert!(tris.iter().all(|t| t.contains(&2) && t.contains(&3)));
        for t in &tris {
            let n = tri_normal(&verts, t);
            assert!((n[2] - 2.0).abs() < 1e-12, "{t:?} has normal {n:?}");
        }
    }

    #[test]
    fn a_lone_triangle_and_a_square_on_its_circle_keep_their_edges() {
        let verts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let mut one = vec![[0, 1, 2]];
        assert_eq!(flip_to_delaunay(&verts, &mut one, 0.0), 0);
        // Either diagonal of a square is Delaunay: opposite angles of exactly
        // a half turn are left alone.
        let mut square = vec![[0, 1, 2], [0, 2, 3]];
        assert_eq!(flip_to_delaunay(&verts, &mut square, 0.0), 0);
        assert_eq!(square, vec![[0, 1, 2], [0, 2, 3]]);
    }

    #[test]
    fn a_twisted_cap_of_a_sphere_becomes_delaunay_facing_out() {
        // Rings 5 to 40 degrees from the pole of a unit sphere, each turned a
        // third of a step further than the last, every cell cut along the
        // same diagonal, and a fan round the pole.
        let n = 24;
        let rings = 8;
        let step = 2.0 * std::f64::consts::PI / n as f64;
        let mut verts = vec![[0.0, 0.0, 1.0]];
        for r in 1..=rings {
            let polar = (5.0 * r as f64).to_radians();
            for k in 0..n {
                let az = step * (k as f64 + r as f64 / 3.0);
                verts.push([polar.sin() * az.cos(), polar.sin() * az.sin(), polar.cos()]);
            }
        }
        let at = |r: usize, k: usize| 1 + (r - 1) * n + k % n;
        let mut tris = Vec::new();
        for k in 0..n {
            tris.push([0, at(1, k), at(1, k + 1)]);
        }
        for r in 1..rings {
            for k in 0..n {
                let (a, b, c, d) = (at(r, k), at(r + 1, k), at(r + 1, k + 1), at(r, k + 1));
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
        let count = tris.len();
        assert!(flip_to_delaunay(&verts, &mut tris, 0.0) > 0);
        assert_eq!(tris.len(), count);

        let mut opposite: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        for t in &tris {
            let n = tri_normal(&verts, t);
            let mid = [0, 1, 2].map(|i| (verts[t[0]][i] + verts[t[1]][i] + verts[t[2]][i]) / 3.0);
            assert!(dot(n, mid) > 0.0, "{t:?} faces inward");
            for k in 0..3 {
                opposite
                    .entry(edge_key(t[k], t[(k + 1) % 3]))
                    .or_default()
                    .push(t[(k + 2) % 3]);
            }
        }
        for ((a, b), across) in &opposite {
            if let [c, d] = across[..] {
                let sum = angle_at(verts[c], verts[*a], verts[*b])
                    + angle_at(verts[d], verts[*a], verts[*b]);
                assert!(
                    sum <= std::f64::consts::PI + 1e-9,
                    "edge {a}-{b} faces {sum} rad"
                );
            }
        }
    }
}
