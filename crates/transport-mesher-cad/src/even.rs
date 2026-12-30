//! Meshing a face again with near-equilateral triangles.

use std::collections::{BTreeMap, HashSet};

use springrep::geom::Surface;
use transport_mesher::remesh::remesh_face;
use transport_mesher::size_field::SizeField;

use super::check::cross_sq;
use super::{MIN_TRI_CROSS_SQ, ROW_SPACING};

/// Meshing a face again evenly may take this many times the triangles of its grid.
const MORE_TRIANGLES: f64 = 1.25;
/// Points each way a face's sizes are taken at to mesh it evenly.
const SIZE_SAMPLES: usize = 31;

/// Points in a face's parameter plane and the triangles between them.
pub(super) type PlaneTriangles = (Vec<[f64; 2]>, Vec<[usize; 3]>);

/// The quality a tenth of the triangles are below: 1 for equilateral, 0 for flat. Those a pole
/// flattens, which the mesh leaves out, do not count.
pub(super) fn low_quality(verts: &[[f64; 3]], triangles: &[[usize; 3]]) -> f64 {
    let mut quality: Vec<f64> = triangles
        .iter()
        .filter_map(|t| {
            let cross = cross_sq(verts, t);
            (cross >= MIN_TRI_CROSS_SQ).then(|| {
                let sides: f64 = (0..3)
                    .map(|k| {
                        let (p, q) = (verts[t[k]], verts[t[(k + 1) % 3]]);
                        (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>()
                    })
                    .sum();
                2.0 * 3f64.sqrt() * cross.sqrt() / sides
            })
        })
        .collect();
    if quality.is_empty() {
        return 1.0;
    }
    let tenth = quality.len() / 10;
    *quality.select_nth_unstable_by(tenth, f64::total_cmp).1
}

/// Mesh a face again with triangles as near equilateral as its boundary, which stays as
/// it is, lets them be: [`remesh_face`] at the size its curvature needs, and no longer than
/// `longest`.
///
/// `uvs` are its parameters in units of `scale`, as are those returned. None if its triangles
/// have no boundary to keep, if it would take many more of them ([`MORE_TRIANGLES`]), or if the
/// result is not bounded by it.
pub(super) fn remesh_evenly(
    surface: &Surface,
    uvs: &[[f64; 2]],
    triangles: &[[usize; 3]],
    scale: [f64; 2],
    (lin, ang): (f64, f64),
    longest: f64,
) -> Option<PlaneTriangles> {
    let mut loops: Vec<Vec<[f64; 2]>> = boundary_loops(triangles)?
        .into_iter()
        .map(|l| l.into_iter().map(|v| uvs[v]).collect())
        .collect();
    let area = |l: &[[f64; 2]]| -> f64 {
        (0..l.len())
            .map(|k| (l[k], l[(k + 1) % l.len()]))
            .map(|(a, b)| a[0] * b[1] - a[1] * b[0])
            .sum::<f64>()
            .abs()
    };
    let outer = (0..loops.len()).max_by(|&a, &b| area(&loops[a]).total_cmp(&area(&loops[b])))?;
    let outer = loops.swap_remove(outer);
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in &outer {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let n = SIZE_SAMPLES;
    let mut sizes = SizeField {
        nu: n,
        nv: n,
        u_min: lo[0],
        u_max: hi[0],
        v_min: lo[1],
        v_max: hi[1],
        target_h: Vec::with_capacity(n * n),
        metric_e: Vec::with_capacity(n * n),
        metric_f: Vec::with_capacity(n * n),
        metric_g: Vec::with_capacity(n * n),
    };
    for j in 0..n {
        for i in 0..n {
            // Clear of the ends, where a pole has no size along it.
            let at = |i: usize, k: usize| {
                let t = (i as f64 / (n - 1) as f64).clamp(0.25 / n as f64, 1.0 - 0.25 / n as f64);
                (lo[k] + t * (hi[k] - lo[k])) * scale[k]
            };
            let (u, v) = (at(i, 0), at(j, 1));
            let (_, su, sv) = surface.d1(u, v);
            let (suu, _, svv) = surface.d2(u, v);
            let normal = su.cross(sv);
            let area = normal.norm();
            let mut h = longest;
            for (d, dd) in [(su, suu), (sv, svv)] {
                let curvature = (normal.dot(dd) / area).abs() / d.dot(d);
                if curvature > 0.0 && curvature.is_finite() {
                    // An equilateral triangle sags as much as a chord 2/√3 times its side.
                    let chord = (ang / curvature).min((8.0 * lin / curvature).sqrt());
                    // No chord of 2 lin leaves its arc by more than lin, however tight the arc.
                    h = h.min((ROW_SPACING * chord).max(2.0 * lin));
                }
            }
            sizes.target_h.push(h);
            sizes.metric_e.push(su.dot(su) * scale[0] * scale[0]);
            sizes.metric_f.push(su.dot(sv) * scale[0] * scale[1]);
            sizes.metric_g.push(sv.dot(sv) * scale[1] * scale[1]);
        }
    }
    // How many equilateral triangles of those sizes fill the face. A face that bends much more one
    // way than the other, as a slender torus does, is meshed with fewer by the grid.
    let inside = area(&outer) - loops.iter().map(|l| area(l)).sum::<f64>();
    let count = (0..n * n)
        .map(|k| {
            let (e, f, g) = (sizes.metric_e[k], sizes.metric_f[k], sizes.metric_g[k]);
            (e * g - f * f).max(0.0).sqrt() / sizes.target_h[k].powi(2)
        })
        .sum::<f64>()
        / (n * n) as f64
        * (0.5 * inside)
        * (4.0 / 3f64.sqrt());
    if count.is_nan() || count > MORE_TRIANGLES * triangles.len() as f64 {
        return None;
    }
    let (points, even) = remesh_face(&outer, &loops, &sizes);
    let bounded: usize = boundary_loops(&even)?.iter().map(Vec::len).sum();
    let kept = outer.len() + loops.iter().map(Vec::len).sum::<usize>();
    (bounded == kept && points.iter().flatten().all(|x| x.is_finite())).then_some((points, even))
}

/// The loops of edges only one triangle has, each the way its triangles run. None if there are
/// none, or if two meet at a vertex.
pub(super) fn boundary_loops(triangles: &[[usize; 3]]) -> Option<Vec<Vec<usize>>> {
    let sides = || {
        triangles
            .iter()
            .flat_map(|t| (0..3).map(|k| (t[k], t[(k + 1) % 3])))
    };
    let all: HashSet<(usize, usize)> = sides().collect();
    let mut next: BTreeMap<usize, usize> = BTreeMap::new();
    for (a, b) in sides() {
        if !all.contains(&(b, a)) && next.insert(a, b).is_some() {
            return None;
        }
    }
    let mut loops = Vec::new();
    while let Some((start, mut at)) = next.pop_first() {
        let mut found = vec![start];
        while at != start {
            found.push(at);
            at = next.remove(&at)?;
        }
        loops.push(found);
    }
    (!loops.is_empty()).then_some(loops)
}

/// Whether a surface curves along both of its parameters, so that its faces get a grid of points.
pub(super) fn curved_both_ways(surface: &Surface) -> bool {
    !matches!(
        surface,
        Surface::Plane(_) | Surface::Cylinder(_) | Surface::Cone(_) | Surface::Extrusion(_)
    )
}
