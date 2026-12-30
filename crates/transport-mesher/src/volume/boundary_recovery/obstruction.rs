//! What stops a wanted edge from being in the mesh, and where to split it when
//! that cannot be moved out of the way.

use super::*;

/// The first thing the segment from `a` to `b` meets as it leaves `a`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Obstruction {
    /// Nothing: the edge is in the mesh.
    Recovered,
    /// The inside of `face`, which is the one opposite `a` in tet `ti`.
    CrossesFace { ti: usize, face: [usize; 3] },
    /// The inside of edge (u, v).
    CrossesEdge { u: usize, v: usize },
    /// Vertex `v`, which is on the segment.
    HitsVertex { v: usize },
    /// Unknown: no tet at `a` is on the way to `b`. The segment leaves the
    /// hull, or starts along something of no volume.
    Boundary,
}

/// Look for what the segment from `a` to `b` meets first, in the tets at `a`.
///
/// In a tet (a, x, y, z), the direction to `b` is a combination of those to x,
/// y and z, and by Cramer's rule each weight has the sign of the volume of the
/// tet with `b` in place of that corner. The segment goes through the tet when
/// no weight is negative, and it leaves through the corners whose weight is
/// not zero: a face for three, an edge for two, a vertex for one.
///
/// Tets that touch `b` too are looked at like any other: for a short segment
/// the face in the way is often between a tet at `a` and one at `b`.
pub(super) fn first_obstruction(tets: &Delaunay3D, a: usize, b: usize) -> Obstruction {
    if edge_exists_in_tets(tets, a, b) {
        return Obstruction::Recovered;
    }
    let mut found = Obstruction::Boundary;
    for ti in tets_incident_to_vertex(tets, a) {
        let verts = tets.tets[ti].verts;
        let volume = |verts: [usize; 4]| {
            let [p, q, r, s] = verts.map(|v| tets.vertices[v]);
            orient_3d(p, q, r, s)
        };
        let whole = volume(verts);
        if whole == 0.0 {
            continue;
        }
        let mut through = [a; 3];
        let mut count = 0;
        let mut outside = false;
        for corner in (0..4).filter(|&k| verts[k] != a) {
            let mut turned = verts;
            turned[corner] = b;
            let weight = volume(turned) * whole.signum();
            outside |= weight < 0.0;
            if weight > 0.0 {
                through[count] = verts[corner];
                count += 1;
            }
        }
        if outside {
            continue;
        }
        // A tet with a face in the way settles it. The segment runs along the
        // side of a tet otherwise, which all the tets on that side report.
        match (count, found) {
            (3, _) => return Obstruction::CrossesFace { ti, face: through },
            (2, Obstruction::Boundary | Obstruction::HitsVertex { .. }) => {
                let [u, v, _] = through;
                found = Obstruction::CrossesEdge { u, v };
            }
            (1, Obstruction::Boundary) if is_between(tets, a, through[0], b) => {
                found = Obstruction::HitsVertex { v: through[0] };
            }
            _ => {}
        }
    }
    found
}

/// Is the foot of vertex `v` on the segment (a, b) clear of both its ends?
fn is_between(tets: &Delaunay3D, a: usize, v: usize, b: usize) -> bool {
    let [a, v, b] = [a, v, b].map(|x| tets.vertices[x]);
    let along = foot(v, a, b);
    along > 1e-9 && along < 1.0 - 1e-9
}

/// How far along the segment from `a` (0) to `b` (1) the point nearest `p` on
/// its line is.
fn foot(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let along: f64 = (0..3).map(|k| (p[k] - a[k]) * (b[k] - a[k])).sum();
    let length2: f64 = (0..3).map(|k| (b[k] - a[k]).powi(2)).sum();
    along / length2
}

/// Where to split a segment that crosses nothing it could be split at: beside
/// the vertex that sees it under the largest angle.
///
/// That vertex is what keeps the segment out of the Delaunay
/// tetrahedralization, as every sphere through the segment that has it outside
/// is large; Si and Gaertner (2005) call it the segment's reference point. With
/// a point beside it, neither half has it in the smallest sphere through that
/// half.
///
/// Vertices beside the ends of the segment, or on it, are left out: a point
/// there would all but coincide with one there is.
pub(super) fn split_beside_nearest_vertex(
    tets: &Delaunay3D,
    a: usize,
    b: usize,
) -> Option<[f64; 3]> {
    let (pa, pb) = (tets.vertices[a], tets.vertices[b]);
    let distance2 =
        |p: [f64; 3], q: [f64; 3]| -> f64 { (0..3).map(|k| (p[k] - q[k]).powi(2)).sum() };
    let length2 = distance2(pa, pb);
    if length2 <= 0.0 {
        return None;
    }
    let mut widest: Option<(f64, [f64; 3])> = None;
    for (v, &p) in tets.vertices.iter().enumerate() {
        let along = foot(p, pa, pb);
        if v == a || v == b || !(GRAZE_T_BAND..=1.0 - GRAZE_T_BAND).contains(&along) {
            continue;
        }
        let beside = lerp(pa, pb, along);
        if distance2(p, beside) <= length2 * 1e-24 {
            continue;
        }
        let towards: f64 = (0..3).map(|k| (pa[k] - p[k]) * (pb[k] - p[k])).sum();
        let cosine = towards / (distance2(p, pa) * distance2(p, pb)).sqrt();
        if widest.is_none_or(|(least, _)| cosine < least) {
            widest = Some((cosine, beside));
        }
    }
    widest.map(|(_, beside)| beside)
}
