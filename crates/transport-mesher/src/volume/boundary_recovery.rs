#![allow(clippy::needless_range_loop)]
use super::delaunay3d::{self, Delaunay3D, INFINITE, Tet};
/// Boundary recovery for Delaunay tetrahedralizations.
///
/// After Bowyer-Watson insertion of all surface vertices, the resulting
/// Delaunay tet mesh may not contain all boundary edges and faces from
/// the input surface mesh. This module recovers missing boundary edges
/// via local flip operations (2-to-3 and 3-to-2 flips).
///
/// References:
/// - George, Hecht and Saltel, "Automatic mesh generator with specified
///   boundary", Comput. Methods Appl. Mech. Eng. 92 (1991): recovering boundary
///   edges and faces by flips and added points.
/// - Si and Gaertner, "Meshing piecewise linear complexes by constrained
///   Delaunay tetrahedralizations", 14th Int. Meshing Roundtable (2005):
///   segment splitting and cavity retetrahedralization.
/// - Joe, "Construction of three-dimensional Delaunay triangulations using
///   local transformations", Comput. Aided Geom. Des. 8 (1991): Lawson flips
///   in three dimensions.
/// - Shewchuk, "Two discrete optimization algorithms for the topological
///   improvement of tetrahedral meshes" (2002): removing an edge by
///   retriangulating its ring.
use super::dethash::{HashMap, HashSet};
use super::predicates3d::{in_sphere, orient_3d, orient_3d_sos};
use crate::vec3::lerp;

mod cavity;
mod flips;
mod obstruction;
mod segments;
use cavity::recover_face_by_cavity;
use flips::clear_edge;
pub use flips::{flip_face, make_delaunay_at, remove_edge};
use obstruction::{Obstruction, first_obstruction, split_beside_nearest_vertex};
pub use segments::recover_segments_with_steiner;

/// Check if a tet contains the INFINITE (hull) vertex.
fn is_hull_tet(t: &Tet) -> bool {
    t.verts.contains(&INFINITE)
}

/// Summed |finite volume| of the live tets in `idxs`. Hull tets are skipped.
fn flipvol_of(tets: &Delaunay3D, idxs: &[usize]) -> f64 {
    idxs.iter()
        .filter(|&&i| tets.is_live(i) && !is_hull_tet(&tets.tets[i]))
        .map(|&i| {
            let v = tets.tets[i].verts;
            orient_3d(
                tets.vertices[v[0]],
                tets.vertices[v[1]],
                tets.vertices[v[2]],
                tets.vertices[v[3]],
            )
            .abs()
                / 6.0
        })
        .fold(0.0, |sum, v| sum + v)
}

/// Summed |finite volume| of CANDIDATE tets given as vertex quadruples
/// (pre-commit - nothing allocated yet). Hull candidates (INFINITE) skipped.
fn flipvol_of_candidates(tets: &Delaunay3D, cands: &[[usize; 4]]) -> f64 {
    let mut s = 0.0;
    for v in cands {
        if v.contains(&INFINITE) {
            continue;
        }
        s += orient_3d(
            tets.vertices[v[0]],
            tets.vertices[v[1]],
            tets.vertices[v[2]],
            tets.vertices[v[3]],
        )
        .abs()
            / 6.0;
    }
    s
}

/// TRANSACTIONAL VOLUME GUARD: a flip replaces a set of tets with
/// another set that must tile the SAME region, so the summed finite volume is
/// invariant. The orientation/convexity predicates in the primitives are
/// necessary but NOT sufficient on reflex / near-degenerate configurations -
/// flips were committing with overlaps (4-4 flips, Δ>0) and gaps
/// (3-2 flips, Δ<0) that accumulated to exactly the carve overshoot the
/// volume gate rejects. Volume equality is the ground-truth tiling condition;
/// a flip that fails it is geometrically invalid and must be a no-op (the
/// caller falls through to other strategies / Steiner refinement, which are
/// exact). Tolerance is relative (exact-arithmetic-clean flips match to ~1
/// ulp; real leaks are many orders larger).
fn flip_volume_ok(old: f64, new: f64) -> bool {
    (new - old).abs() <= (old.max(new) * 1e-9).max(1e-12)
}

/// An active geometric constraint that flips must not destroy.
///
/// During boundary recovery we flip the mesh to introduce a wanted edge or
/// face. A flip is only *eligible* if the new element it creates does not
/// cross the constraint in its interior - otherwise it would push the mesh
/// further from the boundary it is trying to recover (or worse, sever a
/// boundary feature that is already present).
///
/// Vertex indices are indices into `Delaunay3D::vertices`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Constraint {
    /// No constraint - every (otherwise valid) flip is eligible.
    None,
    /// A boundary edge (u, v) that must not be crossed in its interior.
    Edge(usize, usize),
    /// A boundary face {a, b, c} that must not be crossed in its interior.
    Face([usize; 3]),
}

/// Exact test: do the open segments `seg1=(verts[s1[0]], verts[s1[1]])` and
/// `seg2=(verts[s2[0]], verts[s2[1]])` cross in their interior?
///
/// Returns true only if the two segments are coplanar, properly intersect
/// (not merely touch at a shared endpoint), and the crossing point lies
/// strictly inside *both* segments. Endpoints shared between the segments are
/// not crossings. Uses exact `orient_3d` throughout.
fn segments_cross_interior(verts: &[[f64; 3]], s1: [usize; 2], s2: [usize; 2]) -> bool {
    let (ia, ib) = (s1[0], s1[1]);
    let (ic, id) = (s2[0], s2[1]);
    // Shared endpoints never count as an interior crossing.
    if ia == ic || ia == id || ib == ic || ib == id {
        return false;
    }
    let a = verts[ia];
    let b = verts[ib];
    let c = verts[ic];
    let d = verts[id];
    // Must be coplanar for the segments to cross at a point.
    if orient_3d(a, b, c, d) != 0.0 {
        return false;
    }
    // In the common plane, (c,d) crosses (a,b) iff c and d straddle line ab
    // AND a and b straddle line cd. We test straddling with orient_3d using
    // an auxiliary off-plane apex; the sign of orient_3d(a, b, x, apex)
    // reports which side of line ab the point x lies on within the plane.
    let n = {
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ]
    };
    let apex = [a[0] + n[0], a[1] + n[1], a[2] + n[2]];
    let s_c = orient_3d(a, b, c, apex);
    let s_d = orient_3d(a, b, d, apex);
    // c and d must be on strictly opposite sides of line ab.
    if s_c == 0.0 || s_d == 0.0 || (s_c > 0.0) == (s_d > 0.0) {
        return false;
    }
    let s_a = orient_3d(c, d, a, apex);
    let s_b = orient_3d(c, d, b, apex);
    !(s_a == 0.0 || s_b == 0.0 || (s_a > 0.0) == (s_b > 0.0))
}

/// Does the edge (eu, ev) cross the active `constraint` in its interior?
///
/// Used as the "new element" test for a 2-3 flip (the new shared edge).
fn edge_crosses_constraint(
    tets: &Delaunay3D,
    eu: usize,
    ev: usize,
    constraint: &Constraint,
) -> bool {
    match *constraint {
        Constraint::None => false,
        Constraint::Edge(cu, cv) => segments_cross_interior(&tets.vertices, [eu, ev], [cu, cv]),
        Constraint::Face([ca, cb, cc]) => {
            // The new edge crosses the constraint face if the (open) segment
            // pierces the (open) triangle interior. Skip if the edge shares a
            // vertex with the face (touching is allowed).
            if eu == ca || eu == cb || eu == cc || ev == ca || ev == cb || ev == cc {
                return false;
            }
            segment_intersects_triangle(
                tets.vertices[eu],
                tets.vertices[ev],
                tets.vertices[ca],
                tets.vertices[cb],
                tets.vertices[cc],
            )
        }
    }
}

/// Does the face (fa, fb, fc) cross the active `constraint` in its interior?
///
/// Used as the "new element" test for a 3-2 flip (the new shared face). A
/// triangle crosses a constraint *edge* if that edge pierces the triangle
/// interior; it crosses a constraint *edge segment* if one of the triangle's
/// own edges crosses the constraint edge. A triangle crossing a constraint
/// *face* is handled by checking edge-vs-face for each triangle edge.
fn face_crosses_constraint(
    tets: &Delaunay3D,
    fa: usize,
    fb: usize,
    fc: usize,
    constraint: &Constraint,
) -> bool {
    match *constraint {
        Constraint::None => false,
        Constraint::Edge(cu, cv) => {
            // 1) The constraint edge pierces the new triangle's interior.
            if cu != fa
                && cu != fb
                && cu != fc
                && cv != fa
                && cv != fb
                && cv != fc
                && segment_intersects_triangle(
                    tets.vertices[cu],
                    tets.vertices[cv],
                    tets.vertices[fa],
                    tets.vertices[fb],
                    tets.vertices[fc],
                )
            {
                return true;
            }
            // 2) One of the triangle's edges crosses the constraint edge in
            //    its interior (coplanar diagonal-type crossing).
            for &(eu, ev) in &[(fa, fb), (fb, fc), (fc, fa)] {
                if segments_cross_interior(&tets.vertices, [eu, ev], [cu, cv]) {
                    return true;
                }
            }
            false
        }
        Constraint::Face([ca, cb, cc]) => {
            // The new triangle crosses the constraint face if any of its edges
            // pierces the constraint-face interior.
            for &(eu, ev) in &[(fa, fb), (fb, fc), (fc, fa)] {
                if eu == ca || eu == cb || eu == cc || ev == ca || ev == cb || ev == cc {
                    continue;
                }
                if segment_intersects_triangle(
                    tets.vertices[eu],
                    tets.vertices[ev],
                    tets.vertices[ca],
                    tets.vertices[cb],
                    tets.vertices[cc],
                ) {
                    return true;
                }
            }
            false
        }
    }
}

/// Validate tet mesh adjacency and orientation (debug builds only).
///
/// Checks:
/// - No tet has negative volume
/// - Adjacency is symmetric (if tet A says neighbor on face F is tet B,
///   then B says its neighbor on the corresponding face is A)
///
/// Issues are logged to stderr rather than panicking: recovery should leave
/// none, but the final mesh is checked on its own and may still be right.
#[cfg(debug_assertions)]
fn debug_validate_tets(tets: &Delaunay3D) {
    let mut neg_vol_count = 0usize;
    let mut adj_broken_count = 0usize;

    for (i, tet) in tets.tets.iter().enumerate() {
        if !tets.is_live(i) || is_hull_tet(tet) {
            continue;
        }
        // Check positive volume
        let v = &tet.verts;
        let vol = orient_3d(
            tets.vertices[v[0]],
            tets.vertices[v[1]],
            tets.vertices[v[2]],
            tets.vertices[v[3]],
        );
        if vol < -1e-30 {
            neg_vol_count += 1;
        }
        // Check adjacency symmetry
        for fi in 0..4 {
            let neighbor = tet.adj[fi];
            if neighbor == usize::MAX || !tets.is_live(neighbor) {
                continue;
            }
            let ntet = &tets.tets[neighbor];
            let found = ntet.adj.contains(&i);
            if !found {
                adj_broken_count += 1;
            }
        }
    }

    if neg_vol_count > 0 || adj_broken_count > 0 {
        log::warn!(
            "debug_validate_tets: {neg_vol_count} negative-volume tet(s), \
             {adj_broken_count} broken adjacency link(s)"
        );
    }
}

/// Recover boundary edges in the Delaunay tetrahedralization.
///
/// For each edge (a, b) in the input boundary that is NOT already present
/// as a tet edge, perform local flips to recover it.
///
/// Returns `(recovered, failed, failed_edges)`.
pub fn recover_edges(
    tets: &mut Delaunay3D,
    boundary_edges: &[(usize, usize)],
) -> (usize, usize, Vec<[usize; 2]>) {
    let mut recovered = 0;
    let mut failed = 0;
    let mut failed_edges = Vec::new();

    for &(a, b) in boundary_edges {
        if edge_exists_in_tets(tets, a, b) {
            continue; // already present
        }
        if flip_to_segment(tets, a, b) {
            recovered += 1;
        } else {
            failed += 1;
            failed_edges.push([a, b]);
        }
    }

    #[cfg(debug_assertions)]
    debug_validate_tets(tets);

    (recovered, failed, failed_edges)
}

/// Check whether edge (a, b) exists in any live tet.
///
/// O(degree) via the incidence index when active (a tet has edge (a,b) iff it
/// contains both, so only tets incident to `a` can qualify); falls back to the
/// O(#tets) scan when the index is not built (standalone/unit-test use).
pub fn edge_exists_in_tets(tets: &Delaunay3D, a: usize, b: usize) -> bool {
    if tets.index_active() {
        for &ti in tets.incident_tets(a) {
            let ti = ti as usize;
            if tets.is_live(ti) && tets.tets[ti].verts.contains(&b) {
                return true;
            }
        }
        return false;
    }
    for (i, tet) in tets.tets.iter().enumerate() {
        if !tets.is_live(i) {
            continue;
        }
        let v = &tet.verts;
        let has_a = v[0] == a || v[1] == a || v[2] == a || v[3] == a;
        let has_b = v[0] == b || v[1] == b || v[2] == b || v[3] == b;
        if has_a && has_b {
            return true;
        }
    }
    false
}

/// Find all live FINITE tets that contain vertex `v`. O(degree) via the index.
fn tets_incident_to_vertex(tets: &Delaunay3D, v: usize) -> Vec<usize> {
    let mut result = Vec::new();
    if tets.index_active() {
        for &ti in tets.incident_tets(v) {
            let ti = ti as usize;
            if tets.is_live(ti) && !is_hull_tet(&tets.tets[ti]) {
                result.push(ti);
            }
        }
        return result;
    }
    for (i, tet) in tets.tets.iter().enumerate() {
        if !tets.is_live(i) || is_hull_tet(tet) {
            continue;
        }
        if tet.verts.contains(&v) {
            result.push(i);
        }
    }
    result
}

/// Determine whether the line segment from point `a` to point `b`
/// intersects the interior of triangle (p, q, r).
///
/// This is the core geometric test for finding blocking faces.
/// Returns true if segment AB passes through the open interior of triangle PQR.
fn segment_intersects_triangle(
    a: [f64; 3],
    b: [f64; 3],
    p: [f64; 3],
    q: [f64; 3],
    r: [f64; 3],
) -> bool {
    // The segment AB intersects triangle PQR if:
    // 1) A and B are on opposite sides of plane(PQR)
    // 2) The intersection point lies inside the triangle

    let o_a = orient_3d(p, q, r, a);
    let o_b = orient_3d(p, q, r, b);

    // Both on same side or on the plane => no proper crossing
    if o_a * o_b >= 0.0 {
        return false;
    }

    // A and B are on opposite sides. Now check if the crossing point
    // is inside triangle PQR. This is equivalent to checking that
    // the edge AB is on the same side of each edge of the triangle
    // when projected along the triangle normal.
    //
    // Equivalently, we can use orient_3d tests:
    // The intersection is inside PQR iff:
    //   orient_3d(a, b, p, q) * orient_3d(a, b, p, r) <= 0  (not sufficient alone)
    //
    // Better approach: parametric intersection. But we can use the
    // signed volumes approach from Devillers & Guigue:
    // The segment AB crosses triangle PQR iff all three "side" tests
    // have the same sign:
    let o1 = orient_3d(a, b, p, q);
    let o2 = orient_3d(a, b, q, r);
    let o3 = orient_3d(a, b, r, p);

    // All same sign (all positive or all negative) means intersection
    // inside the triangle. Zero means on an edge (we treat as not
    // blocking to avoid ambiguity).
    if o1 == 0.0 || o2 == 0.0 || o3 == 0.0 {
        return false;
    }

    (o1 > 0.0 && o2 > 0.0 && o3 > 0.0) || (o1 < 0.0 && o2 < 0.0 && o3 < 0.0)
}

/// Find the point where segment (a, b) FIRST crosses a finite tet face,
/// measured from `a`. Used by conforming segment recovery: inserting a Steiner
/// point here removes that crossing (it lies on the crossed face AND on the
/// segment). Returns `None` if the segment crosses no finite face interior
/// (e.g. it already runs along existing edges/faces). The returned point lies
/// strictly between `a` and `b` (parameter in (eps, 1-eps)).
fn first_segment_crossing_point(tets: &Delaunay3D, a: usize, b: usize) -> Option<[f64; 3]> {
    first_segment_crossing_point_impl(tets, a, b, true, 1e-9)
}

/// Fraction of the segment length within which a crossing counts as GRAZING
/// an endpoint (rejected by the Steiner filter: splitting essentially at an
/// endpoint spawns a sliver whose faces are grazed again - a
/// non-terminating cascade). Shared by the rejection filter and the
/// past-the-graze rescan below so they can never disagree.
const GRAZE_T_BAND: f64 = 1e-2;

/// First crossing of segment (a, b) PAST the endpoint-grazing band: the
/// minimum-parameter face crossing with `t ∈ (GRAZE_T_BAND, 1−GRAZE_T_BAND)`,
/// endpoint-incident tets included. The curved-wall long-chord class
/// enters the mesh at a shallow angle, so its FIRST crossing grazes an
/// endpoint and gets rejected - but the chord crosses many more faces, and
/// splitting at the first non-grazing one is exactly as conformal and
/// productive (it removes that crossing). O(#tets); only runs after the
/// normal pick was rejected.
fn first_segment_crossing_point_past_graze(
    tets: &Delaunay3D,
    a: usize,
    b: usize,
) -> Option<[f64; 3]> {
    first_segment_crossing_point_impl(tets, a, b, false, GRAZE_T_BAND)
}

/// Mesh edge passing exactly THROUGH a segment endpoint:
/// endpoint `e ∈ {a, b}` lies ON the open edge (u, v) within the codebase's
/// dust standard (`dist² ≤ |uv|²·1e-24`, the vertex-on-edge tolerance), with
/// the projection strictly interior. This is exactly the voe class - but the
/// march never reports it here (the surrounding configuration is the
/// near-tangent plane where `first_obstruction` dead-ends), so it needs a direct
/// scan. The caller resolves it topologically via `split_edge_at_vertex`
/// (no Steiner point, the same machinery as the vertex-on-edge class,
/// including the sliver-cluster surgery for rings already containing the
/// vertex).
/// Protected (surface) edges are skipped. O(#tets); failure-path only.
fn edge_through_endpoint(
    tets: &Delaunay3D,
    a: usize,
    b: usize,
    psegs: &HashSet<(usize, usize)>,
) -> Option<(usize, usize, usize)> {
    let mut seen: HashSet<(usize, usize)> = HashSet::default();
    for (i, tet) in tets.tets.iter().enumerate() {
        if !tets.is_live(i) || is_hull_tet(tet) {
            continue;
        }
        let v = tet.verts;
        for &[ei, ej] in &[[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]] {
            let (u, w) = (v[ei], v[ej]);
            if u == a || u == b || w == a || w == b {
                continue;
            }
            let key = (u.min(w), u.max(w));
            if !seen.insert(key) || psegs.contains(&key) {
                continue;
            }
            let pu = tets.vertices[u];
            let pw = tets.vertices[w];
            let d = [pw[0] - pu[0], pw[1] - pu[1], pw[2] - pu[2]];
            let l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if l2 <= 0.0 {
                continue;
            }
            for &e in &[a, b] {
                let pe = tets.vertices[e];
                let r = [pe[0] - pu[0], pe[1] - pu[1], pe[2] - pu[2]];
                let s = (r[0] * d[0] + r[1] * d[1] + r[2] * d[2]) / l2;
                if !(1e-6..=1.0 - 1e-6).contains(&s) {
                    continue;
                }
                let proj = [pu[0] + s * d[0], pu[1] + s * d[1], pu[2] + s * d[2]];
                let dist2 = (pe[0] - proj[0]).powi(2)
                    + (pe[1] - proj[1]).powi(2)
                    + (pe[2] - proj[2]).powi(2);
                if dist2 <= l2 * 1e-24 {
                    return Some((u, w, e));
                }
            }
        }
    }
    None
}

/// NEAR-COPLANAR BLOCKING EDGE:
/// the segment lies within fp dust of a mesh face's plane and crosses that
/// face IN-PLANE - so the elementary obstruction is a mesh EDGE (u, v)
/// crossing the open segment at near-zero separation, exactly the
/// coplanar `CrossesEdge` with `orient_3d(a,b,u,v) ≈ 1e-16` instead of an
/// exact zero. The march cannot see it (no transversal crossing exists) and
/// every flip is rejected by the volume guards (near-zero children).
///
/// The convergent resolution mirrors the 2-D constrained insertion realized
/// through Steiner topology instead of flips: split the blocking edge AT the
/// crossing point, placed exactly ON the segment (surface geometry is
/// preserved; the point is within dust of (u, v), so `insert_steiner_local`
/// classifies it on-edge and `split_edge_on_constraint` performs the
/// topological split). Each such split consumes one crossing edge; the
/// sub-segments then close by flips - finitely many crossing edges, so this
/// terminates like its 2-D counterpart.
///
/// Returns the crossing point with the SMALLEST parameter along (a, b) among
/// mesh edges that cross the open segment with: both endpoints off the
/// segment's vertices, not a protected surface segment (two surface segments
/// at dust distance is a surface self-touch - out of scope), crossing
/// parameters interior on both (the near-vertex cases belong to the
/// reference-point / voe machinery), and inter-segment distance within the
/// codebase's established dust standard (`dist² ≤ |ab|²·1e-24`, the
/// vertex-on-edge tolerance). O(#tets); failure-path only.
fn nearest_inplane_edge_crossing(
    tets: &Delaunay3D,
    a: usize,
    b: usize,
    psegs: &HashSet<(usize, usize)>,
) -> Option<[f64; 3]> {
    let pa = tets.vertices[a];
    let pb = tets.vertices[b];
    let d1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
    let l1 = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
    if l1 <= 0.0 {
        return None;
    }
    let mut seen: HashSet<(usize, usize)> = HashSet::default();
    let mut best: Option<(f64, [f64; 3])> = None; // (t, point)
    for (i, tet) in tets.tets.iter().enumerate() {
        if !tets.is_live(i) || is_hull_tet(tet) {
            continue;
        }
        let v = tet.verts;
        for &[ei, ej] in &[[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]] {
            let (u, w) = (v[ei], v[ej]);
            if u == a || u == b || w == a || w == b {
                continue;
            }
            let key = (u.min(w), u.max(w));
            if !seen.insert(key) || psegs.contains(&key) {
                continue;
            }
            let pu = tets.vertices[u];
            let pw = tets.vertices[w];
            let d2 = [pw[0] - pu[0], pw[1] - pu[1], pw[2] - pu[2]];
            let l2 = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
            if l2 <= 0.0 {
                continue;
            }
            // Closest approach of the two infinite lines: solve
            //   [ l1   -d12 ] [t]   [ r·d1 ]
            //   [ d12  -l2  ] [s] = [ r·d2 ]   with r = pu - pa.
            let d12 = d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2];
            let denom = l1 * l2 - d12 * d12;
            // Near-parallel lines never "cross"; skip (relative test).
            if denom <= l1 * l2 * 1e-12 {
                continue;
            }
            let r = [pu[0] - pa[0], pu[1] - pa[1], pu[2] - pa[2]];
            let rd1 = r[0] * d1[0] + r[1] * d1[1] + r[2] * d1[2];
            let rd2 = r[0] * d2[0] + r[1] * d2[1] + r[2] * d2[2];
            let t = (rd1 * l2 - rd2 * d12) / denom;
            let s = (rd1 * d12 - rd2 * l1) / denom;
            // Interior on both: near-endpoint crossings belong to the
            // grazing / reference-point / voe layers.
            if !(GRAZE_T_BAND..=1.0 - GRAZE_T_BAND).contains(&t)
                || !(GRAZE_T_BAND..=1.0 - GRAZE_T_BAND).contains(&s)
            {
                continue;
            }
            if best.map(|(bt, _)| t >= bt).unwrap_or(false) {
                continue; // already have an earlier crossing
            }
            let p1 = [pa[0] + t * d1[0], pa[1] + t * d1[1], pa[2] + t * d1[2]];
            let p2 = [pu[0] + s * d2[0], pu[1] + s * d2[1], pu[2] + s * d2[2]];
            let dist2 = (p1[0] - p2[0]).powi(2) + (p1[1] - p2[1]).powi(2) + (p1[2] - p2[2]).powi(2);
            if dist2 > l1 * 1e-24 {
                continue; // not an in-plane (dust-level) crossing
            }
            best = Some((t, p1));
        }
    }
    best.map(|(_, p)| p)
}

/// Like [`first_segment_crossing_point`] but INCLUDES endpoint-incident tets
/// (does NOT skip tets containing `a` or `b`). The first crossing along the
/// march from `a` can lie on a face of an endpoint-incident tet - exactly the
/// case the skip-endpoint scan (and `first_obstruction`, when the chord exits the
/// hull at a reflex vertex) cannot see. Faces touching BOTH endpoints are still
/// skipped (a face through `a` or `b` is not a true interior obstruction unless
/// the opposite endpoint is off it, which the strict-straddle test enforces).
fn first_segment_crossing_point_incl_endpoints(
    tets: &Delaunay3D,
    a: usize,
    b: usize,
) -> Option<[f64; 3]> {
    first_segment_crossing_point_impl(tets, a, b, false, 1e-9)
}

/// `t_band`: crossings with parameter within `t_band` of either endpoint are
/// skipped (1e-9 = strictly-interior only; GRAZE_T_BAND = also skip the
/// endpoint-grazing zone).
fn first_segment_crossing_point_impl(
    tets: &Delaunay3D,
    a: usize,
    b: usize,
    skip_endpoint_tets: bool,
    t_band: f64,
) -> Option<[f64; 3]> {
    let pa = tets.vertices[a];
    let pb = tets.vertices[b];
    let dir = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];

    let mut best_t = f64::INFINITY;
    let mut best_pt: Option<[f64; 3]> = None;

    for (i, tet) in tets.tets.iter().enumerate() {
        if !tets.is_live(i) || is_hull_tet(tet) {
            continue;
        }
        if skip_endpoint_tets && (tet.verts.contains(&a) || tet.verts.contains(&b)) {
            continue;
        }
        for fi in 0..4 {
            let face = delaunay3d::opposite_face(tet.verts, fi);
            // A face containing `a` or `b` cannot be a true interior crossing of
            // the open segment (the strict-straddle test below would reject it
            // anyway, but skip early to avoid spurious near-endpoint hits).
            if face.contains(&a) || face.contains(&b) {
                continue;
            }
            let p = tets.vertices[face[0]];
            let q = tets.vertices[face[1]];
            let r = tets.vertices[face[2]];
            if !segment_intersects_triangle(pa, pb, p, q, r) {
                continue;
            }
            // Parametric intersection of segment with the triangle's plane.
            let n = {
                let pq = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                let pr = [r[0] - p[0], r[1] - p[1], r[2] - p[2]];
                [
                    pq[1] * pr[2] - pq[2] * pr[1],
                    pq[2] * pr[0] - pq[0] * pr[2],
                    pq[0] * pr[1] - pq[1] * pr[0],
                ]
            };
            let denom = dir[0] * n[0] + dir[1] * n[1] + dir[2] * n[2];
            if denom.abs() < 1e-30 {
                continue; // segment parallel to face plane
            }
            let ap = [p[0] - pa[0], p[1] - pa[1], p[2] - pa[2]];
            let t = (ap[0] * n[0] + ap[1] * n[1] + ap[2] * n[2]) / denom;
            // Keep crossings outside the excluded endpoint bands only.
            if t <= t_band || t >= 1.0 - t_band {
                continue;
            }
            if t < best_t {
                best_t = t;
                best_pt = Some([pa[0] + t * dir[0], pa[1] + t * dir[1], pa[2] + t * dir[2]]);
            }
        }
    }
    best_pt
}

/// Recover a missing boundary face (a, b, c) by flipping the WRONG diagonal
/// edge of its coplanar quad across the full ring of tets around that edge -
/// including hull tets.
///
/// The quad is {a, b, c, x} for some 4th corner `x`. The wanted face splits the
/// quad on the wanted diagonal (d0, d1) - two of {a, b, c}. The OTHER (wrong)
/// diagonal connects the third face vertex `w` to the 4th corner `x`, and is
/// the edge currently present in the mesh. That wrong-diagonal edge (w, x) is
/// shared by a ring of tets; on a cube boundary the ring is 2 interior + 2 hull
/// tets. Flipping (w, x) → (d0, d1) with the hull-aware [`remove_edge`] makes both
/// the interior and the hull adopt the wanted diagonal, so the carve no longer
/// leaks. Returns true iff (a, b, c) exists afterwards. A failed flip is a
/// no-op (transactional), so this never regresses the mesh.
fn recover_face_by_ring_flip(tets: &mut Delaunay3D, a: usize, b: usize, c: usize) -> bool {
    if face_exists_in_tets(tets, a, b, c) {
        return true;
    }
    let face = [a, b, c];
    // The wrong diagonals: edges from a face vertex w that cross the opposite
    // side of the face, so that the two are the diagonals of a planar quad.
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    for [w, d0, d1] in [[a, b, c], [b, c, a], [c, a, b]] {
        let mut ends: Vec<usize> = tets_incident_to_vertex(tets, w)
            .into_iter()
            .flat_map(|t| tets.tets[t].verts)
            .filter(|x| !face.contains(x))
            .collect();
        ends.sort_unstable();
        ends.dedup();
        ends.retain(|&x| segments_cross_interior(&tets.vertices, [d0, d1], [w, x]));
        candidates.extend(ends.into_iter().map(|x| (w.min(x), w.max(x))));
    }
    candidates.sort();
    candidates.dedup();

    for (p, q) in candidates {
        if !edge_exists_in_tets(tets, p, q) {
            continue;
        }
        // The flip must not pierce the wanted boundary face; guard with it.
        if remove_edge(tets, p, q, &Constraint::Face(face)).is_some()
            && face_exists_in_tets(tets, a, b, c)
        {
            return true;
        }
    }
    false
}

/// General flip-based boundary FACET recovery.
///
/// The coplanar-quad recovery ([`recover_face_by_ring_flip`]) only handles the case where the
/// wanted facet and the obstructing edge are the two diagonals of a single planar quad. On CURVED
/// surfaces (Cone, Capsule, Hemisphere, TruncatedCone), thin/annular walls (Pipe,
/// ThinWalledCylinder) and non-convex solids (LShaped) a missing boundary facet (a, b, c) is
/// instead pierced by an *arbitrary* interior mesh edge (d, e) - that piercing edge is exactly
/// why the facet is absent.
///
/// This recovers the facet by repeatedly removing such an obstruction: find an
/// interior edge (d, e) that pierces the interior of triangle (a, b, c) and
/// reduce its star with the hull-aware [`remove_edge`], guarded by
/// `Constraint::Face([a, b, c])` so no flip may itself cross the wanted facet
/// (which would push the mesh further from the boundary). Repeat until the
/// facet is present or no piercing edge can be flipped.
///
/// Boundary vertices are never moved and no points are added. Every flip is
/// transactional, so a failed attempt is a true no-op - this never regresses
/// the mesh. Returns true iff (a, b, c) exists afterwards. A `false` return
/// means a genuine Schoenhardt/Steiner case (every piercing edge is
/// unflippable) that a later phase must handle.
///
/// The facet's three EDGES must be present first. The conforming path runs a
/// global edge-recovery pass (`recover_edges`) before face recovery; a facet
/// whose edge is still missing afterwards is on a region edge recovery could not
/// resolve, so we bail cheaply rather than re-running the expensive edge
/// recovery per facet.
fn recover_face_by_edge_flips(tets: &mut Delaunay3D, a: usize, b: usize, c: usize) -> bool {
    if face_exists_in_tets(tets, a, b, c) {
        return true;
    }

    // The facet's three EDGES must be present before it can close. The global
    // `recover_edges` pass (run before face recovery in `mesh_volume_conforming`)
    // already attempted every boundary edge; a facet whose edge is still missing
    // is on a region the edge recovery could not resolve, so the facet is not
    // flip-recoverable here either. Bail cheaply rather than re-running the
    // (expensive) edge recovery per facet - that would scan the whole mesh
    // hundreds of times on thin-walled models that ultimately fall back anyway.
    if !edge_exists_in_tets(tets, a, b)
        || !edge_exists_in_tets(tets, b, c)
        || !edge_exists_in_tets(tets, c, a)
    {
        return false;
    }

    let face = [a, b, c];
    // Bound the work: each successful flip removes one obstruction, but a flip
    // can also introduce a new (closer) piercing edge, so allow a generous cap.
    let max_iters = 200usize;

    for _ in 0..max_iters {
        if face_exists_in_tets(tets, a, b, c) {
            return true;
        }

        // Collect every interior edge that pierces the interior of (a, b, c).
        // LOCALIZED (for performance): a piercing edge belongs to a tet whose
        // closure intersects the closed triangle, and that set (the triangle
        // "pipe") is face-connected and reaches the triangle's rim - so a BFS
        // from the vertex stars of {a, b, c}, admitting only tets whose AABB
        // overlaps the (padded) triangle AABB, visits a superset of it in
        // O(local) instead of the previous full O(#tets) scan PER ITERATION
        // (the dominant cost of the facet pass on fine meshes). Falls back to
        // the full scan if the index is inactive or the local region exceeds a
        // sanity cap. Deterministic output (sorted, deduped) as before.
        let mut piercing: Vec<[usize; 2]> = Vec::new();
        let pa = tets.vertices[a];
        let pb = tets.vertices[b];
        let pc = tets.vertices[c];
        let mut lo = [0.0f64; 3];
        let mut hi = [0.0f64; 3];
        for k in 0..3 {
            lo[k] = pa[k].min(pb[k]).min(pc[k]);
            hi[k] = pa[k].max(pb[k]).max(pc[k]);
            let pad = (hi[k] - lo[k]).max(1e-12) * 1e-6;
            lo[k] -= pad;
            hi[k] += pad;
        }
        let tet_overlaps = |tets: &Delaunay3D, i: usize| -> bool {
            let v = tets.tets[i].verts;
            let mut tlo = [f64::INFINITY; 3];
            let mut thi = [f64::NEG_INFINITY; 3];
            for &x in &v {
                if x == INFINITE {
                    return true; // hull tets span outward - treat as overlapping
                }
                for k in 0..3 {
                    tlo[k] = tlo[k].min(tets.vertices[x][k]);
                    thi[k] = thi[k].max(tets.vertices[x][k]);
                }
            }
            (0..3).all(|k| thi[k] >= lo[k] && tlo[k] <= hi[k])
        };
        const LOCAL_CAP: usize = 50_000;
        let mut candidates: Vec<usize> = Vec::new();
        if tets.index_active() {
            let mut stack: Vec<usize> = Vec::new();
            let mut seen: HashSet<usize> = HashSet::default();
            for &t in &[a, b, c] {
                for &ti in tets.incident_tets(t) {
                    let ti = ti as usize;
                    if tets.is_live(ti) && seen.insert(ti) {
                        stack.push(ti);
                    }
                }
            }
            while let Some(ti) = stack.pop() {
                candidates.push(ti);
                if candidates.len() > LOCAL_CAP {
                    break;
                }
                for fi in 0..4 {
                    let nb = tets.tets[ti].adj[fi];
                    if nb != usize::MAX
                        && tets.is_live(nb)
                        && !seen.contains(&nb)
                        && tet_overlaps(tets, nb)
                    {
                        seen.insert(nb);
                        stack.push(nb);
                    }
                }
            }
        }
        if !tets.index_active() || candidates.len() > LOCAL_CAP {
            candidates = (0..tets.tets.len()).collect();
        }
        for i in candidates {
            if !tets.is_live(i) || is_hull_tet(&tets.tets[i]) {
                continue;
            }
            let v = tets.tets[i].verts;
            for ei in 0..6 {
                let (d, e) = (v[EDGES[ei].0], v[EDGES[ei].1]);
                if d == INFINITE || e == INFINITE {
                    continue;
                }
                // The piercing edge must not share a vertex with the facet
                // (an edge incident to the facet cannot pierce its interior).
                if d == a || d == b || d == c || e == a || e == b || e == c {
                    continue;
                }
                if segment_intersects_triangle(
                    tets.vertices[d],
                    tets.vertices[e],
                    tets.vertices[a],
                    tets.vertices[b],
                    tets.vertices[c],
                ) {
                    piercing.push([d.min(e), d.max(e)]);
                }
            }
        }
        if piercing.is_empty() {
            // No interior edge pierces the facet, yet it is still absent. Nothing
            // local can be flipped to introduce it here.
            return false;
        }
        piercing.sort();
        piercing.dedup();

        // Try to reduce the star of each piercing edge. The Face constraint
        // forbids any flip that would itself cross the wanted facet.
        let mut made_progress = false;
        for [d, e] in piercing {
            if !edge_exists_in_tets(tets, d, e) {
                continue; // an earlier flip this pass already removed it
            }
            if remove_edge(tets, d, e, &Constraint::Face(face)).is_some() {
                made_progress = true;
                break; // re-scan: the mesh (and the set of piercing edges) changed
            }
        }

        if !made_progress {
            // Every piercing edge is unflippable (a genuine Schoenhardt/Steiner
            // case) - leave the mesh untouched for a later phase.
            return false;
        }
    }

    face_exists_in_tets(tets, a, b, c)
}

/// The point where segment (a, b) crosses the obstruction face `face`
/// (the first exit face returned by [`first_obstruction`], which - unlike
/// [`first_segment_crossing_point`] - is found even when the crossed face is
/// shared with an endpoint-incident tet). Returns the crossing strictly between
/// `a` and `b`, or `None` if the segment is (numerically) parallel to / grazes
/// the face.
fn segment_face_crossing_point(
    tets: &Delaunay3D,
    a: usize,
    b: usize,
    face: [usize; 3],
) -> Option<[f64; 3]> {
    let pa = tets.vertices[a];
    let pb = tets.vertices[b];
    let dir = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
    let p = tets.vertices[face[0]];
    let q = tets.vertices[face[1]];
    let r = tets.vertices[face[2]];
    let n = {
        let pq = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let pr = [r[0] - p[0], r[1] - p[1], r[2] - p[2]];
        [
            pq[1] * pr[2] - pq[2] * pr[1],
            pq[2] * pr[0] - pq[0] * pr[2],
            pq[0] * pr[1] - pq[1] * pr[0],
        ]
    };
    let denom = dir[0] * n[0] + dir[1] * n[1] + dir[2] * n[2];
    if denom.abs() < 1e-30 {
        return None;
    }
    let ap = [p[0] - pa[0], p[1] - pa[1], p[2] - pa[2]];
    let t = (ap[0] * n[0] + ap[1] * n[1] + ap[2] * n[2]) / denom;
    if t <= 1e-9 || t >= 1.0 - 1e-9 {
        return None;
    }
    Some([pa[0] + t * dir[0], pa[1] + t * dir[1], pa[2] + t * dir[2]])
}

/// The point where segment (a, b) crosses the (coplanar) edge (u, v) - the
/// CrossesEdge obstruction from [`first_obstruction`]. The two segments are coplanar
/// (the edge lies on the exit-face plane the ray pierces), so they meet at a
/// point; return it as the parameter along (a, b), strictly interior, or `None`
/// if numerically degenerate.
fn edge_segment_crossing_point(
    tets: &Delaunay3D,
    a: usize,
    b: usize,
    u: usize,
    w: usize,
) -> Option<[f64; 3]> {
    let pa = tets.vertices[a];
    let pb = tets.vertices[b];
    let pu = tets.vertices[u];
    let pw = tets.vertices[w];
    let d1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
    let d2 = [pw[0] - pu[0], pw[1] - pu[1], pw[2] - pu[2]];
    let r = [pu[0] - pa[0], pu[1] - pa[1], pu[2] - pa[2]];
    // Solve for t on (a,b): minimize via the common-perpendicular formula.
    // t = det([r, d2, d1×d2]) / |d1×d2|^2
    let n = [
        d1[1] * d2[2] - d1[2] * d2[1],
        d1[2] * d2[0] - d1[0] * d2[2],
        d1[0] * d2[1] - d1[1] * d2[0],
    ];
    let n2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    if n2 < 1e-30 {
        return None; // parallel
    }
    // t = ((r × d2) · n) / n2
    let rxd2 = [
        r[1] * d2[2] - r[2] * d2[1],
        r[2] * d2[0] - r[0] * d2[2],
        r[0] * d2[1] - r[1] * d2[0],
    ];
    let t = (rxd2[0] * n[0] + rxd2[1] * n[1] + rxd2[2] * n[2]) / n2;
    if t <= 1e-9 || t >= 1.0 - 1e-9 {
        return None;
    }
    Some([pa[0] + t * d1[0], pa[1] + t * d1[1], pa[2] + t * d1[2]])
}

/// Attempt to recover edge (a, b) by performing local flips.
///
/// Strategy: iteratively find faces that block the edge and flip them away.
/// For each blocking face, try a 2-to-3 flip to remove it. Then look for
/// configurations where a 3-to-2 flip can create the desired edge.
///
/// Returns true if the edge was successfully recovered.
pub fn flip_to_segment(tets: &mut Delaunay3D, a: usize, b: usize) -> bool {
    // Unprotected entry point (tests / external callers): no other boundary
    // elements are protected.
    let empty_s = HashSet::default();
    let empty_f = HashSet::default();
    flip_to_segment_protected(tets, a, b, &empty_s, &empty_f)
}

/// Like [`flip_to_segment`] but **protects all already-recovered boundary
/// elements** (`psegs`/`pfaces`, the refined surface's segments/faces): no flip
/// is allowed to destroy another boundary segment or face while recovering
/// `(a, b)`. Without this guard, recovering one segment freely flips away a
/// neighbouring already-recovered segment (the dominant cause of the
/// residual - a recovered edge destroyed by the next segment's recovery, never
/// re-recovered). A segment whose only obstruction IS a protected boundary
/// element correctly falls through to Steiner refinement instead of clobbering
/// it. Mirrors the guard `make_delaunay_at` already applies.
pub fn flip_to_segment_protected(
    tets: &mut Delaunay3D,
    a: usize,
    b: usize,
    psegs: &HashSet<(usize, usize)>,
    pfaces: &HashSet<[usize; 3]>,
) -> bool {
    let mut budget = FLIP_RECOVER_BUDGET;
    flip_to_segment_budgeted(tets, a, b, psegs, pfaces, &mut budget)
}

/// MARCH budget for ONE top-level flip recovery (see the per-iteration charge in
/// `flip_to_segment_budgeted`).
///
/// The `HitsVertex` arm recurses on BOTH sub-segments, so a segment carrying a
/// chain of `d` collinear vertices costs O(2^d) invocations - effectively
/// unbounded, and a stack-overflow risk as well as a time one. Measured: a
/// `BlanketModule` tet boundary refined to target leaves ~32 collinear vertices
/// along an edge 33× the target length, and an unbounded recovery wedges for
/// over 15 minutes inside that SINGLE segment. None of the segment loop's own
/// caps can fire there, because control never returns to the loop to be checked.
///
/// A budget shared across the whole recursion bounds the tree without capping
/// legitimate depth (a long collinear chain is a normal thing to recover). It is
/// a march count, not a wall clock, so the same input behaves identically on a
/// fast or a slow CPU.
///
/// CALIBRATED against the most marches one recovery takes in each zoo solid
/// whose carve succeeds, i.e. the 15 that fail without the carve:
///
///   Circulartorus 5   Nestedtorus 5/7/7/7   Oktavian_2vol 6
///   SphereWithMultipleHoles 7   LShaped 8   EllipticCylinder 9   Ellipsoid 13
///
/// So a healthy recovery needs at most 13 marches and 256 is ~20x headroom. A
/// bound of 20_000, 1500x the measured need, is still slow enough to leave the
/// wedge in place.
const FLIP_RECOVER_BUDGET: u32 = 256;

/// March/ring-clear rounds per coplanar-ring recovery attempt. Also the weight
/// that attempt carries against the segment pass's work bound, since each round
/// can cost O(#tets).
const COPL_MAX_ITERS: usize = 32;

fn flip_to_segment_budgeted(
    tets: &mut Delaunay3D,
    a: usize,
    b: usize,
    psegs: &HashSet<(usize, usize)>,
    pfaces: &HashSet<[usize; 3]>,
    budget: &mut u32,
) -> bool {
    if a == b {
        return false;
    }
    // Maximum iterations to prevent infinite loops. Each iteration makes
    // progress (one flip removes one obstruction, or an HitsVertex split
    // reduces the segment); a non-converging configuration bails to the gate.
    let max_iters = 500;
    // What has been cleared so far. If something is back in the way, later flips
    // undid the earlier ones and would go on to do so until the budget is gone.
    let mut cleared: Vec<[usize; 3]> = Vec::new();

    for _ in 0..max_iters {
        // Charged PER ITERATION, not per invocation. Charging per invocation
        // would still permit BUDGET × max_iters marches
        // - up to 1e7 - and each march is a walk over a mesh that can be 150k
        // tets, which is exactly the multi-minute wedge the bound is meant to
        // stop. Shared across the whole HitsVertex recursion, so it caps total
        // marches per top-level recovery however the tree is shaped.
        if *budget == 0 {
            return false; // exhausted - caller falls back to Steiner / the gate
        }
        *budget -= 1;
        if edge_exists_in_tets(tets, a, b) {
            return true;
        }
        // The active constraint is the target edge (its interior must not be
        // crossed); the protected SETS forbid destroying any other recovered
        // boundary element. Rebuilt per iteration (cheap - borrows the sets).
        let protect = ProtectedBoundary {
            active: Constraint::Edge(a, b),
            segments: psegs,
            faces: pfaces,
        };

        // ── first_obstruction-driven recovery ──
        // March from `a` toward `b`. The march examines `a`-incident tets, so it
        // SEES the obstruction even when it is the face shared with a
        // `b`-incident tet (the dominant class that a scan skipping endpoint
        // tets misses). Try the symmetric march from `b` if `a`'s march hits a
        // boundary/degenerate dead end.
        let obs = match first_obstruction(tets, a, b) {
            Obstruction::Boundary => first_obstruction(tets, b, a),
            other => other,
        };

        let mut met = match obs {
            Obstruction::CrossesEdge { u, v } => [u, v, INFINITE],
            Obstruction::CrossesFace { face, .. } => face,
            _ => [INFINITE; 3],
        };
        met.sort_unstable();
        if cleared.contains(&met) {
            return false;
        }
        cleared.push(met);

        match obs {
            Obstruction::Recovered => return true,
            Obstruction::HitsVertex { v } => {
                // The collinear vertex `v` lies ON segment (a, b). Recover the
                // two sub-segments instead - no Steiner point needed.
                let left = edge_exists_in_tets(tets, a, v)
                    || flip_to_segment_budgeted(tets, a, v, psegs, pfaces, budget);
                let right = edge_exists_in_tets(tets, v, b)
                    || flip_to_segment_budgeted(tets, v, b, psegs, pfaces, budget);
                // The original edge (a, b) cannot be a single tet edge through an
                // interior vertex `v`; success here means BOTH halves exist.
                return left && right;
            }
            Obstruction::CrossesEdge { u, v } => {
                // An interior mesh edge (u, v) crosses the segment in its
                // interior. Reduce its star with the hull-aware remove_edge, guarded
                // by the segment we are recovering so no flip pierces it - and
                // refuse the reduction if it would destroy a protected boundary
                // element (else recovering this segment clobbers a neighbour).
                if !ring_flip_destroys_protected(tets, u, v, &protect)
                    && remove_edge(tets, u, v, &protect.active).is_some()
                {
                    continue; // re-march from a
                }
                return false;
            }
            Obstruction::CrossesFace { ti, face } => {
                let across = (0..4)
                    .find(|&k| !face.contains(&tets.tets[ti].verts[k]))
                    .map(|k| tets.tets[ti].adj[k])
                    .filter(|&n| n != usize::MAX && tets.is_live(n));
                if !across.is_some_and(|n| flips::clear_face(tets, ti, n, &protect)) {
                    return false;
                }
            }
            Obstruction::Boundary => return join_across_a_face(tets, a, b, &protect),
        }
    }

    // Check one final time
    edge_exists_in_tets(tets, a, b)
}

/// The corners of a tet its six edges join.
const EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

/// Make edge (a, b) by a 2-3 flip, if a tet at `a` and one at `b` share the
/// face between them.
///
/// For segments that no tet at either end is on the way of, so there is no
/// constraint for the flip to keep to but the protected faces.
fn join_across_a_face(
    tets: &mut Delaunay3D,
    a: usize,
    b: usize,
    protect: &ProtectedBoundary,
) -> bool {
    tets_incident_to_vertex(tets, a).into_iter().any(|t| {
        let Some(slot) = tets.tets[t].verts.iter().position(|&v| v == a) else {
            return false;
        };
        let across = tets.tets[t].adj[slot];
        across != usize::MAX
            && tets.is_live(across)
            && tets.tets[across].verts.contains(&b)
            && !flip23_destroys_protected(tets, t, across, protect)
            && flip_face(tets, t, across, &Constraint::None).is_some()
    })
}

// ---------------------------------------------------------------------------
// Phase 2: Face Recovery
// ---------------------------------------------------------------------------

/// Check if a triangle (a, b, c) exists as a face of any live tet.
///
/// A tet has 4 faces; we check whether any live tet has a face whose three
/// vertex indices are exactly the set {a, b, c} (in any order).
pub fn face_exists_in_tets(tets: &Delaunay3D, a: usize, b: usize, c: usize) -> bool {
    // A tet has face {a,b,c} iff its vertex set contains all three (the 4th
    // vertex is the apex). So only tets incident to `a` can qualify → O(degree)
    // via the index; fall back to the full scan when the index is inactive.
    if tets.index_active() {
        for &ti in tets.incident_tets(a) {
            let ti = ti as usize;
            if tets.is_live(ti) {
                let v = &tets.tets[ti].verts;
                if v.contains(&b) && v.contains(&c) {
                    return true;
                }
            }
        }
        return false;
    }
    for (i, tet) in tets.tets.iter().enumerate() {
        if !tets.is_live(i) {
            continue;
        }
        // Check each of the 4 faces of this tet
        for fi in 0..4 {
            let face = delaunay3d::opposite_face(tet.verts, fi);
            let mut sorted = [face[0], face[1], face[2]];
            sorted.sort();
            let mut target = [a, b, c];
            target.sort();
            if sorted == target {
                return true;
            }
        }
    }
    false
}

/// Recover each missing face by flips. Returns `(recovered, failed, failed_faces)`.
#[cfg(test)]
fn recover_faces_no_bail(
    tets: &mut Delaunay3D,
    boundary_faces: &[[usize; 3]],
) -> (usize, usize, Vec<[usize; 3]>) {
    let mut recovered = 0;
    let mut failed = 0;
    let mut failed_faces = Vec::new();
    // All boundary faces are WALLS for the cavity recovery (the target itself is
    // exempted inside): recovering one face must not destroy another.
    let walls: HashSet<[usize; 3]> = boundary_faces
        .iter()
        .map(|f| {
            let mut s = *f;
            s.sort();
            s
        })
        .collect();
    for face in boundary_faces {
        let (a, b, c) = (face[0], face[1], face[2]);
        if face_exists_in_tets(tets, a, b, c) {
            continue;
        }
        // Coplanar-quad diagonal flip first (the cube case), then the general
        // piercing-edge flip recovery (curved / thin / non-convex facets), then
        // cavity re-triangulation as a last resort.
        if recover_face_by_ring_flip(tets, a, b, c)
            || recover_face_by_edge_flips(tets, a, b, c)
            || recover_face_by_cavity(tets, a, b, c, &walls)
        {
            recovered += 1;
        } else {
            failed += 1;
            failed_faces.push([a, b, c]);
        }
    }
    #[cfg(debug_assertions)]
    debug_validate_tets(tets);
    (recovered, failed, failed_faces)
}

// ---------------------------------------------------------------------------
// Phase 3: Conforming Delaunay refinement by Steiner points
// ---------------------------------------------------------------------------
//
// Flip-only recovery plateaus on curved / thin / non-convex solids: a boundary
// SEGMENT can be crossed by a large edge-star (ring size > 4) that `remove_edge`
// cannot reduce, and a FACET cannot close while one of its edges is missing.
//
// KEY INSIGHT - splitting a boundary segment at a point ON it, or a boundary
// facet at a point IN its plane, produces a FINER TRIANGULATION OF THE SAME
// GEOMETRIC SURFACE. The enclosed volume is unchanged. We therefore recover by
// conforming refinement: place Steiner points
// on the boundary until every (refined) segment and facet is present, tracking
// the evolving refined boundary-triangle set `cur_faces` so the carve flood is
// blocked by the actual present faces. The volume gate references the ORIGINAL
// input triangles (the true target volume), so correctness is guaranteed.
//
// Both passes are GUARANTEED TO TERMINATE: each Steiner split strictly shrinks
// a segment / facet, and the total length / area is bounded.

// ---------------------------------------------------------------------------
// Hull-aware Lawson flip restoration after insertion
// ---------------------------------------------------------------------------
//
// The Steiner LOCAL SPLITS (split_edge_on_constraint 1→2, split_face_on_constraint
// 1→3, split_tet_1_to_4) are conformal and hull-aware but do NOT restore the
// empty-circumsphere (Delaunay) property. After a split the sub-segments /
// sub-facets through the new vertex are usually still NOT mesh edges/faces, so
// the recovery cannot close them and the refinement recurses into slivers
// without converging.
//
// `make_delaunay_at` re-establishes local Delaunay-ness around the freshly
// inserted vertex by Lawson flips (standard incremental Delaunay). After it
// runs, the boundary sub-elements through the new vertex
// become real Delaunay edges/faces and refinement converges.

/// The set of boundary elements a Lawson flip must never destroy: the segment /
/// facet currently being recovered (`active`), plus every boundary segment and
/// triangle already recovered so far. A flip is rejected (kept as a no-op) if it
/// would remove a protected edge or face from the mesh.
pub struct ProtectedBoundary<'a> {
    /// The constraint being recovered right now (its interior must not be
    /// crossed by any new flip element). Reuses the existing eligibility guard.
    pub active: Constraint,
    /// Already-recovered boundary segments (sorted (min,max) vertex pairs).
    pub segments: &'a HashSet<(usize, usize)>,
    /// Already-recovered boundary triangles (sorted vertex triples).
    pub faces: &'a HashSet<[usize; 3]>,
}

impl ProtectedBoundary<'_> {
    #[inline]
    fn is_protected_edge(&self, u: usize, v: usize) -> bool {
        if u == INFINITE || v == INFINITE {
            return false;
        }
        self.segments.contains(&(u.min(v), u.max(v)))
    }
    #[inline]
    fn is_protected_face(&self, f: [usize; 3]) -> bool {
        if f.contains(&INFINITE) {
            return false;
        }
        let mut s = f;
        s.sort();
        self.faces.contains(&s)
    }
}

/// Would a 2-3 flip of tets (t1, t2) - which removes their shared face and
/// creates the new edge (d, e) - destroy a protected boundary FACE? The only
/// face it removes is the shared triangle; the three faces it creates contain
/// that triangle's edges plus d or e (never removing other faces). So the flip
/// is forbidden iff the shared face itself is protected.
fn flip23_destroys_protected(
    tets: &Delaunay3D,
    t1: usize,
    t2: usize,
    protect: &ProtectedBoundary,
) -> bool {
    if let Some((fi1, _)) = delaunay3d::shared_face_indices(&tets.tets[t1], &tets.tets[t2]) {
        let f = delaunay3d::opposite_face(tets.tets[t1].verts, fi1);
        protect.is_protected_face(f)
    } else {
        false
    }
}

/// Would reducing the star of edge (p, q) (a 3-2 / 4-4 ring flip) destroy a
/// protected boundary element? Such a flip REMOVES the edge (p, q) and the
/// interior faces of its ring that contain (p, q). It is forbidden iff (p, q)
/// itself is a protected segment, OR any ring face (p, q, w) is a protected
/// boundary triangle.
fn ring_flip_destroys_protected(
    tets: &Delaunay3D,
    p: usize,
    q: usize,
    protect: &ProtectedBoundary,
) -> bool {
    if protect.is_protected_edge(p, q) {
        return true;
    }
    // Every face (p, q, w) currently in the mesh would be replaced. Only tets
    // incident to `p` can hold edge (p, q) → O(degree) via the index when active
    // (was a full O(#tets) scan; this guard runs per flip in flip_to_segment).
    let check = |i: usize| -> bool {
        if !tets.is_live(i) {
            return false;
        }
        let v = tets.tets[i].verts;
        if !v.contains(&p) || !v.contains(&q) {
            return false;
        }
        (0..4).any(|fi| {
            let f = delaunay3d::opposite_face(v, fi);
            f.contains(&p) && f.contains(&q) && protect.is_protected_face(f)
        })
    };
    if tets.index_active() {
        tets.incident_tets(p).iter().any(|&x| check(x as usize))
    } else {
        (0..tets.tets.len()).any(check)
    }
}

/// Build the protected boundary sets (segments + sorted triangles) from the
/// current refined boundary-triangle set `cur_faces`. Every triangle's three
/// edges become protected segments; every triangle (sorted) becomes a protected
/// face. Used to guard Lawson flips against destroying recovered boundary
/// elements.
/// Also returns an edge -> incident-surface-faces index, built in the same pass.
///
/// The index exists because the coplanar-REGION recovery needs the surface faces
/// incident to one segment. Scanning all of `cur_faces` for them costs O(#faces)
/// per segment, and the recovery's early "crease / not coplanar" bails do NOT
/// memoize, so a crease segment would re-pay that scan every visit. On a
/// target-sized BlanketModule boundary that is 72210 segments x 48140 faces ~
/// 3.5e9, enough to make the carve look hung. Returning the index from HERE
/// rather than building it at the call sites means it cannot go stale: every
/// place that rebuilds the protected sets rebuilds the index with them, and the
/// compiler enforces it.
type ProtectedSets = (
    HashSet<(usize, usize)>,
    HashSet<[usize; 3]>,
    HashMap<(usize, usize), Vec<[usize; 3]>>,
);

fn protected_sets_from_faces(cur_faces: &[[usize; 3]]) -> ProtectedSets {
    let mut segs: HashSet<(usize, usize)> = HashSet::default();
    let mut faces: HashSet<[usize; 3]> = HashSet::default();
    let mut inc: HashMap<(usize, usize), Vec<[usize; 3]>> = HashMap::default();
    for f in cur_faces {
        for &(u, v) in &[(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            segs.insert((u.min(v), u.max(v)));
            inc.entry((u.min(v), u.max(v))).or_default().push(*f);
        }
        let mut s = *f;
        s.sort();
        faces.insert(s);
    }
    (segs, faces, inc)
}

/// Where to split a missing segment when nothing blocking it gives a position:
/// the midpoint, then, if no point can be inserted there, a third of the way
/// from either end, which keeps the shorter piece at half the longer.
const FALLBACK_SPLITS: [f64; 3] = [0.5, 1.0 / 3.0, 2.0 / 3.0];

/// Recover a missing boundary segment (a, b) that is blocked by a COPLANAR
/// wrong-diagonal edge - the flat-reflex-face case (LShaped). After the normal
/// flip recovery has failed, the segment's obstruction (from `first_obstruction`)
/// is an `CrossesEdge {u, v}` where (u, v) is COPLANAR with (a, b)
/// (`orient_3d(a, b, u, v) == 0`) and the two segments cross in their interior -
/// i.e. they are the two diagonals of a flat-face quad and (u, v) is the wrong
/// one. The non-degenerate flips reject the larger (n > 4) wrong-diagonal rings
/// of these flat fans, so use the general hull-aware ring reducer
/// [`clear_edge`] to clear (u, v); the segment driver then re-marches and
/// the wanted edge (a, b) closes.
///
/// PROTECTED + DETERMINISTIC: the reducer is guarded by `Constraint::Edge(a, b)`
/// (no sub-flip may cross the wanted segment) and by a `ProtectedBoundary` built
/// from the current refined `cur_faces` (no sub-flip may destroy an already-
/// recovered boundary segment or face). The protected sets are rebuilt before
/// each ring clearance (the mesh changes between iterations). Returns `true` iff
/// (a, b) is present afterwards. A failed reduction is a transactional no-op, so
/// this never regresses the mesh; the caller falls through to the Steiner path.
///
/// SCOPE: fires ONLY when the obstruction is COPLANAR with the wanted segment
/// (a flat-face region). Curved thin walls (Pipe / ThinWalledCylinder) have no
/// such coplanar-diagonal obstruction, so this path is never entered for them.
fn recover_segment_coplanar_ring(
    tets: &mut Delaunay3D,
    a: usize,
    b: usize,
    psegs: &HashSet<(usize, usize)>,
    pfaces: &HashSet<[usize; 3]>,
) -> bool {
    // Bound the march/clear loop: each successful ring clearance removes one
    // crossing edge, so the segment closes in a few iterations; a non-converging
    // configuration bails (transactional no-op) rather than looping.
    let max_iters = COPL_MAX_ITERS;
    for _ in 0..max_iters {
        if edge_exists_in_tets(tets, a, b) {
            return true;
        }
        // Locate the obstruction, marching from a, then b.
        let obs = match first_obstruction(tets, a, b) {
            Obstruction::Boundary => first_obstruction(tets, b, a),
            other => other,
        };
        let (u, v) = match obs {
            Obstruction::CrossesEdge { u, v } => (u, v),
            _ => return false, // not an edge obstruction - not our case
        };
        // The crossing edge must be COPLANAR with the wanted segment and cross
        // it in the interior (the two diagonals of a flat-face quad). This is the
        // exact signature of the LShaped flat-reflex-face residual; bailing here
        // keeps curved/thin-wall models out of this path entirely.
        if orient_3d(
            tets.vertices[a],
            tets.vertices[b],
            tets.vertices[u],
            tets.vertices[v],
        ) != 0.0
        {
            return false;
        }
        if !segments_cross_interior(&tets.vertices, [a, b], [u, v]) {
            return false;
        }
        // The protected boundary is the caller's, which it already maintains
        // incrementally (rebuilt only when `cur_faces` actually changes).
        //
        // Do not call `protected_sets_from_faces(cur_faces)` HERE, inside the
        // 32-iteration loop of a function called once per segment. The borrow is
        // immutable, so all 32 rebuilds would produce identical sets, at
        // O(#faces) each. That would be the dominant cost of the whole conforming
        // carve on planar-dominated geometry, because the coplanar guard above
        // (orient_3d == 0) is exactly what a flat face satisfies: BlanketModule
        // with a target-sized boundary (48140 faces, 72210 segments) then spends
        // >15 minutes here and never returns to the segment loop, so none of that
        // loop's caps can fire.
        let protect = ProtectedBoundary {
            active: Constraint::Edge(a, b),
            segments: psegs,
            faces: pfaces,
        };
        if !clear_edge(tets, u, v, &protect) {
            return false; // could not clear this crossing - fall through
        }
        // Cleared (u, v); re-march for the next crossing (or success).
    }
    edge_exists_in_tets(tets, a, b)
}

/// In `cur_faces`, replace every triangle that contains edge (a, b) with its two
/// children obtained by splitting that edge at the new vertex `m` (which lies on
/// the edge): triangle (a, b, w) → (a, m, w) and (m, b, w). Triangles not
/// carrying (a, b) are untouched. The replacement preserves the surface exactly
/// (m is on segment a-b).
///
/// Returns the DISTINCT opposite vertices `w` of the split facets. Each split
/// introduces a NEW cross-edge `(m, w)` - a real edge of the refined surface
/// that must also be recovered. The caller queues those (re-queuing only the
/// two halves `(a, m)`/`(m, b)` would leave the `(m, w)` cross-edges silently
/// un-recovered, a residual class of missing sub-segments).
fn split_incident_faces_on_edge(
    cur_faces: &mut Vec<[usize; 3]>,
    a: usize,
    b: usize,
    m: usize,
) -> Vec<usize> {
    let mut out: Vec<[usize; 3]> = Vec::with_capacity(cur_faces.len() + 4);
    let mut opp: Vec<usize> = Vec::new();
    for &f in cur_faces.iter() {
        let has_a = f.contains(&a);
        let has_b = f.contains(&b);
        if has_a && has_b {
            // The third (opposite) vertex. A face with no third vertex is
            // already-degenerate debris - drop it rather than crash.
            let Some(&w) = f.iter().find(|&&x| x != a && x != b) else {
                debug_assert!(false, "degenerate surface face {f:?}");
                continue;
            };
            if w == m {
                // The face IS (a, b, m) with m on segment (a, b): a zero-area
                // sliver. Its split children (a,m,m)/(m,b,m) are nothing -
                // the face DISSOLVES: its two short edges (a,m),(m,b) are
                // exactly the split halves carried by the neighbouring
                // faces' children, so the surface stays edge-balanced.
                // (Arises when an existing vertex resolves the split point,
                // the on-vertex Steiner class.)
                continue;
            }
            out.push([a, m, w]);
            out.push([m, b, w]);
            if !opp.contains(&w) {
                opp.push(w);
            }
        } else {
            out.push(f);
        }
    }
    *cur_faces = out;
    opp
}

/// Recover ALL boundary facets (flips, then Steiner refinement), maintaining the
/// evolving refined boundary-triangle set `cur_faces`. Call AFTER
/// [`recover_segments_with_steiner`] so every facet's edges are already present.
/// Returns `true` iff every (refined) triangle in `cur_faces` is present as a
/// tet face afterwards.
///
/// For a facet still missing after flip recovery, place a Steiner point IN the
/// facet (its barycenter - guaranteed strictly interior, lies in the facet
/// plane so the surface is preserved) via `split_face_on_constraint`, replace
/// the triangle by its three children (a,b,m),(b,c,m),(c,a,m), and re-queue.
/// The three new edges (a,m),(b,m),(c,m) are created by the split, so the child
/// facets' edges are immediately present.
///
/// GUARANTEED TO TERMINATE: a Steiner split replaces a facet by three strictly
/// smaller facets; capped generously and bails (perf, never correctness).
pub fn recover_facets_with_steiner(tets: &mut Delaunay3D, cur_faces: &mut Vec<[usize; 3]>) -> bool {
    use std::collections::VecDeque;

    let mut queue: VecDeque<[usize; 3]> = cur_faces.iter().copied().collect();
    // The set of "final" (present) faces accumulates; we rebuild cur_faces from
    // the queue's terminal triangles as we go.
    let mut final_faces: Vec<[usize; 3]> = Vec::with_capacity(cur_faces.len());

    // Bound the Steiner facet splits relatively AND absolutely (same O(n²)
    // concern as segments: each split + recovery scan is O(tets)). A clean model
    // needs zero; a stubborn one bails fast to the gate.
    // Scale-relative, machine-independent bound (no wall clock): a stubborn
    // facet is split at most a number of times proportional to the boundary
    // size; success needs ~zero splits.
    let max_splits = (queue.len() / 4).clamp(64, 800);
    let mut splits = 0usize;
    let mut full_conform = true;

    while let Some(f) = queue.pop_front() {
        let (a, b, c) = (f[0], f[1], f[2]);
        if face_exists_in_tets(tets, a, b, c) {
            final_faces.push(f);
            continue;
        }
        // Flip-based recovery (ring flip / piercing-edge flips).
        if (recover_face_by_ring_flip(tets, a, b, c) || recover_face_by_edge_flips(tets, a, b, c))
            && face_exists_in_tets(tets, a, b, c)
        {
            final_faces.push(f);
            continue;
        }
        // Constrained cavity re-triangulation for a
        // facet flips cannot close - in particular the UNOBSTRUCTED missing
        // facet (all edges present, nothing piercing its interior; the local
        // fan straddles the plane but never closes the base). All
        // OTHER surface facets in flight are passed as WALLS: the cavity never
        // swallows or grows across one, so they become required boundary faces
        // of the re-triangulation and are preserved. Uses existing vertices only
        // (no Steiner points → no slivers); on failure it is a no-op and we fall
        // through. Only runs for the rare flip-resistant facet, so the O(#faces)
        // wall-set build is paid per stuck facet, not per facet.
        {
            let mut walls: HashSet<[usize; 3]> = HashSet::default();
            let mut tgt = f;
            tgt.sort();
            for g in final_faces.iter().chain(queue.iter()) {
                let mut s = *g;
                s.sort();
                if s != tgt {
                    walls.insert(s);
                }
            }
            if recover_face_by_cavity(tets, a, b, c, &walls) && face_exists_in_tets(tets, a, b, c) {
                final_faces.push(f);
                continue;
            }
        }
        // Steiner: split the facet at its barycenter (strictly interior, in
        // plane). Requires all three edges present (guaranteed post-segment).
        // If an edge is missing or the budget is exhausted, keep this facet (as
        // its un-split parent) in the result and mark non-conforming - the carve
        // will leak there and the volume gate will arbitrate.
        if !edge_exists_in_tets(tets, a, b)
            || !edge_exists_in_tets(tets, b, c)
            || !edge_exists_in_tets(tets, c, a)
            || splits >= max_splits
        {
            final_faces.push(f);
            full_conform = false;
            continue;
        }
        let bary = [
            (tets.vertices[a][0] + tets.vertices[b][0] + tets.vertices[c][0]) / 3.0,
            (tets.vertices[a][1] + tets.vertices[b][1] + tets.vertices[c][1]) / 3.0,
            (tets.vertices[a][2] + tets.vertices[b][2] + tets.vertices[c][2]) / 3.0,
        ];
        // Insert the barycenter as a Steiner point rather than splitting the
        // facet in place. `split_face_on_constraint` cannot be used here and
        // never could: it looks for a live tet whose vertex set contains a, b
        // and c, which is the very predicate `face_exists_in_tets` uses -- and
        // we only reach this line because that returned false. So it found
        // nothing every single time, and this whole refinement path, budget and
        // child re-queue included, had never once run. Paraboloid punted its one
        // stubborn facet here and leaked 1.6e-7 through the carve.
        //
        // `insert_steiner_local` is the primitive that fits a MISSING facet: it
        // locates the tet containing the point and performs the minimal
        // conformal split for wherever the point actually lies (in-tet, on a
        // face, or on an edge), so it does not require the facet to already be
        // there. The segment pass has always used it for the same reason.
        let Some(m) = tets.insert_steiner_local(bary) else {
            final_faces.push(f);
            full_conform = false;
            continue;
        };
        if m == a || m == b || m == c {
            // Resolved onto an existing corner: the children would be
            // degenerate and re-queueing them would not terminate.
            final_faces.push(f);
            full_conform = false;
            continue;
        }
        splits += 1;

        // Re-establish local Delaunay-ness around the new vertex `m` by Lawson
        // flips so the three child facets become real Delaunay faces and the
        // refinement converges. Protect the boundary: the active constraint is
        // the facet plane (a,b,c) that `m` lies in, and the protected segment/
        // face sets cover every boundary triangle still in flight (the already-
        // finalized faces, the pending queue, and this facet's three children).
        {
            let mut protected_faces: Vec<[usize; 3]> =
                Vec::with_capacity(final_faces.len() + queue.len() + 3);
            protected_faces.extend_from_slice(&final_faces);
            protected_faces.extend(queue.iter().copied());
            protected_faces.push([a, b, m]);
            protected_faces.push([b, c, m]);
            protected_faces.push([c, a, m]);
            let (psegs, pfaces, _pinc) = protected_sets_from_faces(&protected_faces);
            // `None` active constraint (see the segment-pass rationale): the
            // restoration around `m` (in the facet plane (a,b,c)) needs flips
            // whose new elements may cross that plane; integrity is preserved by
            // the protected segment/face SET checks (no recovered element is
            // destroyed).
            let protect = ProtectedBoundary {
                active: Constraint::None,
                segments: &psegs,
                faces: &pfaces,
            };
            make_delaunay_at(tets, m, &protect);
        }

        // Re-queue the three child facets.
        queue.push_back([a, b, m]);
        queue.push_back([b, c, m]);
        queue.push_back([c, a, m]);
    }

    *cur_faces = final_faces;

    // Final verification: every refined facet present AND the loop didn't punt.
    full_conform
        && cur_faces
            .iter()
            .all(|f| face_exists_in_tets(tets, f[0], f[1], f[2]))
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::super::delaunay3d::Delaunay3D;
    use super::super::predicates3d::orient_3d;
    use super::*;

    /// Find all live FINITE tets that share edge (a, b). O(degree) via the index.
    fn tets_sharing_edge(tets: &Delaunay3D, a: usize, b: usize) -> Vec<usize> {
        let mut result = Vec::new();
        if tets.index_active() {
            for &ti in tets.incident_tets(a) {
                let ti = ti as usize;
                if tets.is_live(ti)
                    && !is_hull_tet(&tets.tets[ti])
                    && tets.tets[ti].verts.contains(&b)
                {
                    result.push(ti);
                }
            }
            return result;
        }
        for (i, tet) in tets.tets.iter().enumerate() {
            if !tets.is_live(i) || is_hull_tet(tet) {
                continue;
            }
            let v = &tet.verts;
            let has_a = v[0] == a || v[1] == a || v[2] == a || v[3] == a;
            let has_b = v[0] == b || v[1] == b || v[2] == b || v[3] == b;
            if has_a && has_b {
                result.push(i);
            }
        }
        result
    }

    /// Helper: build a minimal tet mesh from raw tet vertex lists.
    /// Re-builds adjacency from scratch (O(n^2) but fine for tests).
    fn build_test_mesh(vertices: Vec<[f64; 3]>, tet_verts: Vec<[usize; 4]>) -> Delaunay3D {
        // Create a Delaunay3D from the vertices (which adds super-tet
        // infrastructure), then clear its tets and inject ours.
        let mut dt = Delaunay3D::new(&vertices);
        let n_existing = dt.tets.len();
        for i in 0..n_existing {
            dt.free_tet(i);
        }

        // Add tets with correct orientation, tracking their actual indices
        let mut actual_indices: Vec<usize> = Vec::new();
        for mut v in tet_verts {
            let o = orient_3d(
                vertices[v[0]],
                vertices[v[1]],
                vertices[v[2]],
                vertices[v[3]],
            );
            if o < 0.0 {
                v.swap(2, 3);
            }
            let idx = dt.alloc_tet(Tet {
                verts: v,
                adj: [usize::MAX; 4],
            });
            actual_indices.push(idx);
        }

        // Build adjacency using the actual indices
        let n = actual_indices.len();
        for i in 0..n {
            for j in (i + 1)..n {
                let ti = actual_indices[i];
                let tj = actual_indices[j];
                if let Some((fi, fj)) = delaunay3d::shared_face_indices(&dt.tets[ti], &dt.tets[tj])
                {
                    dt.tets[ti].adj[fi] = tj;
                    dt.tets[tj].adj[fj] = ti;
                }
            }
        }

        dt
    }

    #[test]
    fn test_edge_exists_simple() {
        // Two tets sharing a face: (0,1,2,3) and (0,1,2,4)
        let vertices = vec![
            [0.0, 0.0, 0.0],  // 0
            [1.0, 0.0, 0.0],  // 1
            [0.5, 1.0, 0.0],  // 2
            [0.5, 0.4, 1.0],  // 3
            [0.5, 0.4, -1.0], // 4
        ];
        let dt = build_test_mesh(vertices, vec![[0, 1, 2, 3], [0, 1, 2, 4]]);

        // Edge (0, 1) exists
        assert!(edge_exists_in_tets(&dt, 0, 1));
        // Edge (3, 4) does NOT exist (they are in different tets, not sharing an edge)
        assert!(!edge_exists_in_tets(&dt, 3, 4));
        // Edge (0, 3) exists
        assert!(edge_exists_in_tets(&dt, 0, 3));
    }

    #[test]
    fn test_flip_2_to_3_basic() {
        // Two tets sharing face (0, 1, 2):
        //   T0 = (0, 1, 2, 3), T1 = (0, 1, 2, 4)
        // where 3 is above the face and 4 is below.
        // After 2-to-3 flip, we should get 3 tets sharing edge (3, 4).
        let vertices = vec![
            [0.0, 0.0, 0.0],  // 0
            [2.0, 0.0, 0.0],  // 1
            [1.0, 2.0, 0.0],  // 2
            [1.0, 0.7, 1.5],  // 3 (above)
            [1.0, 0.7, -1.5], // 4 (below)
        ];
        let mut dt = build_test_mesh(vertices, vec![[0, 1, 2, 3], [0, 1, 2, 4]]);

        // Before flip: edge (3, 4) should NOT exist
        assert!(!edge_exists_in_tets(&dt, 3, 4));

        // Find the tets containing the right vertices
        let mut tet_with_3 = usize::MAX;
        let mut tet_with_4 = usize::MAX;
        for (i, tet) in dt.tets.iter().enumerate() {
            if !dt.is_live(i) {
                continue;
            }
            if tet.verts.contains(&3) {
                tet_with_3 = i;
            }
            if tet.verts.contains(&4) {
                tet_with_4 = i;
            }
        }
        assert_ne!(tet_with_3, usize::MAX);
        assert_ne!(tet_with_4, usize::MAX);

        let result = flip_face(&mut dt, tet_with_3, tet_with_4, &Constraint::None);
        assert!(result.is_some(), "2-to-3 flip should succeed");

        let new_tets = result.unwrap();

        // After flip: edge (3, 4) should exist
        assert!(edge_exists_in_tets(&dt, 3, 4));

        // Verify the new tets are valid.
        for &ni in &new_tets {
            assert!(dt.is_live(ni));
            let v = dt.tets[ni].verts;
            let o = orient_3d(
                dt.vertices[v[0]],
                dt.vertices[v[1]],
                dt.vertices[v[2]],
                dt.vertices[v[3]],
            );
            assert!(o > 0.0, "New tet should have positive orientation, got {o}");
        }

        // All new tets should share edge (3, 4)
        for &ni in &new_tets {
            let v = dt.tets[ni].verts;
            assert!(
                v.contains(&3) && v.contains(&4),
                "New tet should contain both vertices 3 and 4"
            );
        }
    }

    #[test]
    fn test_flip_3_to_2_basic() {
        // Three tets sharing edge (3, 4), ring vertices (0, 1, 2):
        //   T0 = (0, 1, 3, 4)
        //   T1 = (1, 2, 3, 4)
        //   T2 = (2, 0, 3, 4)
        // After 3-to-2 flip, we should get 2 tets sharing face (0, 1, 2).
        let vertices = vec![
            [0.0, 0.0, 0.0],  // 0
            [2.0, 0.0, 0.0],  // 1
            [1.0, 2.0, 0.0],  // 2
            [1.0, 0.7, 1.5],  // 3 (above)
            [1.0, 0.7, -1.5], // 4 (below)
        ];
        let mut dt = build_test_mesh(vertices, vec![[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]]);

        // Before flip: edge (3, 4) should exist
        assert!(edge_exists_in_tets(&dt, 3, 4));

        // Find the three tets sharing edge (3, 4)
        let sharing = tets_sharing_edge(&dt, 3, 4);
        assert_eq!(
            sharing.len(),
            3,
            "Should have exactly 3 tets sharing edge (3,4)"
        );

        let result = remove_edge(&mut dt, 3, 4, &Constraint::None);
        assert!(result.is_some(), "3-to-2 flip should succeed");

        let new_tets = result.unwrap();

        // After flip: we should have 2 tets, both containing face (0, 1, 2)
        for &ni in &new_tets {
            assert!(dt.is_live(ni));
            let v = dt.tets[ni].verts;
            let o = orient_3d(
                dt.vertices[v[0]],
                dt.vertices[v[1]],
                dt.vertices[v[2]],
                dt.vertices[v[3]],
            );
            assert!(o > 0.0, "New tet should have positive orientation, got {o}");
            // Each new tet should contain 3 of {0, 1, 2}
            let ring_count = [0usize, 1, 2].iter().filter(|&&r| v.contains(&r)).count();
            assert_eq!(ring_count, 3, "New tet should contain all 3 ring vertices");
        }

        // One new tet should have vertex 3, the other vertex 4
        let has_3 = new_tets.iter().any(|&ni| dt.tets[ni].verts.contains(&3));
        let has_4 = new_tets.iter().any(|&ni| dt.tets[ni].verts.contains(&4));
        assert!(has_3 && has_4, "New tets should cover both apex vertices");
    }

    #[test]
    fn test_flip_2_to_3_then_3_to_2_roundtrip() {
        // Start with 2 tets, do 2-to-3, then 3-to-2, verify we get back
        // a valid mesh with the same edge set.
        let vertices = vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 2.0, 0.0],
            [1.0, 0.7, 1.5],
            [1.0, 0.7, -1.5],
        ];
        let mut dt = build_test_mesh(vertices, vec![[0, 1, 2, 3], [0, 1, 2, 4]]);

        // 2-to-3 flip
        let tet_with_3 = dt
            .tets
            .iter()
            .enumerate()
            .find(|(i, t)| dt.is_live(*i) && t.verts.contains(&3))
            .unwrap()
            .0;
        let tet_with_4 = dt
            .tets
            .iter()
            .enumerate()
            .find(|(i, t)| dt.is_live(*i) && t.verts.contains(&4))
            .unwrap()
            .0;
        let _new3 = flip_face(&mut dt, tet_with_3, tet_with_4, &Constraint::None).unwrap();

        assert!(edge_exists_in_tets(&dt, 3, 4));

        // 3-to-2 flip to reverse
        let _new2 = remove_edge(&mut dt, 3, 4, &Constraint::None).unwrap();

        // Edge (3, 4) should no longer exist; edge (0, 1), (0, 2), (1, 2) should exist
        assert!(!edge_exists_in_tets(&dt, 3, 4));
        assert!(edge_exists_in_tets(&dt, 0, 1));
        assert!(edge_exists_in_tets(&dt, 0, 2));
        assert!(edge_exists_in_tets(&dt, 1, 2));
        assert!(edge_exists_in_tets(&dt, 0, 3));
        assert!(edge_exists_in_tets(&dt, 0, 4));

        // All live tets should have positive volume
        for (i, t) in dt.tets.iter().enumerate() {
            if !dt.is_live(i) {
                continue;
            }
            let v = t.verts;
            let o = orient_3d(
                dt.vertices[v[0]],
                dt.vertices[v[1]],
                dt.vertices[v[2]],
                dt.vertices[v[3]],
            );
            assert!(o > 0.0, "Tet {i} has non-positive orientation: {o}");
        }
    }

    #[test]
    fn test_segment_intersects_triangle() {
        let a = [0.5, 0.5, 1.0];
        let b = [0.5, 0.5, -1.0];
        let p = [0.0, 0.0, 0.0];
        let q = [1.0, 0.0, 0.0];
        let r = [0.5, 1.0, 0.0];

        assert!(segment_intersects_triangle(a, b, p, q, r));

        // Point outside triangle
        let a2 = [5.0, 5.0, 1.0];
        let b2 = [5.0, 5.0, -1.0];
        assert!(!segment_intersects_triangle(a2, b2, p, q, r));

        // Segment parallel to triangle (same side)
        let a3 = [0.5, 0.5, 1.0];
        let b3 = [0.5, 0.5, 0.5];
        assert!(!segment_intersects_triangle(a3, b3, p, q, r));
    }

    #[test]
    fn test_recover_missing_edge_simple() {
        // Build a Delaunay mesh of 5 points where edge (3, 4) is missing.
        // Then use recover_edges to recover it.
        let vertices = vec![
            [0.0, 0.0, 0.0],  // 0
            [2.0, 0.0, 0.0],  // 1
            [1.0, 2.0, 0.0],  // 2
            [1.0, 0.7, 1.5],  // 3 (above)
            [1.0, 0.7, -1.5], // 4 (below)
        ];

        // Create a mesh where (3, 4) is not an edge.
        // Two tets sharing face (0, 1, 2) with 3 above and 4 below.
        let mut dt = build_test_mesh(vertices.clone(), vec![[0, 1, 2, 3], [0, 1, 2, 4]]);

        assert!(!edge_exists_in_tets(&dt, 3, 4));

        let (recovered, failed, _) = recover_edges(&mut dt, &[(3, 4)]);

        assert_eq!(recovered, 1, "Should recover 1 edge");
        assert_eq!(failed, 0, "Should have 0 failures");
        assert!(edge_exists_in_tets(&dt, 3, 4));

        // Verify all live tets have positive orientation
        for (i, t) in dt.tets.iter().enumerate() {
            if !dt.is_live(i) {
                continue;
            }
            let v = t.verts;
            if t.is_hull() {
                continue;
            }
            let o = orient_3d(
                dt.vertices[v[0]],
                dt.vertices[v[1]],
                dt.vertices[v[2]],
                dt.vertices[v[3]],
            );
            assert!(
                o > 0.0,
                "Tet {i} has non-positive orientation after recovery: {o}"
            );
        }
    }

    #[test]
    fn test_recover_already_present_edge() {
        // Edge (0, 1) is already in the mesh, recovery should be a no-op.
        let vertices = vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 2.0, 0.0],
            [1.0, 0.7, 1.5],
            [1.0, 0.7, -1.5],
        ];
        let mut dt = build_test_mesh(vertices, vec![[0, 1, 2, 3], [0, 1, 2, 4]]);

        assert!(edge_exists_in_tets(&dt, 0, 1));

        let (recovered, failed, _) = recover_edges(&mut dt, &[(0, 1)]);
        assert_eq!(
            recovered, 0,
            "Already-present edge should not count as recovered"
        );
        assert_eq!(failed, 0, "Already-present edge should not count as failed");
    }

    #[test]
    fn test_recover_edge_in_delaunay_mesh() {
        // Use the actual Delaunay3D to build a mesh, then check if boundary
        // recovery can fix missing edges.
        let points = vec![
            [0.0, 0.0, 0.0],  // 0
            [1.0, 0.0, 0.0],  // 1
            [0.5, 1.0, 0.0],  // 2
            [0.5, 0.3, 0.8],  // 3
            [0.5, 0.3, -0.8], // 4
        ];
        let mut dt = Delaunay3D::new(&points);

        // Collect boundary edges from a hypothetical surface
        let boundary_edges = vec![
            (0, 1),
            (1, 2),
            (0, 2),
            (0, 3),
            (1, 3),
            (2, 3),
            (0, 4),
            (1, 4),
            (2, 4),
            (3, 4), // this one might be missing in Delaunay
        ];

        let (_recovered, failed, _) = recover_edges(&mut dt, &boundary_edges);

        // After recovery, all edges should exist
        for &(a, b) in &boundary_edges {
            {
                // The edge should exist (recovered or was already present)
                let exists = edge_exists_in_tets(&dt, a, b);
                if !exists {
                    // It's ok if it failed -- we just want to verify the
                    // function runs without panicking and returns sensible counts.
                    assert!(
                        failed > 0,
                        "Edge ({a}, {b}) not present but no failures reported"
                    );
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Phase 2 tests: face recovery
    // -----------------------------------------------------------------------

    #[test]
    fn test_face_exists_in_tets_present() {
        // Two tets sharing face (0,1,2): T0=(0,1,2,3), T1=(0,1,2,4)
        let vertices = vec![
            [0.0, 0.0, 0.0],  // 0
            [2.0, 0.0, 0.0],  // 1
            [1.0, 2.0, 0.0],  // 2
            [1.0, 0.7, 1.5],  // 3
            [1.0, 0.7, -1.5], // 4
        ];
        let dt = build_test_mesh(vertices, vec![[0, 1, 2, 3], [0, 1, 2, 4]]);

        // Face (0,1,2) is the shared face -- it must exist.
        assert!(face_exists_in_tets(&dt, 0, 1, 2));
        // Face (0,1,3) is a face of T0.
        assert!(face_exists_in_tets(&dt, 0, 1, 3));
        // Face (0,2,3) is a face of T0.
        assert!(face_exists_in_tets(&dt, 0, 2, 3));
        // Face (1,2,3) is a face of T0.
        assert!(face_exists_in_tets(&dt, 1, 2, 3));
        // Face (0,1,4) is a face of T1.
        assert!(face_exists_in_tets(&dt, 0, 1, 4));
    }

    #[test]
    fn test_face_exists_in_tets_missing() {
        // Two tets sharing face (0,1,2): T0=(0,1,2,3), T1=(0,1,2,4)
        // Face (3,4,0) should NOT exist since 3 and 4 are never in the same tet.
        let vertices = vec![
            [0.0, 0.0, 0.0],  // 0
            [2.0, 0.0, 0.0],  // 1
            [1.0, 2.0, 0.0],  // 2
            [1.0, 0.7, 1.5],  // 3
            [1.0, 0.7, -1.5], // 4
        ];
        let dt = build_test_mesh(vertices, vec![[0, 1, 2, 3], [0, 1, 2, 4]]);

        assert!(!face_exists_in_tets(&dt, 0, 3, 4));
        assert!(!face_exists_in_tets(&dt, 1, 3, 4));
        assert!(!face_exists_in_tets(&dt, 2, 3, 4));
    }

    #[test]
    fn test_face_exists_order_independent() {
        // Face existence should not depend on the order of the three vertices.
        let vertices = vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 2.0, 0.0],
            [1.0, 0.7, 1.5],
            [1.0, 0.7, -1.5],
        ];
        let dt = build_test_mesh(vertices, vec![[0, 1, 2, 3], [0, 1, 2, 4]]);

        // All permutations of (0,1,2) should give the same result.
        assert!(face_exists_in_tets(&dt, 0, 1, 2));
        assert!(face_exists_in_tets(&dt, 0, 2, 1));
        assert!(face_exists_in_tets(&dt, 1, 0, 2));
        assert!(face_exists_in_tets(&dt, 1, 2, 0));
        assert!(face_exists_in_tets(&dt, 2, 0, 1));
        assert!(face_exists_in_tets(&dt, 2, 1, 0));
    }

    #[test]
    fn test_recover_face_already_present() {
        // If the face already exists, recover_faces should be a no-op.
        let vertices = vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 2.0, 0.0],
            [1.0, 0.7, 1.5],
            [1.0, 0.7, -1.5],
        ];
        let mut dt = build_test_mesh(vertices, vec![[0, 1, 2, 3], [0, 1, 2, 4]]);

        assert!(face_exists_in_tets(&dt, 0, 1, 2));

        let (recovered, failed, _) = recover_faces_no_bail(&mut dt, &[[0, 1, 2]]);
        assert_eq!(
            recovered, 0,
            "Already-present face should not count as recovered"
        );
        assert_eq!(failed, 0, "Already-present face should not count as failed");
    }

    #[test]
    fn test_recover_missing_face_simple() {
        // Build a mesh where face (0, 3, 4) is missing.
        //
        // Start with 3 tets sharing edge (3, 4):
        //   T0 = (0, 1, 3, 4)
        //   T1 = (1, 2, 3, 4)
        //   T2 = (2, 0, 3, 4)
        //
        // Face (0, 1, 2) does NOT exist. All edges of triangle (0,1,2) exist:
        //   (0,1) is an edge of T0
        //   (1,2) is an edge of T1
        //   (0,2) is an edge of T2
        // But face (0,1,2) is blocked by edge (3,4).
        //
        // A 3-to-2 flip around edge (3,4) should recover face (0,1,2).
        // However, face recovery uses 2-to-3 flips. Let's see if it works.
        //
        // The face (0,1,2) becomes a face when the 3-tet ring around (3,4)
        // is replaced by 2 tets sharing face (0,1,2). Flip recovery
        // works via the ring around edge (0,1): in the 3-tet config,
        // the ring around (0,1) contains T0 = (0,1,3,4). Vertex 2 is not in
        // that ring. A 2-to-3 flip on a blocking face can introduce vertex 2.

        let vertices = vec![
            [0.0, 0.0, 0.0],  // 0
            [2.0, 0.0, 0.0],  // 1
            [1.0, 2.0, 0.0],  // 2
            [1.0, 0.7, 1.5],  // 3
            [1.0, 0.7, -1.5], // 4
        ];
        let mut dt = build_test_mesh(vertices, vec![[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]]);

        // All edges of face (0,1,2) exist.
        assert!(edge_exists_in_tets(&dt, 0, 1));
        assert!(edge_exists_in_tets(&dt, 1, 2));
        assert!(edge_exists_in_tets(&dt, 0, 2));

        // But face (0,1,2) does NOT exist.
        assert!(
            !face_exists_in_tets(&dt, 0, 1, 2),
            "Face (0,1,2) should be missing initially"
        );

        let (recovered, failed, _) = recover_faces_no_bail(&mut dt, &[[0, 1, 2]]);

        assert_eq!(failed, 0, "Should have 0 face recovery failures");
        assert_eq!(recovered, 1, "Should recover 1 face");
        assert!(
            face_exists_in_tets(&dt, 0, 1, 2),
            "Face (0,1,2) should exist after recovery"
        );

        // All live tets should have positive orientation
        for (i, t) in dt.tets.iter().enumerate() {
            if !dt.is_live(i) {
                continue;
            }
            let v = t.verts;
            if t.is_hull() {
                continue;
            }
            let o = orient_3d(
                dt.vertices[v[0]],
                dt.vertices[v[1]],
                dt.vertices[v[2]],
                dt.vertices[v[3]],
            );
            assert!(
                o > 0.0,
                "Tet {i} has non-positive orientation after face recovery: {o}"
            );
        }
    }

    #[test]
    fn test_recover_faces_in_delaunay_mesh() {
        // Use Delaunay3D to build a mesh, recover edges, then recover faces.
        let points = vec![
            [0.0, 0.0, 0.0],  // 0
            [1.0, 0.0, 0.0],  // 1
            [0.5, 1.0, 0.0],  // 2
            [0.5, 0.3, 0.8],  // 3
            [0.5, 0.3, -0.8], // 4
        ];
        let mut dt = Delaunay3D::new(&points);

        let boundary_edges = vec![
            (0, 1),
            (1, 2),
            (0, 2),
            (0, 3),
            (1, 3),
            (2, 3),
            (0, 4),
            (1, 4),
            (2, 4),
            (3, 4),
        ];

        let boundary_faces: Vec<[usize; 3]> = vec![
            [0, 1, 2],
            [0, 1, 3],
            [0, 2, 3],
            [1, 2, 3],
            [0, 1, 4],
            [0, 2, 4],
            [1, 2, 4],
            [0, 3, 4],
            [1, 3, 4],
            [2, 3, 4],
        ];

        // Phase 1: recover edges
        let (_edge_ok, _edge_fail, _) = recover_edges(&mut dt, &boundary_edges);

        // Phase 2: recover faces
        let (_face_ok, face_fail, _) = recover_faces_no_bail(&mut dt, &boundary_faces);

        // Verify as many faces as possible exist
        for face in &boundary_faces {
            let (a, b, c) = (face[0], face[1], face[2]);
            {
                let exists = face_exists_in_tets(&dt, a, b, c);
                if !exists {
                    assert!(
                        face_fail > 0,
                        "Face ({a}, {b}, {c}) not present but no failures reported"
                    );
                }
            }
        }

        // Verify no panics and sensible counts
        assert!(
            _face_ok + face_fail <= boundary_faces.len(),
            "Total should not exceed input count"
        );
    }

    #[test]
    fn test_recover_faces_counts() {
        // Mix of present and missing faces -- verify counting is correct.
        let vertices = vec![
            [0.0, 0.0, 0.0],  // 0
            [2.0, 0.0, 0.0],  // 1
            [1.0, 2.0, 0.0],  // 2
            [1.0, 0.7, 1.5],  // 3
            [1.0, 0.7, -1.5], // 4
        ];
        let mut dt = build_test_mesh(vertices, vec![[0, 1, 2, 3], [0, 1, 2, 4]]);

        // Face (0,1,2) is present. Face (0,3,4) is missing (3 and 4 not in same tet).
        let boundary_faces: Vec<[usize; 3]> = vec![
            [0, 1, 2], // present
            [0, 1, 3], // present (face of T0)
        ];

        let (recovered, failed, _) = recover_faces_no_bail(&mut dt, &boundary_faces);
        assert_eq!(recovered, 0, "Both faces are already present");
        assert_eq!(failed, 0, "No failures expected");
    }

    // -----------------------------------------------------------------------
    // P0/P1 tests: transactional flips + constraint guard + quad diagonal flip
    // -----------------------------------------------------------------------

    /// Count live finite (non-hull) tets.
    fn live_finite_count(dt: &Delaunay3D) -> usize {
        (0..dt.tets.len())
            .filter(|&i| dt.is_live(i) && !dt.tets[i].is_hull())
            .count()
    }

    /// Snapshot of the live finite tets as a sorted vertex-multiset, for
    /// byte-for-byte (modulo ordering) no-op comparison.
    fn live_finite_snapshot(dt: &Delaunay3D) -> Vec<[usize; 4]> {
        let mut v: Vec<[usize; 4]> = (0..dt.tets.len())
            .filter(|&i| dt.is_live(i) && !dt.tets[i].is_hull())
            .map(|i| {
                let mut k = dt.tets[i].verts;
                k.sort();
                k
            })
            .collect();
        v.sort();
        v
    }

    /// Validate the live finite tet mesh: no negative-volume tets and
    /// symmetric adjacency among live tets.
    fn mesh_is_consistent(dt: &Delaunay3D) -> bool {
        for i in 0..dt.tets.len() {
            if !dt.is_live(i) || dt.tets[i].is_hull() {
                continue;
            }
            let v = dt.tets[i].verts;
            let o = orient_3d(
                dt.vertices[v[0]],
                dt.vertices[v[1]],
                dt.vertices[v[2]],
                dt.vertices[v[3]],
            );
            if o <= 0.0 {
                return false;
            }
            for fi in 0..4 {
                let nb = dt.tets[i].adj[fi];
                if nb == usize::MAX || !dt.is_live(nb) {
                    continue;
                }
                if !dt.tets[nb].adj.contains(&i) {
                    return false;
                }
            }
        }
        true
    }

    /// Build the LShaped-style coplanar sliver ring: a flat-face quad whose
    /// WRONG diagonal (1,3) is shared by a ring of FIVE tets (> 4, so
    /// `remove_edge` does not touch it). The quad corners 0,1,2,3 lie in
    /// z=0; the wanted diagonal (0,2) and the wrong diagonal (1,3) are the two
    /// in-plane diagonals (they cross at the origin, orient_3d(0,2,1,3)==0). The
    /// ring of (1,3) walks the apices [0, 4, 2, 6, 5] - one apex above (4) and
    /// two below (5,6) the plane plus the two in-plane corners 0 and 2.
    fn coplanar_sliver_ring() -> Delaunay3D {
        let vertices = vec![
            [-1.0, 0.0, 0.0],  // 0  (quad corner, -x, in plane)  wanted-diag end
            [0.0, -1.0, 0.0],  // 1  (quad corner, -y, in plane)  wrong-diag end
            [1.0, 0.0, 0.0],   // 2  (quad corner, +x, in plane)  wanted-diag end
            [0.0, 1.0, 0.0],   // 3  (quad corner, +y, in plane)  wrong-diag end
            [0.0, 0.0, 1.0],   // 4  apex above
            [-0.5, 0.0, -1.0], // 5  apex below (-x side)
            [0.5, 0.0, -1.0],  // 6  apex below (+x side)
        ];
        // Five tets around edge (1,3), cyclic apices [0,4,2,6,5].
        let tets = vec![
            [1, 3, 0, 4],
            [1, 3, 4, 2],
            [1, 3, 2, 6],
            [1, 3, 6, 5],
            [1, 3, 5, 0],
        ];
        build_test_mesh(vertices, tets)
    }

    /// A PINCHED ring around edge (1, 3): apex 4 sits at two positions of the
    /// cycle, so the link "polygon" is a figure-eight through vertex 4 rather
    /// than a simple cycle.
    ///
    /// Six tets with apex cycle `[0, 4, 2, 5, 4, 6]`. Every tet has a distinct
    /// vertex set and non-zero volume, so neither a duplicate-tet check nor a
    /// volume check can see the defect: it lives purely in the cyclic
    /// structure. This is the shape the coplanar-region rebuild produces when
    /// its 2-D flip log replays an inverse flip pair as coincident tets.
    fn pinched_apex_ring() -> Delaunay3D {
        let vertices = vec![
            [1.0, 0.0, 0.0],   // 0  apex
            [0.0, 0.0, -1.0],  // 1  ring edge end
            [-0.5, 0.9, 0.0],  // 2  apex
            [0.0, 0.0, 1.0],   // 3  ring edge end
            [0.5, 0.9, 0.0],   // 4  apex, REPEATED in the cycle
            [-1.0, 0.0, 0.0],  // 5  apex
            [-0.6, -0.8, 0.0], // 6  apex
        ];
        let tets = vec![
            [1, 3, 0, 4],
            [1, 3, 4, 2],
            [1, 3, 2, 5],
            [1, 3, 5, 4],
            [1, 3, 4, 6],
            [1, 3, 6, 0],
        ];
        build_test_mesh(vertices, tets)
    }

    /// Index of the live tet carrying exactly `verts`.
    fn find_tet(dt: &Delaunay3D, verts: [usize; 4]) -> usize {
        let mut want = verts;
        want.sort_unstable();
        (0..dt.tets.len())
            .find(|&i| {
                if !dt.is_live(i) {
                    return false;
                }
                let mut got = dt.tets[i].verts;
                got.sort_unstable();
                got == want
            })
            .unwrap_or_else(|| panic!("no live tet with vertex set {want:?}"))
    }

    #[test]
    fn a_pinched_ring_is_refused() {
        // Its tets are six distinct ones of some volume: only the order of the
        // corners shows that the polygon has no inside.
        let mut dt = pinched_apex_ring();
        let mut tets = live_finite_snapshot(&dt);
        tets.dedup();
        assert_eq!(tets.len(), 6);
        // Four tets have the face (1, 3, 4). However they are linked, as two
        // rings or as one that passes corner 4 twice, there is no polygon.
        assert!(flips::ring_around(&dt, 1, 3).is_none());
        let corners = [0, 4, 2, 5, 4, 6];
        let ring: Vec<usize> = (0..6)
            .map(|k| find_tet(&dt, [1, 3, corners[k], corners[(k + 1) % 6]]))
            .collect();
        for k in 0..6 {
            let next = (k + 1) % 6;
            for (t, away, other) in [
                (ring[k], corners[k], ring[next]),
                (ring[next], corners[(k + 2) % 6], ring[k]),
            ] {
                let slot = dt.tets[t].verts.iter().position(|&v| v == away).unwrap();
                dt.tets[t].adj[slot] = other;
            }
        }
        assert!(flips::ring_around(&dt, 1, 3).is_none());
    }

    #[test]
    fn a_ring_is_walked_in_order() {
        let ring = flips::ring_around(&coplanar_sliver_ring(), 1, 3).expect("a closed ring");
        assert_eq!(ring.tets.len(), 5);
        let start = ring.polygon.iter().position(|&v| v == 0).unwrap();
        let mut order: Vec<usize> = (0..5).map(|k| ring.polygon[(start + k) % 5]).collect();
        if order[1] != 4 {
            order[1..].reverse();
        }
        assert_eq!(order, [0, 4, 2, 6, 5]);
    }

    #[test]
    fn test_coplanar_ring_flip_recovers_wanted_diagonal() {
        // The flat-face quad's wrong diagonal (1,3) has a 5-tet ring; the wanted
        // diagonal (0,2) is absent. The coplanar ring reducer must flip (1,3)
        // away so the wanted diagonal (0,2) appears - and do so deterministically
        // (identical result every run, since the only nondeterminism would come
        // from iteration order, which the DP/sort eliminate).
        let empty_segs = HashSet::default();
        let empty_faces = HashSet::default();

        // Sanity: the two diagonals are coplanar and cross in the interior.
        {
            let dt = coplanar_sliver_ring();
            assert_eq!(
                orient_3d(
                    dt.vertices[0],
                    dt.vertices[2],
                    dt.vertices[1],
                    dt.vertices[3]
                ),
                0.0,
                "wanted (0,2) and wrong (1,3) diagonals must be coplanar"
            );
            assert!(segments_cross_interior(&dt.vertices, [0, 2], [1, 3]));
            assert!(
                edge_exists_in_tets(&dt, 1, 3),
                "wrong diagonal present initially"
            );
            assert!(
                !edge_exists_in_tets(&dt, 0, 2),
                "wanted diagonal absent initially"
            );
            assert!(
                remove_edge(&mut coplanar_sliver_ring(), 1, 3, &Constraint::None).is_none(),
                "five tets are more than a 4-4 flip takes"
            );
        }

        // Run the reducer twice; both must recover (0,2) and yield IDENTICAL
        // tetrahedra (deterministic).
        let run = || {
            let mut dt = coplanar_sliver_ring();
            let protect = ProtectedBoundary {
                active: Constraint::Edge(0, 2),
                segments: &empty_segs,
                faces: &empty_faces,
            };
            let ok = clear_edge(&mut dt, 1, 3, &protect);
            (ok, dt)
        };
        let (ok1, dt1) = run();
        let (ok2, dt2) = run();
        assert!(
            ok1,
            "coplanar ring reducer must clear the wrong diagonal (1,3)"
        );
        assert!(ok2);
        assert!(
            edge_exists_in_tets(&dt1, 0, 2),
            "wanted diagonal (0,2) recovered"
        );
        assert!(
            !edge_exists_in_tets(&dt1, 1, 3),
            "wrong diagonal (1,3) removed"
        );
        assert!(
            mesh_is_consistent(&dt1),
            "reduced mesh must be orientation+adjacency consistent"
        );

        // Determinism: identical live finite tet sets (as sorted vertex tuples).
        assert_eq!(
            live_finite_snapshot(&dt1),
            live_finite_snapshot(&dt2),
            "coplanar reducer must be deterministic (identical mesh both runs)"
        );
    }

    #[test]
    fn test_coplanar_ring_flip_protects_recovered_boundary() {
        // If the wrong diagonal (1,3) is itself a PROTECTED (already-recovered)
        // boundary segment, the reducer must refuse to remove it (no-op), leaving
        // the mesh unchanged.
        let mut segs = HashSet::default();
        segs.insert((1usize, 3usize));
        let empty_faces = HashSet::default();

        let mut dt = coplanar_sliver_ring();
        let before = live_finite_snapshot(&dt);
        let protect = ProtectedBoundary {
            active: Constraint::Edge(0, 2),
            segments: &segs,
            faces: &empty_faces,
        };
        let ok = clear_edge(&mut dt, 1, 3, &protect);
        assert!(!ok, "must not remove a protected segment");
        assert_eq!(
            before,
            live_finite_snapshot(&dt),
            "mesh must be unchanged (no-op)"
        );
        assert!(
            edge_exists_in_tets(&dt, 1, 3),
            "protected (1,3) still present"
        );
    }

    #[test]
    fn test_flip_2_to_3_transactional_noop_on_degenerate() {
        // Two tets sharing face (0,1,2) where apices 3 and 4 are positioned so
        // the new edge (3,4) would be coplanar with a face edge → at least one
        // candidate new tet is degenerate (orient == 0). The flip must be a
        // true no-op: same live count, identical snapshot, still consistent.
        //
        // Put 3 and 4 in the SAME z=0 plane as edge (0,1) so that the
        // candidate tet (0,1,3,4) is flat.
        let vertices = vec![
            [0.0, 0.0, 0.0],  // 0
            [2.0, 0.0, 0.0],  // 1
            [1.0, 2.0, 0.5],  // 2 (off the z=0 plane)
            [0.5, -1.0, 0.0], // 3 (in z=0 plane with 0,1)
            [1.5, -1.0, 0.0], // 4 (in z=0 plane with 0,1)
        ];
        let mut dt = build_test_mesh(vertices, vec![[0, 1, 2, 3], [0, 1, 2, 4]]);

        let before_count = live_finite_count(&dt);
        let before_snap = live_finite_snapshot(&dt);

        let t3 = (0..dt.tets.len())
            .find(|&i| dt.is_live(i) && dt.tets[i].verts.contains(&3))
            .unwrap();
        let t4 = (0..dt.tets.len())
            .find(|&i| dt.is_live(i) && dt.tets[i].verts.contains(&4))
            .unwrap();

        let result = flip_face(&mut dt, t3, t4, &Constraint::None);
        assert!(result.is_none(), "degenerate 2-3 flip must be rejected");
        assert_eq!(
            live_finite_count(&dt),
            before_count,
            "rejected flip must not change live tet count"
        );
        assert_eq!(
            live_finite_snapshot(&dt),
            before_snap,
            "rejected flip must leave the mesh unchanged"
        );
        assert!(mesh_is_consistent(&dt), "mesh must remain consistent");
    }

    #[test]
    fn test_flip_2_to_3_transactional_noop_on_constraint() {
        // A geometrically valid 2-3 flip that the constraint forbids: the new
        // edge (3,4) crosses the constraint face (0,1,2) interior. Must no-op.
        let vertices = vec![
            [0.0, 0.0, 0.0],  // 0
            [2.0, 0.0, 0.0],  // 1
            [1.0, 2.0, 0.0],  // 2
            [1.0, 0.7, 1.5],  // 3 (above)
            [1.0, 0.7, -1.5], // 4 (below)
        ];
        let mut dt = build_test_mesh(vertices, vec![[0, 1, 2, 3], [0, 1, 2, 4]]);

        let before_count = live_finite_count(&dt);
        let before_snap = live_finite_snapshot(&dt);

        let t3 = (0..dt.tets.len())
            .find(|&i| dt.is_live(i) && dt.tets[i].verts.contains(&3))
            .unwrap();
        let t4 = (0..dt.tets.len())
            .find(|&i| dt.is_live(i) && dt.tets[i].verts.contains(&4))
            .unwrap();

        // The new edge (3,4) pierces triangle (0,1,2) → forbidden.
        let result = flip_face(&mut dt, t3, t4, &Constraint::Face([0, 1, 2]));
        assert!(
            result.is_none(),
            "constraint-violating 2-3 flip must be rejected"
        );
        assert_eq!(live_finite_count(&dt), before_count);
        assert_eq!(live_finite_snapshot(&dt), before_snap);
        assert!(mesh_is_consistent(&dt));

        // With no constraint, the same flip must succeed (sanity).
        assert!(flip_face(&mut dt, t3, t4, &Constraint::None).is_some());
        assert!(edge_exists_in_tets(&dt, 3, 4));
        assert!(mesh_is_consistent(&dt));
    }

    /// The 8 corner vertices of the unit cube.
    fn cube_vertices() -> Vec<[f64; 3]> {
        vec![
            [0.0, 0.0, 0.0], // 0
            [1.0, 0.0, 0.0], // 1
            [1.0, 1.0, 0.0], // 2
            [0.0, 1.0, 0.0], // 3
            [0.0, 0.0, 1.0], // 4
            [1.0, 0.0, 1.0], // 5
            [1.0, 1.0, 1.0], // 6
            [0.0, 1.0, 1.0], // 7
        ]
    }

    /// The 12 triangles (2 per face) of the closed cube surface, oriented
    /// consistently (outward); orientation is irrelevant to face recovery,
    /// which is order-independent.
    fn cube_surface_tris() -> Vec<[usize; 3]> {
        vec![
            // bottom z=0 (quad 0,1,2,3) split on diagonal 0-2
            [0, 1, 2],
            [0, 2, 3],
            // top z=1 (quad 4,5,6,7) split on diagonal 4-6
            [4, 5, 6],
            [4, 6, 7],
            // front y=0 (0,1,5,4) split on diagonal 0-5
            [0, 1, 5],
            [0, 5, 4],
            // back y=1 (3,2,6,7) split on diagonal 3-6
            [3, 2, 6],
            [3, 6, 7],
            // left x=0 (0,3,7,4) split on diagonal 0-7
            [0, 3, 7],
            [0, 7, 4],
            // right x=1 (1,2,6,5) split on diagonal 1-6
            [1, 2, 6],
            [1, 6, 5],
        ]
    }

    #[test]
    fn test_cube_quad_diagonal_swap_milestone() {
        // Build the Delaunay of the 8 cube corners. The Delaunay frequently
        // picks the OPPOSITE diagonal on a quad face, so some wanted boundary
        // triangle is absent. Diagonal-swap recovery must restore it, and full
        // recover_faces_no_bail over all 12 cube tris must finish with failed==0.
        let pts = cube_vertices();
        let mut dt = Delaunay3D::new(&pts);

        let tris = cube_surface_tris();

        // Find at least one wanted triangle that is currently missing.
        let missing: Vec<[usize; 3]> = tris
            .iter()
            .copied()
            .filter(|t| !face_exists_in_tets(&dt, t[0], t[1], t[2]))
            .collect();
        assert!(
            !missing.is_empty(),
            "expected the Delaunay of cube corners to be missing at least one \
             boundary triangle (wrong diagonal); got none"
        );

        // Recover the first missing quad triangle by diagonal swap alone, and
        // assert BOTH triangles of that quad become present afterwards.
        let m = missing[0];
        let mate = quad_mate(&tris, m);
        assert!(
            recover_face_by_ring_flip(&mut dt, m[0], m[1], m[2]),
            "diagonal-swap recovery should restore missing triangle {m:?}"
        );
        assert!(
            face_exists_in_tets(&dt, m[0], m[1], m[2]),
            "triangle {m:?} must exist after diagonal swap"
        );
        if let Some(mate) = mate {
            assert!(
                face_exists_in_tets(&dt, mate[0], mate[1], mate[2]),
                "the other triangle {mate:?} of the swapped quad must also be present"
            );
        }
        assert!(
            mesh_is_consistent(&dt),
            "mesh must stay consistent after the swap"
        );

        // Now run full no-bail recovery over all 12 cube triangles.
        let (_rec, failed, failed_faces) = recover_faces_no_bail(&mut dt, &tris);
        assert_eq!(
            failed, 0,
            "all 12 cube boundary triangles must be recoverable; failed={failed} {failed_faces:?}"
        );
        for t in &tris {
            assert!(
                face_exists_in_tets(&dt, t[0], t[1], t[2]),
                "cube triangle {t:?} must be present after recovery"
            );
        }
        assert!(mesh_is_consistent(&dt));
    }

    /// Given the wanted triangle `m` of a cube face, return the OTHER triangle
    /// of the same coplanar quad (the one sharing exactly the quad diagonal),
    /// if present in `tris`.
    fn quad_mate(tris: &[[usize; 3]], m: [usize; 3]) -> Option<[usize; 3]> {
        // Cube faces are listed in consecutive pairs in cube_surface_tris().
        for pair in tris.chunks(2) {
            if pair.len() == 2 {
                let mut a = pair[0];
                let mut b = pair[1];
                a.sort();
                b.sort();
                let mut ms = m;
                ms.sort();
                if a == ms {
                    return Some(pair[1]);
                }
                if b == ms {
                    return Some(pair[0]);
                }
            }
        }
        None
    }

    #[test]
    fn test_cube_recovery_is_deterministic() {
        // Determinism of the diagonal-swap recovery.
        //
        // (1) Same input ordering, run twice → identical recovered boundary
        //     face set (the swap's diagonal tie-break depends only on vertex
        //     ids, not on arena layout, so repeated runs agree exactly).
        //
        // (2) NOTE on reordering: the 8 cube corners are cospherical, so a
        //     different insertion order yields a *different but equally valid*
        //     Delaunay triangulation. In some orderings a wanted boundary quad's
        //     wrong diagonal is shared by a 3-tet RING (an interior edge with
        //     three incident tets), which the ring flip does not take. We document
        //     this here rather than asserting full cross-ordering closure, which is
        //     out of scope for P0/P1. The canonical-ordering cube DOES reach
        //     failed==0 (see test_cube_quad_diagonal_swap_milestone).

        let canonical = cube_vertices();
        let tris = cube_surface_tris();

        let run = || {
            let mut dt = Delaunay3D::new(&canonical);
            let (rec, failed, _) = recover_faces_no_bail(&mut dt, &tris);
            let faces: HashSet<[usize; 3]> = boundary_face_set(&dt, |v| v);
            (rec, failed, faces)
        };

        let (rec_a, failed_a, faces_a) = run();
        let (rec_b, failed_b, faces_b) = run();

        assert_eq!(rec_a, rec_b, "recovered count must be deterministic");
        assert_eq!(failed_a, failed_b, "failed count must be deterministic");
        assert_eq!(
            faces_a, faces_b,
            "recovered face set must be identical across identical runs"
        );

        // For the canonical ordering the diagonal swap closes every quad.
        assert_eq!(failed_a, 0, "canonical cube must fully recover");
        let mut wanted: HashSet<[usize; 3]> = HashSet::default();
        for t in &tris {
            let mut s = *t;
            s.sort();
            wanted.insert(s);
        }
        for w in &wanted {
            assert!(faces_a.contains(w), "wanted face {w:?} must be present");
        }

        // Document the cross-ordering limitation as an observed (non-fatal)
        // fact: under this permutation some quads need the next-phase reducer.
        let perm = [3usize, 1, 7, 0, 5, 2, 6, 4];
        let permuted_pts: Vec<[f64; 3]> = perm.iter().map(|&old| canonical[old]).collect();
        let mut inv = [0usize; 8];
        for (new, &old) in perm.iter().enumerate() {
            inv[old] = new;
        }
        let tris_perm: Vec<[usize; 3]> = tris
            .iter()
            .map(|t| [inv[t[0]], inv[t[1]], inv[t[2]]])
            .collect();
        let mut dt_p = Delaunay3D::new(&permuted_pts);
        let (_pr, pf, _) = recover_faces_no_bail(&mut dt_p, &tris_perm);
        if pf != 0 {
            println!(
                "permuted cube leaves {pf} face(s) for the \
                 next-phase edge-star reducer (the ring flip needs four tets). \
                 This is expected at P0/P1."
            );
        }
    }

    /// Boxes whose faces are grids of squares, each cut along either diagonal:
    /// flipping a wrong diagonal must keep the tets on both sides linked.
    #[test]
    fn recovering_box_faces_leaves_no_broken_link() {
        let mut state = 7;
        for [nx, ny, nz] in [[1, 1, 1], [2, 1, 1], [2, 2, 1], [3, 2, 2]] {
            let size = [nx, ny, nz];
            let mut points = Vec::new();
            let mut ids: HashMap<[usize; 3], usize> = HashMap::default();
            let mut faces = Vec::new();
            for axis in 0..3 {
                let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
                for (side, i, j) in (0..2 * size[u] * size[w])
                    .map(|k| (k % 2 * size[axis], k / 2 % size[u], k / 2 / size[u]))
                {
                    let quad = [[0, 0], [1, 0], [1, 1], [0, 1]].map(|[di, dj]| {
                        let mut p = [0; 3];
                        (p[axis], p[u], p[w]) = (side, i + di, j + dj);
                        *ids.entry(p).or_insert_with(|| {
                            points.push(p.map(|x| x as f64));
                            points.len() - 1
                        })
                    });
                    let k = (lcg(&mut state) >> 40) as usize % 2;
                    faces.push([quad[k], quad[k + 1], quad[k + 2]]);
                    faces.push([quad[k], quad[k + 2], quad[(k + 3) % 4]]);
                }
            }
            let mut dt = Delaunay3D::new(&points);
            let wrong = |dt: &Delaunay3D| {
                let missing = |f: &&[usize; 3]| !face_exists_in_tets(dt, f[0], f[1], f[2]);
                faces.iter().filter(missing).count()
            };
            let before = wrong(&dt);
            for f in &faces {
                recover_face_by_ring_flip(&mut dt, f[0], f[1], f[2]);
            }
            assert!(wrong(&dt) < before, "{size:?}");
            for i in (0..dt.tets.len()).filter(|&i| dt.is_live(i)) {
                for nb in dt.tets[i].adj {
                    assert!(dt.is_live(nb) && dt.tets[nb].adj.contains(&i));
                }
            }
        }
    }

    /// Collect the set of all live-tet faces, mapping each vertex through
    /// `map` (used to translate a permuted mesh back to canonical labels),
    /// then sorting each face for set membership.
    fn boundary_face_set(dt: &Delaunay3D, map: impl Fn(usize) -> usize) -> HashSet<[usize; 3]> {
        let mut set = HashSet::default();
        for i in 0..dt.tets.len() {
            if !dt.is_live(i) || dt.tets[i].is_hull() {
                continue;
            }
            for fi in 0..4 {
                let face = delaunay3d::opposite_face(dt.tets[i].verts, fi);
                let mut f = [map(face[0]), map(face[1]), map(face[2])];
                f.sort();
                set.insert(f);
            }
        }
        set
    }

    // -----------------------------------------------------------------------
    // ADHOC: ground-truth adjacency audit for flip relinking.
    // -----------------------------------------------------------------------

    /// Return a list of human-readable adjacency defects in the live finite mesh.
    ///
    /// Ground truth is recomputed from scratch (faces_match over all live finite
    /// tet pairs). Reports:
    ///  - dangling: adj points at a freed/out-of-range index
    ///  - asym: A->B recorded but B->A missing
    ///  - wrong: A->B recorded but A and B do NOT share a face
    ///  - missing: A and B truly share a face but the adj link is unset on one/both
    ///  - bad_face: adj[fi] set but the face it claims to be across isn't the
    ///    actual shared face with that neighbor
    fn adjacency_defects(dt: &Delaunay3D) -> Vec<String> {
        let mut out = Vec::new();
        let live: Vec<usize> = (0..dt.tets.len())
            .filter(|&i| dt.is_live(i) && !dt.tets[i].is_hull())
            .collect();

        // 1) Every recorded link must be valid, symmetric, on the right face.
        for &i in &live {
            for fi in 0..4 {
                let nb = dt.tets[i].adj[fi];
                if nb == usize::MAX {
                    continue;
                }
                if nb >= dt.tets.len() || !dt.is_live(nb) {
                    out.push(format!("dangling: tet {i} face {fi} -> dead/oob {nb}"));
                    continue;
                }
                if dt.tets[nb].is_hull() {
                    continue; // hull neighbors are allowed and not audited here
                }
                // The face this link claims must actually be shared with nb.
                let claimed = delaunay3d::opposite_face(dt.tets[i].verts, fi);
                let shares = (0..4).any(|fj| {
                    delaunay3d::faces_match(
                        &claimed,
                        &delaunay3d::opposite_face(dt.tets[nb].verts, fj),
                    )
                });
                if !shares {
                    out.push(format!(
                        "wrong: tet {i} face {fi} {claimed:?} -> {nb} (no shared face)"
                    ));
                }
                if !dt.tets[nb].adj.contains(&i) {
                    out.push(format!("asym: {i} -> {nb} but {nb} !-> {i}"));
                }
            }
        }

        // 2) Every truly-shared face between two live finite tets must be linked
        //    both ways.
        for ai in 0..live.len() {
            for bi in (ai + 1)..live.len() {
                let (a, b) = (live[ai], live[bi]);
                if let Some((fa, fb)) = delaunay3d::shared_face_indices(&dt.tets[a], &dt.tets[b]) {
                    if dt.tets[a].adj[fa] != b {
                        out.push(format!(
                            "missing: {a} shares face with {b} but adj[{fa}]={}",
                            dt.tets[a].adj[fa]
                        ));
                    }
                    if dt.tets[b].adj[fb] != a {
                        out.push(format!(
                            "missing: {b} shares face with {a} but adj[{fb}]={}",
                            dt.tets[b].adj[fb]
                        ));
                    }
                }
            }
        }
        out
    }

    /// A box made of 6 tets around the main diagonal (0..7 are cube corners,
    /// 8 is the center). Surrounds the two pivot tets with real neighbors so
    /// the external relinking path is fully exercised.
    fn surrounded_pair() -> (Delaunay3D, usize, usize) {
        // T1=(0,1,2,3) T2=(0,1,2,4) share face (0,1,2).
        // Add outer neighbors across each non-shared face of T1 and T2 so that
        // EVERY external face has a real neighbor whose back-pointer must be
        // fixed by the flip.
        let vertices = vec![
            [0.0, 0.0, 0.0],    // 0
            [2.0, 0.0, 0.0],    // 1
            [1.0, 2.0, 0.0],    // 2
            [1.0, 0.7, 2.0],    // 3 (above)
            [1.0, 0.7, -2.0],   // 4 (below)
            [1.0, 0.7, 5.0],    // 5 far above  -> neighbor of T1 across (0,1,3)? built generically
            [-3.0, -1.0, 1.0],  // 6
            [5.0, -1.0, 1.0],   // 7
            [1.0, 6.0, 1.0],    // 8
            [-3.0, -1.0, -1.0], // 9
            [5.0, -1.0, -1.0],  //10
            [1.0, 6.0, -1.0],   //11
        ];
        // Neighbors of T1=(0,1,2,3): across (1,2,3)->8, (0,2,3)->6, (0,1,3)->? use 7
        // Neighbors of T2=(0,1,2,4): across (1,2,4)->11,(0,2,4)->9,(0,1,4)->10
        let tets = vec![
            [0, 1, 2, 3], // T1
            [0, 1, 2, 4], // T2
            [1, 2, 3, 8],
            [0, 2, 3, 6],
            [0, 1, 3, 7],
            [1, 2, 4, 11],
            [0, 2, 4, 9],
            [0, 1, 4, 10],
        ];
        let dt = build_test_mesh(vertices, tets);
        let t1 = (0..dt.tets.len())
            .find(|&i| {
                let mut v = dt.tets[i].verts;
                v.sort();
                dt.is_live(i) && v == [0, 1, 2, 3]
            })
            .unwrap();
        let t2 = (0..dt.tets.len())
            .find(|&i| {
                let mut v = dt.tets[i].verts;
                v.sort();
                dt.is_live(i) && v == [0, 1, 2, 4]
            })
            .unwrap();
        (dt, t1, t2)
    }

    #[test]
    fn audit_flip_2_to_3_external_relink() {
        let (mut dt, t1, t2) = surrounded_pair();
        let pre = adjacency_defects(&dt);
        assert!(pre.is_empty(), "precondition mesh already broken: {pre:?}");
        let res = flip_face(&mut dt, t1, t2, &Constraint::None);
        assert!(res.is_some(), "2-3 flip should succeed here");
        let defects = adjacency_defects(&dt);
        assert!(
            defects.is_empty(),
            "2-3 flip left adjacency defects: {defects:#?}"
        );
    }

    #[test]
    fn adv_bad_ring_q_absent_from_one_tet() {
        // Adversarial: a "bad ring" where the union of non-{p,q} verts is
        // exactly 3 BUT one tet does not actually contain q.
        //   p=3, q=4.
        //   T1 = {p,q,a,b} = {3,4,0,1}
        //   T2 = {p,q,b,c} = {3,4,1,2}
        //   T3 = {p,a,b,c} = {3,0,1,2}  (NO q=4)
        // non-{3,4} verts: {0,1} u {1,2} u {0,1,2} = {0,1,2} -> len 3.
        let vertices = vec![
            [0.0, 0.0, 0.0],  // 0 = a
            [2.0, 0.0, 0.0],  // 1 = b
            [1.0, 2.0, 0.0],  // 2 = c
            [1.0, 0.7, 2.0],  // 3 = p (above plane abc)
            [1.0, 0.7, -2.0], // 4 = q (below plane abc)
        ];
        let tets = vec![
            [0, 1, 3, 4], // T1: a,b,p,q
            [1, 2, 3, 4], // T2: b,c,p,q
            [0, 1, 2, 3], // T3: a,b,c,p  (no q!)
        ];
        let mut dt = build_test_mesh(vertices, tets);
        let ring: Vec<usize> = (0..dt.tets.len()).filter(|&i| dt.is_live(i)).collect();
        assert_eq!(ring.len(), 3);
        // Sanity: only 2 of the 3 tets actually contain q=4.
        let n_with_q = ring
            .iter()
            .filter(|&&i| dt.tets[i].verts.contains(&4))
            .count();
        assert_eq!(n_with_q, 2, "setup: exactly two tets should contain q");

        let res = remove_edge(&mut dt, 3, 4, &Constraint::None);
        let defects = adjacency_defects(&dt);
        if res.is_some() {
            assert!(
                defects.is_empty(),
                "a flip that reports success left a corrupt mesh: {defects:#?}"
            );
        }
    }

    #[test]
    fn audit_flip_3_to_2_external_relink() {
        // Build a 3-tet ring around edge (p,q) surrounded by 6 outer neighbors.
        // Ring vertices a,b,c form a triangle; p above, q below.
        let vertices = vec![
            [0.0, 0.0, 0.0],  // 0 = a
            [2.0, 0.0, 0.0],  // 1 = b
            [1.0, 2.0, 0.0],  // 2 = c
            [1.0, 0.7, 2.0],  // 3 = p (above)
            [1.0, 0.7, -2.0], // 4 = q (below)
            // outer neighbors, one per external face of the ring (6 faces)
            [-3.0, -1.0, 3.0],  // 5
            [5.0, -1.0, 3.0],   // 6
            [1.0, 6.0, 3.0],    // 7
            [-3.0, -1.0, -3.0], // 8
            [5.0, -1.0, -3.0],  // 9
            [1.0, 6.0, -3.0],   //10
        ];
        // Ring tets around edge (3,4): each is (edge endpoints? ) -- actually a
        // 3-2 ring is 3 tets each sharing edge (p,q)=(3,4):
        //   (a,b,p,q),(b,c,p,q),(c,a,p,q)
        let tets = vec![
            [0, 1, 3, 4], // a,b,p,q
            [1, 2, 3, 4], // b,c,p,q
            [2, 0, 3, 4], // c,a,p,q
            // external neighbors: faces containing p=3 -> (a,b,p),(b,c,p),(c,a,p)
            [0, 1, 3, 7], // across (0,1,3)
            [1, 2, 3, 5], // across (1,2,3)
            [2, 0, 3, 6], // across (2,0,3)
            // faces containing q=4 -> (a,b,q),(b,c,q),(c,a,q)
            [0, 1, 4, 10],
            [1, 2, 4, 8],
            [2, 0, 4, 9],
        ];
        let mut dt = build_test_mesh(vertices, tets);
        let pre = adjacency_defects(&dt);
        assert!(pre.is_empty(), "precondition mesh already broken: {pre:?}");

        let ring: Vec<usize> = (0..dt.tets.len())
            .filter(|&i| {
                let mut v = dt.tets[i].verts;
                v.sort();
                dt.is_live(i)
                    && v.contains(&3)
                    && v.contains(&4)
                    && (v == [0, 1, 3, 4] || v == [1, 2, 3, 4] || v == [0, 2, 3, 4])
            })
            .collect();
        assert_eq!(ring.len(), 3, "expected 3 ring tets, got {ring:?}");

        let res = remove_edge(&mut dt, 3, 4, &Constraint::None);
        assert!(res.is_some(), "3-2 flip should succeed here");
        let defects = adjacency_defects(&dt);
        assert!(
            defects.is_empty(),
            "3-2 flip left adjacency defects: {defects:#?}"
        );
    }

    // Cheap deterministic LCG for the fuzz test.
    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    #[test]
    fn audit_random_flip_fuzz() {
        let mut failures: Vec<String> = Vec::new();
        let mut done = [0; 3];
        for seed in 0u64..400 {
            let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
            let npts = 8 + (lcg(&mut s) % 8) as usize;
            let mut pts: Vec<[f64; 3]> = Vec::new();
            for _ in 0..npts {
                let x = (lcg(&mut s) % 1000) as f64 / 100.0;
                let y = (lcg(&mut s) % 1000) as f64 / 100.0;
                let z = (lcg(&mut s) % 1000) as f64 / 100.0;
                pts.push([x, y, z]);
            }
            let mut dt = Delaunay3D::new(&pts);
            let volume = live_volume(&dt);
            let none = (HashSet::default(), HashSet::default());

            for _ in 0..20 {
                let choose = lcg(&mut s) % 3;
                let live: Vec<usize> = (0..dt.tets.len())
                    .filter(|&i| dt.is_live(i) && !dt.tets[i].is_hull())
                    .collect();
                if live.is_empty() {
                    break;
                }
                let t1 = live[(lcg(&mut s) as usize) % live.len()];
                let fi = (lcg(&mut s) % 4) as usize;
                let t2 = dt.tets[t1].adj[fi];
                let interior = t2 != usize::MAX && dt.is_live(t2) && !dt.tets[t2].is_hull() && {
                    let mut ok = true;
                    for &t in &[t1, t2] {
                        for ff in 0..4 {
                            let nb = dt.tets[t].adj[ff];
                            if nb == usize::MAX || nb == t1 || nb == t2 {
                                continue;
                            }
                            if !dt.is_live(nb) || dt.tets[nb].is_hull() {
                                ok = false;
                            }
                        }
                    }
                    ok
                };
                let did = if choose == 0 {
                    if interior {
                        flip_face(&mut dt, t1, t2, &Constraint::None).is_some()
                    } else {
                        false
                    }
                } else if choose == 1 {
                    let v = dt.tets[t1].verts;
                    remove_edge(&mut dt, v[fi], v[(fi + 1) % 4], &Constraint::None).is_some()
                } else {
                    let v = dt.tets[t1].verts;
                    let ei = (lcg(&mut s) % 6) as usize;
                    let edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
                    let (p, q) = (v[edges[ei].0], v[edges[ei].1]);
                    // Rings of any size, on the hull too.
                    let protect = ProtectedBoundary {
                        active: Constraint::None,
                        segments: &none.0,
                        faces: &none.1,
                    };
                    clear_edge(&mut dt, p, q, &protect) && !edge_exists_in_tets(&dt, p, q)
                };
                if did {
                    done[choose as usize] += 1;
                    let now = live_volume(&dt);
                    assert!(
                        (now - volume).abs() <= 1e-9 * volume,
                        "seed {seed} kind {choose}: volume {volume} became {now}"
                    );
                    let defects = adjacency_defects(&dt);
                    if !defects.is_empty() {
                        failures.push(format!(
                            "seed {seed} kind {choose}: {} defect(s); first: {}",
                            defects.len(),
                            defects[0]
                        ));
                        break;
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "fuzz found adjacency defects:\n{}",
            failures.join("\n")
        );
        assert!(done.iter().all(|&n| n > 100), "flips made: {done:?}");
    }

    /// The volume of the finite tets.
    fn live_volume(dt: &Delaunay3D) -> f64 {
        let live: Vec<usize> = (0..dt.tets.len()).filter(|&t| dt.is_live(t)).collect();
        flipvol_of(dt, &live)
    }

    #[test]
    fn a_point_put_in_by_splitting_ends_up_delaunay() {
        let none = (HashSet::default(), HashSet::default());
        let protect = ProtectedBoundary {
            active: Constraint::None,
            segments: &none.0,
            faces: &none.1,
        };
        // Faces opposite `v` with a point beyond them inside the sphere.
        let bad = |dt: &Delaunay3D, v: usize| {
            let around = tets_incident_to_vertex(dt, v).into_iter();
            around
                .filter(|&t| {
                    let verts = dt.tets[t].verts;
                    let beyond = dt.tets[t].adj[verts.iter().position(|&x| x == v).unwrap()];
                    if is_hull_tet(&dt.tets[beyond]) {
                        return false;
                    }
                    let [a, b, c, d] = verts.map(|x| dt.vertices[x]);
                    let other = dt.tets[beyond]
                        .verts
                        .into_iter()
                        .find(|x| !verts.contains(x));
                    in_sphere(a, b, c, d, dt.vertices[other.unwrap()]) > 0.0
                })
                .count()
        };
        let (mut before, mut after) = (0, 0);
        for seed in 0..60 {
            let mut state = seed + 1;
            let mut coordinate = || (lcg(&mut state) >> 40) as f64 / (1 << 24) as f64;
            let points: Vec<[f64; 3]> = (0..40).map(|_| [(); 3].map(|_| coordinate())).collect();
            let mut dt = Delaunay3D::new(&points);
            dt.build_vert_tets();
            let volume = live_volume(&dt);
            let v = dt.insert_steiner_local([0.5; 3]).expect("a point inside");
            before += bad(&dt, v);
            let flips = make_delaunay_at(&mut dt, v, &protect);
            after += bad(&dt, v);
            assert!(flips < 1000, "seed {seed}: {flips} flips");
            assert!((live_volume(&dt) - volume).abs() <= 1e-9 * volume);
            assert!(adjacency_defects(&dt).is_empty(), "seed {seed}");
        }
        assert!(before > 100, "{before} faces to flip is no test");
        assert_eq!(after, 0, "of {before} faces that were not Delaunay");
    }

    #[test]
    fn an_obstruction_is_what_the_segment_leaves_the_first_tet_through() {
        // One tet with its corner 0 at the origin and the others on the axes.
        let mesh = |target: [f64; 3]| {
            let axes = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let mut vertices = axes.to_vec();
            vertices.push(target);
            build_test_mesh(vertices, vec![[0, 1, 2, 3]])
        };
        let met = |target| first_obstruction(&mesh(target), 0, 4);
        match met([1.0, 1.0, 1.0]) {
            Obstruction::CrossesFace { mut face, .. } => {
                face.sort_unstable();
                assert_eq!(face, [1, 2, 3]);
            }
            other => panic!("{other:?}"),
        }
        match met([1.0, 1.0, 0.0]) {
            Obstruction::CrossesEdge { u, v } => assert_eq!((u.min(v), u.max(v)), (1, 2)),
            other => panic!("{other:?}"),
        }
        assert_eq!(met([0.0, 2.0, 0.0]), Obstruction::HitsVertex { v: 2 });
        // Vertex 2 is on the line, but beyond the end.
        assert_eq!(met([0.0, 0.5, 0.0]), Obstruction::Boundary);
        assert_eq!(met([-1.0, 1.0, 1.0]), Obstruction::Boundary);
    }

    /// Hull-aware recovery on a cube WITH interior points: after recovery every
    /// one of the 12 boundary triangles must be a proper BOUNDARY INTERFACE -
    /// present as a face of a live finite tet whose neighbour across that face is a HULL tet
    /// (`verts[3] == INFINITE`). Checking face *presence* alone is not enough: when the hull
    /// does not adopt the same diagonal, every face is present yet the cube leaks end-to-end
    /// (the carve floods the interior). The wrong-diagonal edge goes through the hull-aware
    /// `remove_edge` so both the interior and the hull adopt the wanted diagonal.
    #[test]
    fn test_cube_with_interior_all_faces_are_hull_interfaces() {
        // 10-scale cube corners + a 3x3x3 grid of strictly-interior points.
        let mut pts: Vec<[f64; 3]> = cube_vertices()
            .iter()
            .map(|v| [v[0] * 10.0, v[1] * 10.0, v[2] * 10.0])
            .collect();
        for &x in &[2.5, 5.0, 7.5] {
            for &y in &[2.5, 5.0, 7.5] {
                for &z in &[2.5, 5.0, 7.5] {
                    pts.push([x, y, z]);
                }
            }
        }
        let tris = cube_surface_tris();

        let mut dt = Delaunay3D::new(&pts);

        // Edges first, then faces - the order the conforming volume path uses.
        let mut eset = HashSet::default();
        for t in &tris {
            let (a, b, c) = (t[0], t[1], t[2]);
            eset.insert((a.min(b), a.max(b)));
            eset.insert((b.min(c), b.max(c)));
            eset.insert((a.min(c), a.max(c)));
        }
        // Sorted for the same reason the production path sorts: recovery order
        // changes the mesh, so an unsorted HashSet makes this test flaky.
        let mut eset: Vec<(usize, usize)> = eset.into_iter().collect();
        eset.sort_unstable();
        for (a, b) in eset {
            flip_to_segment(&mut dt, a, b);
        }
        let (_rec, failed, failed_faces) = recover_faces_no_bail(&mut dt, &tris);
        assert_eq!(
            failed, 0,
            "all 12 cube faces must be recoverable with interior points; failed {failed_faces:?}"
        );

        // The mesh must remain a valid, overlap-free simplicial complex: every
        // live finite tet positively oriented, the total finite volume exactly
        // the cube volume (overlaps would inflate it), and adjacency consistent.
        assert!(mesh_is_consistent(&dt), "mesh must stay consistent");
        let mut vol = 0.0;
        for i in 0..dt.tets.len() {
            if dt.is_live(i) && !dt.tets[i].is_hull() {
                let v = dt.tets[i].verts;
                vol += orient_3d(
                    dt.vertices[v[0]],
                    dt.vertices[v[1]],
                    dt.vertices[v[2]],
                    dt.vertices[v[3]],
                )
                .abs()
                    / 6.0;
            }
        }
        assert!(
            (vol - 1000.0).abs() < 1e-6,
            "finite tets must tile the cube exactly (no overlaps): vol={vol:.4}"
        );

        // THE MISSING ASSERTION: every boundary triangle is a proper interface
        // between a live finite tet and a HULL tet. Find each boundary face on a
        // finite tet and require its neighbour across that face to be a hull tet.
        for tri in &tris {
            let mut want = *tri;
            want.sort();
            let mut found_interface = false;
            'search: for i in 0..dt.tets.len() {
                if !dt.is_live(i) || dt.tets[i].is_hull() {
                    continue;
                }
                let v = dt.tets[i].verts;
                for fi in 0..4 {
                    let mut f = delaunay3d::opposite_face(v, fi);
                    f.sort();
                    if f == want {
                        let nb = dt.tets[i].adj[fi];
                        if nb != usize::MAX && dt.is_live(nb) && dt.tets[nb].is_hull() {
                            found_interface = true;
                            break 'search;
                        }
                    }
                }
            }
            assert!(
                found_interface,
                "boundary triangle {tri:?} must be an interface to a HULL tet \
                 (so the carve flood is blocked); it is not - the hull kept the \
                 wrong diagonal"
            );
        }
    }

    #[test]
    fn test_recover_face_by_edge_flips_pierced_facet() {
        // A missing boundary facet (0,1,2) is pierced by the interior edge
        // (3,4): three tets form the ring around (3,4), with ring vertices
        // 0,1,2. The segment (3,4) crosses the interior of triangle (0,1,2),
        // which is exactly why the facet is absent. recover_face_by_edge_flips
        // must reduce the star of (3,4) (a 3-ring → 3-to-2 flip) and recover the
        // facet. This is the general piercing-edge case, not a
        // coplanar-quad diagonal swap.
        let vertices = vec![
            [0.0, 0.0, 0.0],  // 0
            [2.0, 0.0, 0.0],  // 1
            [1.0, 2.0, 0.0],  // 2
            [1.0, 0.7, 1.5],  // 3 (above z=0)
            [1.0, 0.7, -1.5], // 4 (below z=0)
        ];
        let mut dt = build_test_mesh(vertices, vec![[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]]);

        // The facet is missing; its three edges are present; (3,4) pierces it.
        assert!(!face_exists_in_tets(&dt, 0, 1, 2));
        assert!(edge_exists_in_tets(&dt, 0, 1));
        assert!(edge_exists_in_tets(&dt, 1, 2));
        assert!(edge_exists_in_tets(&dt, 2, 0));
        assert!(edge_exists_in_tets(&dt, 3, 4));

        assert!(
            recover_face_by_edge_flips(&mut dt, 0, 1, 2),
            "piercing-edge facet recovery should recover (0,1,2)"
        );
        assert!(face_exists_in_tets(&dt, 0, 1, 2));
        // The obstructing edge (3,4) must be gone after the reduction.
        assert!(!edge_exists_in_tets(&dt, 3, 4));

        // All live finite tets must remain positively oriented.
        for (i, t) in dt.tets.iter().enumerate() {
            if !dt.is_live(i) || t.is_hull() {
                continue;
            }
            let v = t.verts;
            let o = orient_3d(
                dt.vertices[v[0]],
                dt.vertices[v[1]],
                dt.vertices[v[2]],
                dt.vertices[v[3]],
            );
            assert!(
                o > 0.0,
                "tet {i} non-positive after edge-flip recovery: {o}"
            );
        }
    }

    #[test]
    fn test_recover_face_by_edge_flips_bails_when_edge_missing() {
        // If one of the facet's own edges is absent, the piercing-edge recovery
        // must bail (return false) without mutating the mesh - the global edge
        // recovery owns edges. Here (3,4) is never an edge (two tets share face
        // (0,1,2)), so facet (0,3,4) has a missing edge (3,4).
        let vertices = vec![
            [0.0, 0.0, 0.0],  // 0
            [2.0, 0.0, 0.0],  // 1
            [1.0, 2.0, 0.0],  // 2
            [1.0, 0.7, 1.5],  // 3
            [1.0, 0.7, -1.5], // 4
        ];
        let mut dt = build_test_mesh(vertices, vec![[0, 1, 2, 3], [0, 1, 2, 4]]);
        let live_before = (0..dt.tets.len()).filter(|&i| dt.is_live(i)).count();

        assert!(!edge_exists_in_tets(&dt, 3, 4));
        assert!(
            !recover_face_by_edge_flips(&mut dt, 0, 3, 4),
            "must bail when a facet edge is missing"
        );
        // Mesh unchanged (no flips committed).
        let live_after = (0..dt.tets.len()).filter(|&i| dt.is_live(i)).count();
        assert_eq!(
            live_before, live_after,
            "no-op bail must not change the mesh"
        );
    }

    // -----------------------------------------------------------------------
    // Lawson restoration: conforming refinement CONVERGES on a thin slab
    // -----------------------------------------------------------------------

    /// Build the closed triangulated surface of an axis-aligned box
    /// [0,lx]x[0,ly]x[0,lz] from its 8 corners (each face split on a diagonal).
    /// Returns (verts, tris).
    fn box_surface(lx: f64, ly: f64, lz: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let verts = vec![
            [0.0, 0.0, 0.0], // 0
            [lx, 0.0, 0.0],  // 1
            [lx, ly, 0.0],   // 2
            [0.0, ly, 0.0],  // 3
            [0.0, 0.0, lz],  // 4
            [lx, 0.0, lz],   // 5
            [lx, ly, lz],    // 6
            [0.0, ly, lz],   // 7
        ];
        let tris = vec![
            [0, 2, 1],
            [0, 3, 2], // z=0
            [4, 5, 6],
            [4, 6, 7], // z=lz
            [0, 1, 5],
            [0, 5, 4], // y=0
            [2, 3, 7],
            [2, 7, 6], // y=ly
            [0, 4, 7],
            [0, 7, 3], // x=0
            [1, 2, 6],
            [1, 6, 5], // x=lx
        ];
        (verts, tris)
    }

    /// Flood-carve the interior of a fully boundary-conforming tetrahedralization
    /// (mirror of `mod::carve_interior`, replicated here so the test stays in this
    /// module) and return the enclosed volume.
    fn carved_volume(dt: &Delaunay3D, faces: &[[usize; 3]]) -> f64 {
        use std::collections::VecDeque;
        let bset: HashSet<[usize; 3]> = faces
            .iter()
            .map(|f| {
                let mut s = *f;
                s.sort();
                s
            })
            .collect();
        let n = dt.tets.len();
        let mut outside = vec![false; n];
        let mut q: VecDeque<usize> = VecDeque::new();
        for i in 0..n {
            if dt.is_live(i) && dt.tets[i].is_hull() {
                outside[i] = true;
                q.push_back(i);
            }
        }
        while let Some(ti) = q.pop_front() {
            let verts = dt.tets[ti].verts;
            for (fi, &nb) in dt.tets[ti].adj.iter().enumerate() {
                if nb == usize::MAX || nb >= n || !dt.is_live(nb) || outside[nb] {
                    continue;
                }
                let mut face = delaunay3d::opposite_face(verts, fi);
                face.sort();
                if bset.contains(&face) {
                    continue;
                }
                outside[nb] = true;
                q.push_back(nb);
            }
        }
        let mut seen = HashSet::default();
        let mut vol = 0.0;
        for i in 0..n {
            if !dt.is_live(i) || dt.tets[i].is_hull() || outside[i] {
                continue;
            }
            let mut k = dt.tets[i].verts;
            k.sort();
            if seen.insert(k) {
                let v = dt.tets[i].verts;
                vol += orient_3d(
                    dt.vertices[v[0]],
                    dt.vertices[v[1]],
                    dt.vertices[v[2]],
                    dt.vertices[v[3]],
                )
                .abs()
                    / 6.0;
            }
        }
        vol
    }

    #[test]
    fn segment_recovery_converges_on_thin_slab() {
        // A 1 x 10 x 10 slab is the canonical hard case for local-split-only
        // refinement: the Delaunay of its corners picks face diagonals that do
        // not match the wanted boundary triangulation, and a thin solid makes the
        // sub-segments through a Steiner point NON-Delaunay - so the
        // local-split-only refinement recurses without converging. With Lawson
        // restoration after each split it must converge in a BOUNDED number of
        // splits, every boundary face present, and the carved volume must equal
        // the analytical box volume to 1e-9.
        let (verts, tris) = box_surface(1.0, 10.0, 10.0);
        let mut all_points = verts.clone();
        // A few interior points so the slab has genuine interior tets.
        for &x in &[0.5_f64] {
            for &y in &[2.5_f64, 5.0, 7.5] {
                for &z in &[2.5_f64, 5.0, 7.5] {
                    all_points.push([x, y, z]);
                }
            }
        }
        let n_pts_before = all_points.len();

        let mut dt = Delaunay3D::new(&all_points);
        let mut cur_faces: Vec<[usize; 3]> = tris.clone();

        let seg_ok = recover_segments_with_steiner(&mut dt, &mut cur_faces);
        assert!(seg_ok, "segment recovery must converge on the thin slab");
        let facet_ok = recover_facets_with_steiner(&mut dt, &mut cur_faces);
        assert!(facet_ok, "facet recovery must converge on the thin slab");

        // BOUNDED splits: the refined surface must not have blown up. A healthy
        // slab adds at most a handful of Steiner points; a non-converging cascade
        // would add hundreds. (The original 8 corners + 9 interior = 17 points;
        // allow a generous bound that still fails loudly on a sliver cascade.)
        let n_steiner = dt.vertices.len() - n_pts_before;
        assert!(
            n_steiner < 200,
            "refinement must converge with bounded splits; added {n_steiner} Steiner points"
        );

        // Every refined boundary face must be present in the mesh.
        let mut failed = 0usize;
        for f in &cur_faces {
            if !face_exists_in_tets(&dt, f[0], f[1], f[2]) {
                failed += 1;
            }
        }
        assert_eq!(failed, 0, "all refined boundary faces must be present");

        // The carved interior volume must equal the analytical slab volume.
        let analytical = 1.0 * 10.0 * 10.0;
        let carved = carved_volume(&dt, &cur_faces);
        assert!(
            (carved - analytical).abs() < 1e-9,
            "carved volume {carved} must equal analytical {analytical} within 1e-9"
        );
    }

    #[test]
    fn segment_recovery_converges_on_small_box() {
        // A well-shaped 1x1x1 cube with interior points: a sanity check that the
        // Lawson-restored conforming refinement still converges and carves the
        // exact unit volume (no regression on the easy case).
        let (verts, tris) = box_surface(1.0, 1.0, 1.0);
        let mut all_points = verts.clone();
        all_points.push([0.5, 0.5, 0.5]);
        let mut dt = Delaunay3D::new(&all_points);
        let mut cur_faces: Vec<[usize; 3]> = tris.clone();
        assert!(recover_segments_with_steiner(&mut dt, &mut cur_faces));
        assert!(recover_facets_with_steiner(&mut dt, &mut cur_faces));
        for f in &cur_faces {
            assert!(
                face_exists_in_tets(&dt, f[0], f[1], f[2]),
                "cube boundary face {f:?} must be present"
            );
        }
        let carved = carved_volume(&dt, &cur_faces);
        assert!(
            (carved - 1.0).abs() < 1e-9,
            "carved cube volume {carved} must equal 1.0 within 1e-9"
        );
    }
}
