//! Flips: exchanging a few tets for others that fill the same space.
//!
//! There are two. Across a face, two tets become three around a new edge
//! (Lawson, "Properties of n-dimensional triangulations", Comput. Aided Geom.
//! Des. 3 (1986)). Around an edge, its ring of tets is replaced by joining the
//! edge's two ends to a triangulation of the polygon the ring makes (Shewchuk,
//! "Two discrete optimization algorithms for the topological improvement of
//! tetrahedral meshes" (2002)). For rings of three and four tets that is the
//! 3-2 and the 4-4 flip.
//!
//! Each is worked out in full before the mesh is touched, and a flip that is
//! refused leaves the mesh as it was.

use super::*;

/// Longest ring [`clear_edge`] works on: the work grows with its cube.
const LONGEST_RING: usize = 24;

/// What to do with a triangle that is in one plane with an end of the edge.
#[derive(Clone, Copy, PartialEq)]
enum Flat {
    /// Do not use it: every new tet has a volume.
    Refuse,
    /// Use it, on the side [`orient_3d_sos`] puts it.
    Settle,
}

/// The signed volume of the tet, times six.
fn volume6(tets: &Delaunay3D, verts: [usize; 4]) -> f64 {
    let [a, b, c, d] = verts.map(|v| tets.vertices[v]);
    orient_3d(a, b, c, d)
}

/// The side of the plane of `face` that `apex` is on, never zero.
fn settled_side(tets: &Delaunay3D, face: [usize; 3], apex: usize) -> f64 {
    let [a, b, c] = face;
    let at = |v: usize| tets.vertices[v];
    orient_3d_sos(at(a), a, at(b), b, at(c), c, at(apex), apex)
}

/// The faces of `cells` that belong to only one of them, as `(cell, slot)`,
/// and those that belong to two as pairs. `None` if a face belongs to more.
type Faces = (Vec<(usize, usize)>, Vec<[(usize, usize); 2]>);
fn split_faces(cells: &[[usize; 4]]) -> Option<Faces> {
    let mut sides: Vec<([usize; 3], (usize, usize))> = Vec::with_capacity(4 * cells.len());
    for (c, &cell) in cells.iter().enumerate() {
        for slot in 0..4 {
            let mut face = delaunay3d::opposite_face(cell, slot);
            face.sort_unstable();
            sides.push((face, (c, slot)));
        }
    }
    sides.sort_unstable();
    let (mut single, mut paired) = (Vec::new(), Vec::new());
    for same in sides.chunk_by(|x, y| x.0 == y.0) {
        match same {
            [one] => single.push(one.1),
            [one, two] => paired.push([one.1, two.1]),
            _ => return None,
        }
    }
    Some((single, paired))
}

/// Replace the tets `old` by `new`, if both have the same outline and the same
/// volume. Returns the new tets, in the order given.
///
/// The outline alone does not show that `new` fills it once: tets that overlap
/// or leave a gap can have it too, but not with the volume.
fn exchange(tets: &mut Delaunay3D, old: &[usize], new: &[[usize; 4]]) -> Option<Vec<usize>> {
    let gone: Vec<[usize; 4]> = old.iter().map(|&t| tets.tets[t].verts).collect();
    let (rim, _) = split_faces(&gone)?;
    let (new_rim, inner) = split_faces(new)?;
    // Both are in the order of the faces.
    let same_face = |a: (usize, usize), b: (usize, usize)| {
        let (x, y) = (gone[a.0], new[b.0]);
        delaunay3d::faces_match(
            &delaunay3d::opposite_face(x, a.1),
            &delaunay3d::opposite_face(y, b.1),
        )
    };
    if rim.len() != new_rim.len() || !rim.iter().zip(&new_rim).all(|(&a, &b)| same_face(a, b)) {
        return None;
    }
    if !flip_volume_ok(flipvol_of(tets, old), flipvol_of_candidates(tets, new)) {
        return None;
    }

    let outside: Vec<usize> = rim
        .iter()
        .map(|&(c, slot)| tets.tets[old[c]].adj[slot])
        .collect();
    for &t in old {
        tets.free_tet(t);
    }
    let made: Vec<usize> = new
        .iter()
        .map(|&verts| {
            tets.alloc_tet(Tet {
                verts,
                adj: [usize::MAX; 4],
            })
        })
        .collect();
    for [(c, i), (d, j)] in inner {
        tets.tets[made[c]].adj[i] = made[d];
        tets.tets[made[d]].adj[j] = made[c];
    }
    for (&(c, slot), &beyond) in new_rim.iter().zip(&outside) {
        if beyond == usize::MAX || !tets.is_live(beyond) {
            continue;
        }
        tets.tets[made[c]].adj[slot] = beyond;
        if let Some((_, back)) =
            delaunay3d::shared_face_indices(&tets.tets[made[c]], &tets.tets[beyond])
        {
            tets.tets[beyond].adj[back] = made[c];
        }
    }
    Some(made)
}

/// Replace two tets that share a face by three around the edge that joins the
/// corners `d` and `e` opposite it. Refused unless that edge goes through the
/// inside of the face, is new, and keeps clear of `constraint`.
pub fn flip_face(
    tets: &mut Delaunay3D,
    t1: usize,
    t2: usize,
    constraint: &Constraint,
) -> Option<Vec<usize>> {
    if is_hull_tet(&tets.tets[t1]) || is_hull_tet(&tets.tets[t2]) {
        return None;
    }
    let (at_d, at_e) = delaunay3d::shared_face_indices(&tets.tets[t1], &tets.tets[t2])?;
    let first = tets.tets[t1].verts;
    let (d, e) = (first[at_d], tets.tets[t2].verts[at_e]);
    // The new tets are the first with `e` in place of one corner of the face.
    // They all have a volume exactly when the pair is convex.
    let new: Vec<[usize; 4]> = (0..4)
        .filter(|&corner| corner != at_d)
        .map(|corner| {
            let mut verts = first;
            verts[corner] = e;
            verts
        })
        .collect();
    if new.iter().any(|&verts| volume6(tets, verts) <= 0.0)
        || edge_exists_in_tets(tets, d, e)
        || edge_crosses_constraint(tets, d, e, constraint)
    {
        return None;
    }
    exchange(tets, &[t1, t2], &new)
}

/// The tets around an edge, in order.
#[derive(Debug)]
pub(super) struct Ring {
    pub(super) tets: Vec<usize>,
    /// The other corners of the tets: `tets[k]` has `polygon[k]` and the one
    /// after it. [`INFINITE`] is among them where the edge is on the hull.
    pub(super) polygon: Vec<usize>,
}

/// The ring of tets around edge (p, q). `None` if it is not closed, if it is
/// not all the tets with that edge, or if the polygon comes back to a corner it has been at: it then has no inside.
///
/// Retriangulating a flat region can leave such a ring, by putting back an
/// edge it had flipped away.
pub(super) fn ring_around(tets: &Delaunay3D, p: usize, q: usize) -> Option<Ring> {
    let has_edge =
        |t: usize| tets.is_live(t) && [p, q].iter().all(|v| tets.tets[t].verts.contains(v));
    let around: Vec<usize> = if tets.index_active() {
        let around_p = tets.incident_tets(p).iter().map(|&t| t as usize);
        around_p.filter(|&t| has_edge(t)).collect()
    } else {
        (0..tets.tets.len()).filter(|&t| has_edge(t)).collect()
    };
    let first = *around.first()?;
    let corner_besides = |t: usize, known: usize| {
        let mut verts = tets.tets[t].verts.into_iter();
        verts.find(|&v| v != p && v != q && v != known)
    };
    let mut ring = Ring {
        tets: Vec::new(),
        polygon: Vec::new(),
    };
    let mut here = first;
    let mut corner = corner_besides(first, p)?;
    loop {
        if corner != INFINITE && ring.polygon.contains(&corner) {
            return None;
        }
        ring.tets.push(here);
        ring.polygon.push(corner);
        // The next tet is across the face that `corner` is not on.
        let next_corner = corner_besides(here, corner)?;
        let slot = tets.tets[here].verts.iter().position(|&v| v == corner)?;
        let next = tets.tets[here].adj[slot];
        if next == first {
            let all = ring.tets.len() == around.len();
            return (all && next_corner == ring.polygon[0]).then_some(ring);
        }
        if next == usize::MAX || !has_edge(next) || ring.tets.contains(&next) {
            return None;
        }
        (here, corner) = (next, next_corner);
    }
}

/// How good a triangle of the polygon is: the smaller of the volumes of the
/// two tets that join it to the ends of the edge. `None` if it cannot be used,
/// as those ends have to be on either side of it.
fn worth(tets: &Delaunay3D, triangle: [usize; 3], ends: [usize; 2], flat: Flat) -> Option<f64> {
    let finite: Vec<usize> = triangle.into_iter().filter(|&v| v != INFINITE).collect();
    match finite[..] {
        [a, b, c] => {
            let [p, q] = ends.map(|end| match flat {
                Flat::Refuse => volume6(tets, [a, b, c, end]),
                Flat::Settle => settled_side(tets, [a, b, c], end),
            });
            let apart = (p > 0.0 && q < 0.0) || (p < 0.0 && q > 0.0);
            apart.then(|| p.abs().min(q.abs()))
        }
        // It stands for two faces of the hull, which only need an area. They
        // hold no volume, so they never make a triangulation worse.
        [a, b] => {
            let has_area = |end: usize| {
                let [a, b, c] = [a, b, end].map(|v| tets.vertices[v]);
                let u: [f64; 3] = std::array::from_fn(|k| b[k] - a[k]);
                let v: [f64; 3] = std::array::from_fn(|k| c[k] - a[k]);
                (0..3).any(|k| u[k] * v[(k + 1) % 3] != u[(k + 1) % 3] * v[k])
            };
            ends.into_iter().all(has_area).then_some(f64::INFINITY)
        }
        _ => None,
    }
}

/// The triangulation of the polygon whose worst triangle is best, by dynamic
/// programming over its chains (Klincsek, "Minimal triangulations of polygonal
/// domains", 1980). `usable` says whether two corners may be joined.
fn best_triangulation(
    polygon: &[usize],
    worth: impl Fn([usize; 3]) -> Option<f64>,
    usable: impl Fn(usize, usize) -> bool,
) -> Option<Vec<[usize; 3]>> {
    let n = polygon.len();
    // For the chain from corner i to corner j: the worst triangle of its best
    // triangulation, and the corner that is joined to both i and j in it.
    let mut best: Vec<Vec<Option<(f64, usize)>>> = vec![vec![None; n]; n];
    for i in 0..n - 1 {
        best[i][i + 1] = Some((f64::INFINITY, i));
    }
    for length in 2..n {
        for i in 0..n - length {
            let j = i + length;
            // The last chain is closed by a side of the polygon.
            if length < n - 1 && !usable(polygon[i], polygon[j]) {
                continue;
            }
            for k in i + 1..j {
                let (Some((left, _)), Some((right, _))) = (best[i][k], best[k][j]) else {
                    continue;
                };
                let Some(own) = worth([polygon[i], polygon[k], polygon[j]]) else {
                    continue;
                };
                let worst = own.min(left).min(right);
                if best[i][j].is_none_or(|(value, _)| worst > value) {
                    best[i][j] = Some((worst, k));
                }
            }
        }
    }
    let mut triangles = Vec::with_capacity(n - 2);
    let mut chains = vec![(0, n - 1)];
    while let Some((i, j)) = chains.pop() {
        if j > i + 1 {
            let (_, k) = best[i][j]?;
            triangles.push([polygon[i], polygon[k], polygon[j]]);
            chains.extend([(i, k), (k, j)]);
        }
    }
    Some(triangles)
}

/// Remove edge (p, q) by retriangulating its ring.
fn retriangulate(
    tets: &mut Delaunay3D,
    [p, q]: [usize; 2],
    ring: &Ring,
    constraint: &Constraint,
    flat: Flat,
) -> Option<Vec<usize>> {
    if let [a, b, c] = ring.polygon[..] {
        // No edge is new here, but the face is.
        if ring.polygon.contains(&INFINITE)
            || face_exists_in_tets(tets, a, b, c)
            || face_crosses_constraint(tets, a, b, c, constraint)
        {
            return None;
        }
    }
    let triangles = best_triangulation(
        &ring.polygon,
        |triangle| worth(tets, triangle, [p, q], flat),
        |u, v| {
            u != INFINITE
                && v != INFINITE
                && !edge_exists_in_tets(tets, u, v)
                && !edge_crosses_constraint(tets, u, v, constraint)
        },
    )?;
    let mut new = Vec::with_capacity(2 * triangles.len());
    for triangle in triangles {
        let hull = triangle.iter().position(|&v| v == INFINITE);
        for end in [p, q] {
            new.push(if let Some(at) = hull {
                tets.oriented_hull_tet(triangle[(at + 1) % 3], triangle[(at + 2) % 3], end)
            } else {
                let [a, b, c] = triangle;
                let side = match flat {
                    Flat::Refuse => volume6(tets, [a, b, c, end]),
                    Flat::Settle => settled_side(tets, triangle, end),
                };
                if side > 0.0 {
                    [a, b, c, end]
                } else {
                    [b, a, c, end]
                }
            });
        }
    }
    exchange(tets, &ring.tets, &new)
}

/// Remove edge (p, q) if three or four tets surround it, by a 3-2 or a 4-4
/// flip. The four may include the two outside a flat boundary: that is how the
/// diagonal of a flat quad is swapped. Returns the new tets.
pub fn remove_edge(
    tets: &mut Delaunay3D,
    p: usize,
    q: usize,
    constraint: &Constraint,
) -> Option<Vec<usize>> {
    let ring = ring_around(tets, p, q)?;
    if ring.tets.len() > 4 {
        return None;
    }
    retriangulate(tets, [p, q], &ring, constraint, Flat::Refuse)
}

/// Remove edge (p, q) whatever surrounds it, tets of no volume included, unless
/// that would remove a protected edge or face. Returns whether it is gone.
///
/// For the edges that cross a wanted one within a flat face, where many flat
/// tets can meet.
pub(super) fn clear_edge(
    tets: &mut Delaunay3D,
    p: usize,
    q: usize,
    protect: &ProtectedBoundary,
) -> bool {
    if !edge_exists_in_tets(tets, p, q) {
        return true;
    }
    if ring_flip_destroys_protected(tets, p, q, protect) {
        return false;
    }
    let Some(ring) = ring_around(tets, p, q).filter(|r| r.tets.len() <= LONGEST_RING) else {
        return false;
    };
    let flat = if ring.tets.len() == 3 {
        Flat::Refuse
    } else {
        Flat::Settle
    };
    retriangulate(tets, [p, q], &ring, &protect.active, flat).is_some()
}

/// Rounds over the tets at a vertex before [`make_delaunay_at`] gives up on
/// those that still are not Delaunay.
const ROUNDS: usize = 64;

/// Flip until the faces opposite `vertex` in its tets are locally Delaunay, or
/// no flip that keeps the protected edges and faces is left. Returns the flips
/// made.
///
/// Inserting a point by splitting only the tets it is in leaves them badly
/// shaped, and the edges the surface needs at the point are mostly missing.
/// They are in the Delaunay tetrahedralization once the surface has points
/// enough, so flipping towards it brings them in.
///
/// Flipping face by face is Lawson's algorithm. In three dimensions it can get
/// stuck where the pair at a face is not convex; Joe ("Construction of
/// three-dimensional Delaunay triangulations using local transformations",
/// Comput. Aided Geom. Des. 8 (1991)) shows that a flip elsewhere at the same
/// vertex then helps, which is why every tet is looked at again after a round
/// that changed something.
pub fn make_delaunay_at(
    tets: &mut Delaunay3D,
    vertex: usize,
    protect: &ProtectedBoundary,
) -> usize {
    let most = tets.tets.len().clamp(256, 20_000);
    let mut flips = 0;
    for _ in 0..ROUNDS {
        let before = flips;
        let mut around = tets_incident_to_vertex(tets, vertex);
        around.sort_unstable();
        for t in around {
            // A flip earlier in the round may have replaced it.
            let still_there = tets.is_live(t)
                && !is_hull_tet(&tets.tets[t])
                && tets.tets[t].verts.contains(&vertex);
            if still_there && flip_towards_delaunay(tets, t, vertex, protect) {
                flips += 1;
                if flips >= most {
                    return flips;
                }
            }
        }
        if flips == before {
            break;
        }
    }
    flips
}

/// Flip away the face opposite `vertex` in tet `t` if the point beyond it is
/// inside the sphere through the tet.
fn flip_towards_delaunay(
    tets: &mut Delaunay3D,
    t: usize,
    vertex: usize,
    protect: &ProtectedBoundary,
) -> bool {
    let verts = tets.tets[t].verts;
    let Some(slot) = verts.iter().position(|&v| v == vertex) else {
        return false;
    };
    let beyond = tets.tets[t].adj[slot];
    if beyond == usize::MAX || !tets.is_live(beyond) || is_hull_tet(&tets.tets[beyond]) {
        return false;
    }
    let Some(&point) = tets.tets[beyond].verts.iter().find(|v| !verts.contains(v)) else {
        return false;
    };
    let [a, b, c, d] = verts.map(|v| tets.vertices[v]);
    if volume6(tets, verts) <= 0.0 || in_sphere(a, b, c, d, tets.vertices[point]) <= 0.0 {
        return false;
    }
    clear_face(tets, t, beyond, protect)
}

/// Remove the face between tets `t` and `beyond`: by a 2-3 flip, or where the
/// two are not convex by removing an edge of the face that makes them so.
/// Removing another edge would leave what is in the way there.
pub(super) fn clear_face(
    tets: &mut Delaunay3D,
    t: usize,
    beyond: usize,
    protect: &ProtectedBoundary,
) -> bool {
    if is_hull_tet(&tets.tets[t]) || is_hull_tet(&tets.tets[beyond]) {
        return false;
    }
    let verts = tets.tets[t].verts;
    let Some((slot, there)) = delaunay3d::shared_face_indices(&tets.tets[t], &tets.tets[beyond])
    else {
        return false;
    };
    let point = tets.tets[beyond].verts[there];
    if !flip23_destroys_protected(tets, t, beyond, protect)
        && flip_face(tets, t, beyond, &protect.active).is_some()
    {
        return true;
    }
    // The line between the two corners opposite the face passes outside these
    // edges.
    for corner in (0..4).filter(|&k| k != slot) {
        let mut turned = verts;
        turned[corner] = point;
        if volume6(tets, turned) > 0.0 {
            continue;
        }
        let edge: Vec<usize> = (0..4)
            .filter(|&k| k != slot && k != corner)
            .map(|k| verts[k])
            .collect();
        if !ring_flip_destroys_protected(tets, edge[0], edge[1], protect)
            && remove_edge(tets, edge[0], edge[1], &protect.active).is_some()
        {
            return true;
        }
    }
    false
}
