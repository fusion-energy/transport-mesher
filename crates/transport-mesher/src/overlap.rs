//! Inter-solid mesh overlap detection.
//!
//! DAGMC requires every point in space to belong to exactly one volume. Two
//! solids whose *meshes* interpenetrate break that even when the input CAD was
//! clean: a particle entering the doubly-claimed region is tracked in whichever
//! volume DAGMC thinks it is in, and when it hits the other volume's surface
//! from the inside the sense lookup hands it a volume that does not contain the
//! point. Sometimes that is a lost particle; sometimes it is silently the wrong
//! material, which is worse because nothing reports it.
//!
//! The CAD-level check catches overlapping *input*. This catches overlapping
//! *output*, which is a different failure: faceting two near-tangent curved
//! surfaces can make them cross by up to the chord tolerance even though the
//! solids only touch, and with `imprint=False` nothing has reconciled the
//! surfaces at all.
//!
//! # What is and is not an overlap
//!
//! Contact is not overlap, and a DAGMC assembly is mostly contact: a check
//! that flags touching solids is worse than no check. Two things separate them:
//!
//! * **Shared faces are excluded.** After imprinting, a face shared by two
//!   solids is stored once and both solids reference identical triangles. Those
//!   coincide exactly and would otherwise register as interpenetration. The
//!   caller passes the vertices lying on such faces and they are not tested.
//!   Note they are still part of the *surface* each solid is tested against:
//!   the inside/outside test needs each solid's full closed boundary.
//! * **Depth is reported, not a boolean.** Faceting artefacts penetrate by
//!   about the chord tolerance; a real overlap penetrates by a fraction of the
//!   geometry. Same test, magnitudes apart, so the caller thresholds on a
//!   number rather than this module guessing.
//!
//! # Coverage
//!
//! Two directional passes per pair, each testing one solid's features against
//! the other's closed surface:
//!
//! * vertex containment: catches deep overlap, and full containment via the
//!   opposite direction (if A swallows B, no vertex of A is inside B, but every
//!   vertex of B is inside A);
//! * edge crossing: catches shallow or glancing overlap where no vertex of
//!   either solid falls inside the other;
//! * face-interior sampling: catches the case both of the above miss, where
//!   the intersection curve runs exactly along shared edges so nothing on the
//!   1-skeleton is ever strictly inside.
//!
//! That third probe is not hypothetical padding. Two identical cubes offset
//! along one axis overlap in half their volume, yet every vertex and every edge
//! of each lies exactly on the other's surface, because their cross-sections
//! coincide: the only strictly-interior features are face interiors. An
//! axis-aligned duplicate of a part is an ordinary modelling slip, so a check
//! built only on vertices and edges would miss a 50% overlap.
//!
//! With face interiors included these probe the 0-, 1- and 2-dimensional
//! features of each mesh, which is what makes the pair equivalent to
//! triangle-triangle intersection without a tri-tri kernel: an interpenetration
//! of two closed surfaces puts some feature of one strictly inside the other.

use crate::vec3::dist;
use crate::volume::aabb_bvh::TriangleBvh;
use rayon::prelude::*;
use std::collections::BTreeMap;

/// A solid's id paired with its full closed boundary triangles.
pub type SolidBoundary = (usize, Vec<[usize; 3]>);

/// One overlapping pair.
#[derive(Debug, Clone)]
pub struct SolidOverlap {
    pub solid_a: usize,
    pub solid_b: usize,
    /// Deepest penetration found, in model units. The number to threshold on:
    /// compare against the meshing tolerance to tell a faceting artefact from a
    /// real overlap.
    pub max_depth: f64,
    /// Vertices of one solid found strictly inside the other.
    pub inside_vertices: usize,
    /// Edges of one solid that cross into the other.
    pub crossing_edges: usize,
    /// Triangles of one solid whose interior lies inside the other. The only
    /// signal when the two share cross-sections, where nothing on the
    /// 1-skeleton is ever strictly inside.
    pub inside_faces: usize,
    /// Boundary area of the doubly-claimed region, estimated by summing the
    /// triangle area each solid contributes inside the other.
    pub lens_area: f64,
    /// Estimated fraction of isotropic ray-fires that traverse the
    /// doubly-claimed region -- see [`find_solid_overlaps`].
    pub exposure: f64,
    /// The vertices of the overlap, sorted: those of the features counted
    /// above, and the corners of the triangles they lie behind.
    pub vertices: Vec<usize>,
}

fn tri_area(a: &[f64; 3], b: &[f64; 3], c: &[f64; 3]) -> f64 {
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let n = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt()
}

struct Prepared {
    id: usize,
    bvh: TriangleBvh,
    tris: Vec<[usize; 3]>,
    /// Testable vertices: those used by this solid and not on a shared face.
    verts: Vec<usize>,
    /// Testable edges, deduplicated, both endpoints testable.
    edges: Vec<(usize, usize)>,
    /// One vertex of each connected piece of the boundary (a hollow solid's
    /// outer surface and each of its voids).
    shells: Vec<usize>,
    lo: [f64; 3],
    hi: [f64; 3],
}

/// One vertex of each connected piece (shell) of a triangle mesh.
fn shell_representatives(tris: &[[usize; 3]]) -> Vec<usize> {
    let mut ids: Vec<usize> = tris.iter().flatten().copied().collect();
    ids.sort_unstable();
    ids.dedup();
    let local = |v: usize| ids.binary_search(&v).expect("a vertex of these triangles");
    let mut parent: Vec<usize> = (0..ids.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for t in tris {
        let a = root(&mut parent, local(t[0]));
        for &v in &t[1..] {
            let b = root(&mut parent, local(v));
            parent[b] = a;
        }
    }
    (0..ids.len())
        .filter(|&i| root(&mut parent, i) == i)
        .map(|i| ids[i])
        .collect()
}

/// A solid's surface and what of it is tested against the others.
fn prepare(
    vertices: &[[f64; 3]],
    (id, tris): &SolidBoundary,
    is_shared: impl Fn(usize) -> bool,
) -> Prepared {
    let tri_data: Vec<([f64; 3], [f64; 3], [f64; 3])> = tris
        .iter()
        .map(|t| (vertices[t[0]], vertices[t[1]], vertices[t[2]]))
        .collect();
    let mut lo = [f64::MAX; 3];
    let mut hi = [f64::MIN; 3];
    let mut verts: Vec<usize> = Vec::new();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for t in tris {
        for &v in t {
            for k in 0..3 {
                lo[k] = lo[k].min(vertices[v][k]);
                hi[k] = hi[k].max(vertices[v][k]);
            }
            if !is_shared(v) {
                verts.push(v);
            }
        }
        for &(u, w) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if !is_shared(u) && !is_shared(w) {
                edges.push((u.min(w), u.max(w)));
            }
        }
    }
    // Sorted rather than hashed: iteration order here reaches the
    // reported depth and counts, so it must not vary run to run.
    verts.sort_unstable();
    verts.dedup();
    edges.sort_unstable();
    edges.dedup();
    Prepared {
        id: *id,
        bvh: TriangleBvh::new(&tri_data),
        tris: tris.clone(),
        verts,
        edges,
        shells: shell_representatives(tris),
        lo,
        hi,
    }
}

fn aabbs_disjoint(a: &Prepared, b: &Prepared, pad: f64) -> bool {
    (0..3).any(|k| a.hi[k] + pad < b.lo[k] || b.hi[k] + pad < a.lo[k])
}

/// True when `p` lies outside `b`'s bounding box grown by `pad`, so it cannot
/// be inside `b`. Lets the per-feature tests skip, without a ray cast, the
/// features of a large solid that are nowhere near a small one it reaches.
fn outside_box(p: &[f64; 3], b: &Prepared, pad: f64) -> bool {
    (0..3).any(|k| p[k] < b.lo[k] - pad || p[k] > b.hi[k] + pad)
}

/// True when segment `p q` lies wholly to one side of `b`'s bounding box grown
/// by `pad` along some axis, so it cannot cross `b`'s boundary.
fn segment_misses_box(p: &[f64; 3], q: &[f64; 3], b: &Prepared, pad: f64) -> bool {
    (0..3).any(|k| {
        (p[k] < b.lo[k] - pad && q[k] < b.lo[k] - pad)
            || (p[k] > b.hi[k] + pad && q[k] > b.hi[k] + pad)
    })
}

/// How deep inside `bvh` the point is and the triangle it is nearest to, or
/// `None` if it is outside.
fn depth_inside(bvh: &TriangleBvh, p: &[f64; 3], eps: f64) -> Option<(f64, usize)> {
    // A point within eps of the surface is contact, whatever parity says: a
    // point exactly on it (a touching contact, or a vertex of a face shared
    // with a third solid) reads as "inside" about half the time. Asking that
    // first is also the cheap question, and on touching solids it settles
    // nearly every feature without the three parity rays.
    if bvh.any_within(p, eps) || !bvh.is_point_inside(p) {
        return None;
    }
    let (nearest, triangle) = bvh.nearest_on_surface(p);
    Some((dist(*p, nearest), triangle))
}

/// Find pairs of solids whose meshes share volume.
///
/// `solids` gives each solid's id and its **full closed boundary**: shared
/// faces included, because the inside/outside test needs a closed surface.
/// `shared_vertices` lists vertices lying on faces shared between solids; those
/// are excluded from being *tested*, since a shared face's triangles coincide
/// exactly and are contact rather than overlap.
///
/// `depth_eps` is the absolute depth below which a penetration is treated as a
/// point sitting on the surface rather than inside it.
///
/// `exposure` estimates the fraction of isotropic ray-fires that traverse the
/// doubly-claimed region. By the Cauchy/Santaló random-chord result, the
/// fraction of random chords of a convex enclosure meeting a convex body inside
/// it is the ratio of their surface areas, so this is the lens boundary area
/// over the model bounding box's area.
///
/// Treat it as an order of magnitude, not a bound. It is wrong in both
/// directions: a non-convex lens has its mean projected area counted with
/// multiplicity, which pushes the estimate up, while any part of the lens
/// boundary that coincides with both surfaces is inside neither solid and is
/// counted by neither pass, which pushes it down: two identical cubes
/// half-overlapped come out about 2x low for exactly that reason. What it is
/// reliably good for is the job it exists to do: separating a faceting sliver
/// at 1e-8 from a real overlap at 1e-2 without anyone having to run a transport
/// check to find out.
///
/// It also estimates *affected* tracks, not lost ones. Some mis-tracked
/// particles are silently given the wrong material rather than being lost,
/// which is why a clean lost-particle count does not certify the geometry.
pub fn find_solid_overlaps(
    vertices: &[[f64; 3]],
    solids: &[SolidBoundary],
    shared_vertices: &[usize],
    depth_eps: f64,
) -> Vec<SolidOverlap> {
    if solids.len() < 2 || vertices.is_empty() {
        return Vec::new();
    }

    let mut shared: Vec<usize> = shared_vertices.to_vec();
    shared.sort_unstable();
    shared.dedup();
    let is_shared = |v: usize| shared.binary_search(&v).is_ok();

    let prepared: Vec<Prepared> = solids
        .par_iter()
        .map(|solid| prepare(vertices, solid, is_shared))
        .collect();

    // Denominator for `exposure`: the model bounding box's surface area.
    let mut lo = [f64::MAX; 3];
    let mut hi = [f64::MIN; 3];
    for p in &prepared {
        for k in 0..3 {
            lo[k] = lo[k].min(p.lo[k]);
            hi[k] = hi[k].max(p.hi[k]);
        }
    }
    let (dx, dy, dz) = (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    let bbox_area = 2.0 * (dx * dy + dy * dz + dz * dx);

    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..prepared.len() {
        for j in (i + 1)..prepared.len() {
            if !aabbs_disjoint(&prepared[i], &prepared[j], depth_eps) {
                pairs.push((i, j));
            }
        }
    }

    let mut found: Vec<SolidOverlap> = pairs
        .par_iter()
        .filter_map(|&(i, j)| {
            let (a, b) = (&prepared[i], &prepared[j]);
            // Surfaces that never come within depth_eps of each other neither
            // touch nor cross, so each connected piece of one solid's boundary
            // lies wholly inside or wholly outside the other, and one vertex
            // of each piece says which. Only a direction with a piece inside
            // needs the per-feature pass. On nested shells this turns every
            // non-adjacent pair from a ray cast per vertex into a few. (One
            // vertex per solid is not enough: a hollow solid's outer surface
            // can be outside the other while its void's surface is inside.)
            let (run_ab, run_ba) = if a.bvh.surfaces_within(&b.bvh, depth_eps) {
                (true, true)
            } else {
                let inside = |x: &Prepared, y: &Prepared| {
                    x.shells
                        .iter()
                        .any(|&v| y.bvh.is_point_inside(&vertices[v]))
                };
                (inside(a, b), inside(b, a))
            };
            if !run_ab && !run_ba {
                return None;
            }
            let test = |run: bool, a: &Prepared, b: &Prepared| {
                if run {
                    directional(a, b, vertices, depth_eps)
                } else {
                    ((0.0, 0, 0, 0), 0.0, Vec::new())
                }
            };
            let (da, la, mut involved) = test(run_ab, a, b);
            let (db, lb, others) = test(run_ba, b, a);
            let max_depth = da.0.max(db.0);
            let inside_vertices = da.1 + db.1;
            let crossing_edges = da.2 + db.2;
            let inside_faces = da.3 + db.3;
            if inside_vertices == 0 && crossing_edges == 0 && inside_faces == 0 {
                return None;
            }
            let lens_area = la + lb;
            involved.extend(others);
            involved.sort_unstable();
            involved.dedup();
            Some(SolidOverlap {
                solid_a: a.id,
                solid_b: b.id,
                max_depth,
                inside_vertices,
                crossing_edges,
                inside_faces,
                lens_area,
                exposure: if bbox_area > 0.0 {
                    lens_area / bbox_area
                } else {
                    0.0
                },
                vertices: involved,
            })
        })
        .collect();

    // Deterministic order regardless of how rayon scheduled the pairs.
    found.sort_by(|x, y| {
        (x.solid_a, x.solid_b)
            .cmp(&(y.solid_a, y.solid_b))
            .then(y.max_depth.total_cmp(&x.max_depth))
    });
    found
}

/// Points where two solids' closed surface meshes come within `tolerance` of
/// each other.
///
/// For every pair of solids whose meshes come that close, up to `samples`
/// mesh vertices of one of them that lie within `tolerance` of the other's
/// surface, as `(solid_a, solid_b, points on solid_a)`. A pair whose meshes
/// come close only between vertices is returned with no points, and so is a
/// pair whose meshes share a vertex: a mesh vertex lies on its solid's CAD
/// surface, so one that belongs to both lies on both and the two touch.
/// Ordered by pair, whatever the thread scheduling.
///
/// The CAD layer uses these to tell solids that touch (each sample lies on
/// the other CAD solid) from solids separated by a real gap that faceting has
/// brought within the tolerance.
#[allow(clippy::type_complexity)]
pub fn contact_samples(
    vertices: &[[f64; 3]],
    solids: &[SolidBoundary],
    tolerance: f64,
    samples: usize,
) -> Vec<(usize, usize, Vec<[f64; 3]>)> {
    struct Solid {
        id: usize,
        bvh: TriangleBvh,
        verts: Vec<usize>,
        lo: [f64; 3],
        hi: [f64; 3],
    }
    let prepared: Vec<Solid> = solids
        .par_iter()
        .map(|(id, tris)| {
            let t: Vec<([f64; 3], [f64; 3], [f64; 3])> = tris
                .iter()
                .map(|t| (vertices[t[0]], vertices[t[1]], vertices[t[2]]))
                .collect();
            let mut verts: Vec<usize> = tris.iter().flatten().copied().collect();
            verts.sort_unstable();
            verts.dedup();
            let mut lo = [f64::MAX; 3];
            let mut hi = [f64::MIN; 3];
            for &v in &verts {
                for k in 0..3 {
                    lo[k] = lo[k].min(vertices[v][k]);
                    hi[k] = hi[k].max(vertices[v][k]);
                }
            }
            Solid {
                id: *id,
                bvh: TriangleBvh::new(&t),
                verts,
                lo,
                hi,
            }
        })
        .collect();
    let mut pairs = Vec::new();
    for i in 0..prepared.len() {
        for j in (i + 1)..prepared.len() {
            let (a, b) = (&prepared[i], &prepared[j]);
            if (0..3).any(|k| a.hi[k] + tolerance < b.lo[k] || b.hi[k] + tolerance < a.lo[k]) {
                continue;
            }
            pairs.push((i, j));
        }
    }
    let near = |a: &Solid, b: &Solid| -> Vec<[f64; 3]> {
        let mut out = Vec::new();
        for &v in &a.verts {
            let p = vertices[v];
            if (0..3).any(|k| p[k] < b.lo[k] - tolerance || p[k] > b.hi[k] + tolerance) {
                continue;
            }
            if dist(p, b.bvh.nearest_point_on_surface(&p)) <= tolerance {
                out.push(p);
                if out.len() >= samples {
                    break;
                }
            }
        }
        out
    };
    let mut found: Vec<(usize, usize, Vec<[f64; 3]>)> = pairs
        .par_iter()
        .filter_map(|&(i, j)| {
            let (a, b) = (&prepared[i], &prepared[j]);
            if !a.bvh.surfaces_within(&b.bvh, tolerance) {
                return None;
            }
            let (small, large) = if a.verts.len() <= b.verts.len() {
                (a, b)
            } else {
                (b, a)
            };
            if small
                .verts
                .iter()
                .any(|v| large.verts.binary_search(v).is_ok())
            {
                return Some((a.id, b.id, Vec::new()));
            }
            let from_a = near(a, b);
            if !from_a.is_empty() {
                return Some((a.id, b.id, from_a));
            }
            let from_b = near(b, a);
            if !from_b.is_empty() {
                return Some((b.id, a.id, from_b));
            }
            Some((a.id, b.id, Vec::new()))
        })
        .collect();
    found.sort_by_key(|&(a, b, _)| (a.min(b), a.max(b)));
    found
}

/// How far past the other solid's surface a vertex steps back, as a share of how deep it was:
/// the samples along an edge can miss its deepest point.
const STEP_BACK_MARGIN: f64 = 0.05;

/// Moves that take each of `pairs` of solids out of one another where they overlap.
///
/// A vertex, edge or face of one solid that is inside the other moves to the nearest point of the
/// other's surface and a little past it. Only the vertices `movable` says may move do. Where a
/// feature has none, the corners of the triangle it lies behind move the other way.
///
/// Returns each vertex to move with its displacement, in vertex order. One pass moves whole
/// facets by what one point of them needs, so ask again on the moved mesh whether any are left.
pub fn step_back(
    vertices: &[[f64; 3]],
    solids: &[SolidBoundary],
    pairs: &[(usize, usize)],
    depth_eps: f64,
    movable: impl Fn(usize) -> bool + Sync,
) -> Vec<(usize, [f64; 3])> {
    let mut wanted: Vec<usize> = pairs.iter().flat_map(|&(a, b)| [a, b]).collect();
    wanted.sort_unstable();
    wanted.dedup();
    let prepared: Vec<Prepared> = solids
        .par_iter()
        .filter(|(id, _)| wanted.binary_search(id).is_ok())
        .map(|solid| prepare(vertices, solid, |_| false))
        .collect();
    let of = |id: usize| prepared.iter().find(|p| p.id == id);
    let mut moves: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
    for &(a, b) in pairs {
        let (Some(a), Some(b)) = (of(a), of(b)) else {
            continue;
        };
        for (a, b) in [(a, b), (b, a)] {
            // What `p`, a point of the feature with these corners, asks of which vertices.
            let ask = |p: [f64; 3], corners: &[usize]| -> Vec<(usize, [f64; 3])> {
                if outside_box(&p, b, depth_eps) {
                    return Vec::new();
                }
                let Some((depth, behind)) = depth_inside(&b.bvh, &p, depth_eps) else {
                    return Vec::new();
                };
                let (nearest, _) = b.bvh.nearest_on_surface(&p);
                let far = 1.0 + STEP_BACK_MARGIN + 2.0 * depth_eps / depth;
                let out: [f64; 3] = std::array::from_fn(|k| far * (nearest[k] - p[k]));
                let own: Vec<_> = (corners.iter())
                    .filter(|&&v| movable(v))
                    .map(|&v| (v, out))
                    .collect();
                if !own.is_empty() {
                    return own;
                }
                (b.tris[behind].iter())
                    .filter(|&&v| movable(v))
                    .map(|&v| (v, out.map(|x| -x)))
                    .collect()
            };
            let along = |from: [f64; 3], to: [f64; 3], t: f64| {
                std::array::from_fn(|k| from[k] + t * (to[k] - from[k]))
            };
            let mut asked: Vec<(usize, [f64; 3])> = (a.verts.par_iter())
                .flat_map_iter(|&v| ask(vertices[v], &[v]))
                .collect();
            asked.par_extend(a.edges.par_iter().flat_map_iter(|&(u, w)| {
                let (p, q) = (vertices[u], vertices[w]);
                let near = !segment_misses_box(&p, &q, b, depth_eps);
                (1..8)
                    .filter(move |_| near)
                    .flat_map(move |s| ask(along(p, q, f64::from(s) / 8.0), &[u, w]))
            }));
            asked.par_extend(a.tris.par_iter().flat_map_iter(|t| {
                let [p, q, r] = t.map(|v| vertices[v]);
                ask(std::array::from_fn(|k| (p[k] + q[k] + r[k]) / 3.0), t)
            }));
            for (v, by) in asked {
                let most = moves.entry(v).or_insert([0.0; 3]);
                if dist(by, [0.0; 3]) > dist(*most, [0.0; 3]) {
                    *most = by;
                }
            }
        }
    }
    moves.into_iter().collect()
}

/// Test `a`'s features against `b`'s closed surface.
///
/// Returns `((max_depth, inside_vertices, crossing_edges, inside_faces),
/// lens_area, vertices)`, the last [`SolidOverlap::vertices`] in no order and
/// with repeats.
fn directional(
    a: &Prepared,
    b: &Prepared,
    vertices: &[[f64; 3]],
    eps: f64,
) -> ((f64, usize, usize, usize), f64, Vec<usize>) {
    // Each pass runs over a's features in parallel (a pair of large touching
    // solids is otherwise one core's work while the rest wait) and collects
    // per-feature results in feature order, then reduces them serially, so
    // the counts, depths and area sum do not depend on thread scheduling.
    let vertex_depths: Vec<Option<(f64, usize)>> = a
        .verts
        .par_iter()
        .map(|&v| {
            if outside_box(&vertices[v], b, eps) {
                None
            } else {
                depth_inside(&b.bvh, &vertices[v], eps)
            }
        })
        .collect();
    let mut max_depth = 0.0f64;
    let mut inside_vert: Vec<usize> = Vec::new();
    let mut involved: Vec<usize> = Vec::new();
    for (&v, d) in a.verts.iter().zip(&vertex_depths) {
        if let Some((d, behind)) = *d {
            max_depth = max_depth.max(d);
            involved.extend(b.tris[behind]);
            inside_vert.push(v);
        }
    }
    let n_inside = inside_vert.len();
    // a.verts is sorted, so inside_vert is too.
    involved.extend(&inside_vert);

    // Shallow overlap can cross without putting any vertex inside (two thin
    // slabs meeting edge-on). `segment_crosses_boundary` finds those, but it
    // also fires on an edge lying in a contact plane, so confirm with sampled
    // depth along the edge -- which also yields a depth for a case the vertex
    // pass reports nothing for.
    let edge_depths: Vec<(f64, Vec<usize>)> = a
        .edges
        .par_iter()
        .map(|&(u, w)| {
            let (p, q) = (vertices[u], vertices[w]);
            if segment_misses_box(&p, &q, b, eps) || !b.bvh.segment_crosses_boundary(&p, &q) {
                return (0.0, Vec::new());
            }
            let mut deepest = 0.0f64;
            let mut involved = vec![u, w];
            for s in 1..8 {
                let t = s as f64 / 8.0;
                let m = [
                    p[0] + (q[0] - p[0]) * t,
                    p[1] + (q[1] - p[1]) * t,
                    p[2] + (q[2] - p[2]) * t,
                ];
                if let Some((d, behind)) = depth_inside(&b.bvh, &m, eps) {
                    deepest = deepest.max(d);
                    involved.extend(b.tris[behind]);
                }
            }
            (deepest, involved)
        })
        .collect();
    let mut n_crossing = 0usize;
    for (d, vertices) in edge_depths {
        if d > 0.0 {
            n_crossing += 1;
            involved.extend(vertices);
            max_depth = max_depth.max(d);
        }
    }

    // Face interiors. Where two solids share cross-sections the intersection
    // curve runs along shared edges, so nothing on the 1-skeleton is ever
    // strictly inside and the two passes above both report nothing; the
    // centroid of a face lying inside the other solid still is. Also credits
    // the lens area, which the vertex pass alone would score as zero.
    let faces: Vec<(Option<(f64, usize)>, f64)> = a
        .tris
        .par_iter()
        .map(|t| {
            let (p0, p1, p2) = (vertices[t[0]], vertices[t[1]], vertices[t[2]]);
            let k = t
                .iter()
                .filter(|v| inside_vert.binary_search(v).is_ok())
                .count();
            let centroid = [
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ];
            let centre_in = if outside_box(&centroid, b, eps) {
                None
            } else {
                depth_inside(&b.bvh, &centroid, eps)
            };
            // A triangle is credited whole when its centre and all corners
            // are inside, and by the fraction of corners inside otherwise --
            // it is then clipped by the intersection curve. A triangle whose
            // corners all sit exactly on the surface but whose interior is
            // inside counts whole: that is the coincident-cross-section case,
            // fully inside despite scoring zero corners.
            let frac = if k == 3 || centre_in.is_some() {
                1.0
            } else {
                k as f64 / 3.0
            };
            let area = if frac > 0.0 {
                tri_area(&p0, &p1, &p2) * frac
            } else {
                0.0
            };
            (centre_in, area)
        })
        .collect();
    let mut lens_area = 0.0f64;
    let mut n_inside_faces = 0usize;
    for (t, (centre_in, area)) in a.tris.iter().zip(faces) {
        if let Some((d, behind)) = centre_in {
            max_depth = max_depth.max(d);
            involved.extend(b.tris[behind]);
            involved.extend(t);
            n_inside_faces += 1;
        }
        lens_area += area;
    }
    (
        (max_depth, n_inside, n_crossing, n_inside_faces),
        lens_area,
        involved,
    )
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Axis-aligned box as a closed triangle mesh, appended to `verts`.
    fn push_box(verts: &mut Vec<[f64; 3]>, lo: [f64; 3], hi: [f64; 3]) -> Vec<[usize; 3]> {
        let o = verts.len();
        for &(x, y, z) in &[
            (lo[0], lo[1], lo[2]),
            (hi[0], lo[1], lo[2]),
            (hi[0], hi[1], lo[2]),
            (lo[0], hi[1], lo[2]),
            (lo[0], lo[1], hi[2]),
            (hi[0], lo[1], hi[2]),
            (hi[0], hi[1], hi[2]),
            (lo[0], hi[1], hi[2]),
        ] {
            verts.push([x, y, z]);
        }
        let f = |a: usize, b: usize, c: usize| [o + a, o + b, o + c];
        vec![
            f(0, 2, 1),
            f(0, 3, 2),
            f(4, 5, 6),
            f(4, 6, 7),
            f(0, 1, 5),
            f(0, 5, 4),
            f(1, 2, 6),
            f(1, 6, 5),
            f(2, 3, 7),
            f(2, 7, 6),
            f(3, 0, 4),
            f(3, 4, 7),
        ]
    }

    fn two_boxes(offset: f64) -> (Vec<[f64; 3]>, Vec<SolidBoundary>) {
        let mut v = Vec::new();
        let a = push_box(&mut v, [0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
        let b = push_box(&mut v, [offset, 0.0, 0.0], [offset + 10.0, 10.0, 10.0]);
        (v, vec![(1, a), (2, b)])
    }

    #[test]
    fn overlapping_boxes_step_back_until_they_do_not_overlap() {
        let (mut v, s) = two_boxes(9.9);
        // Only the second box may move, whichever box's corners are inside the other.
        let moves = step_back(&v, &s, &[(1, 2)], 1e-9, |i| i >= 8);
        assert!(!moves.is_empty());
        for (i, by) in moves {
            assert!(i >= 8);
            assert!((0.1..0.11).contains(&by[0]), "moved by {by:?}");
            assert!(by[1].abs() < 1e-12 && by[2].abs() < 1e-12);
            for k in 0..3 {
                v[i][k] += by[k];
            }
        }
        assert!(find_solid_overlaps(&v, &s, &[], 1e-9).is_empty());
    }

    #[test]
    fn solids_not_asked_about_or_apart_do_not_step_back() {
        let (v, s) = two_boxes(9.9);
        assert!(step_back(&v, &s, &[], 1e-9, |_| true).is_empty());
        assert!(step_back(&v, &s, &[(1, 2)], 1e-9, |_| false).is_empty());
        let (v, s) = two_boxes(10.0);
        assert!(step_back(&v, &s, &[(1, 2)], 1e-9, |_| true).is_empty());
    }

    #[test]
    fn overlapping_boxes_are_found_with_depth() {
        let (v, s) = two_boxes(5.0);
        let out = find_solid_overlaps(&v, &s, &[], 1e-9);
        assert_eq!(out.len(), 1, "expected one overlapping pair, got {out:?}");
        assert_eq!((out[0].solid_a, out[0].solid_b), (1, 2));
        // Deepest interior point of the lens is 5 from the nearest wall in x,
        // but only 5 from the y/z walls too -- the nearest surface bounds it.
        assert!(
            out[0].max_depth > 1.0,
            "depth should reflect a real overlap, got {}",
            out[0].max_depth
        );
        // Deliberately NOT asserting inside_vertices > 0: these two cubes share
        // y/z extents, so every vertex and edge of each lies exactly on the
        // other's surface and only the face interiors are strictly inside. That
        // degeneracy is why the face probe exists, and pinning it here stops
        // anyone "simplifying" the probe away.
        assert_eq!(
            out[0].inside_vertices, 0,
            "coincident cross-sections put no vertex strictly inside"
        );
        assert!(
            out[0].inside_faces > 0,
            "the overlap must be found via face interiors, got {:?}",
            out[0]
        );
    }

    #[test]
    fn touching_boxes_are_not_an_overlap() {
        let (v, s) = two_boxes(10.0);
        assert!(
            find_solid_overlaps(&v, &s, &[], 1e-9).is_empty(),
            "face-to-face contact must not report an overlap"
        );
    }

    #[test]
    fn disjoint_boxes_are_not_an_overlap() {
        let (v, s) = two_boxes(25.0);
        assert!(find_solid_overlaps(&v, &s, &[], 1e-9).is_empty());
    }

    #[test]
    fn full_containment_is_found() {
        // No vertex of the outer box is inside the inner one; only the opposite
        // direction sees it, which is why both are tested.
        let mut v = Vec::new();
        let outer = push_box(&mut v, [0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
        let inner = push_box(&mut v, [3.0, 3.0, 3.0], [7.0, 7.0, 7.0]);
        let out = find_solid_overlaps(&v, &[(1, outer), (2, inner)], &[], 1e-9);
        assert_eq!(out.len(), 1, "containment must be reported");
        assert!(out[0].inside_vertices >= 8, "{:?}", out[0]);
    }

    #[test]
    fn shared_vertices_are_excluded() {
        // Two boxes meeting at x=10 whose contact vertices are declared shared:
        // still not an overlap, and excluding them must not break the surfaces
        // they are tested against.
        let (v, s) = two_boxes(10.0);
        let shared: Vec<usize> = (0..v.len())
            .filter(|&i| (v[i][0] - 10.0).abs() < 1e-12)
            .collect();
        assert!(!shared.is_empty());
        assert!(find_solid_overlaps(&v, &s, &shared, 1e-9).is_empty());
    }

    #[test]
    fn depth_scales_with_the_overlap() {
        let shallow = find_solid_overlaps(&two_boxes(9.5).0, &two_boxes(9.5).1, &[], 1e-9);
        let deep = find_solid_overlaps(&two_boxes(5.0).0, &two_boxes(5.0).1, &[], 1e-9);
        assert_eq!(shallow.len(), 1);
        assert_eq!(deep.len(), 1);
        assert!(
            shallow[0].max_depth < deep[0].max_depth,
            "a 0.5 overlap must read shallower than a 5.0 one: {} vs {}",
            shallow[0].max_depth,
            deep[0].max_depth
        );
        assert!(
            shallow[0].exposure < deep[0].exposure,
            "exposure must scale with the overlap too"
        );
    }

    #[test]
    fn results_are_deterministic() {
        let (v, s) = two_boxes(5.0);
        let a = find_solid_overlaps(&v, &s, &[], 1e-9);
        let b = find_solid_overlaps(&v, &s, &[], 1e-9);
        assert_eq!(a.len(), b.len());
        assert_eq!(a[0].max_depth, b[0].max_depth);
        assert_eq!(a[0].inside_vertices, b[0].inside_vertices);
        assert_eq!(a[0].lens_area, b[0].lens_area);
    }

    #[test]
    fn contact_samples_find_touching_and_near_pairs_only() {
        // Face to face: samples on the shared plane. 0.05 apart within a 0.1
        // tolerance: samples too (the caller decides whether the CAD
        // touches). 5 apart: no pair.
        for (offset, expect) in [(10.0, true), (10.05, true), (15.0, false)] {
            let (v, s) = two_boxes(offset);
            let found = contact_samples(&v, &s, 0.1, 4);
            assert_eq!(!found.is_empty(), expect, "offset {offset}: {found:?}");
            if let Some((_, _, points)) = found.first() {
                assert!(!points.is_empty() && points.len() <= 4);
            }
        }
    }

    #[test]
    fn contact_samples_need_no_points_for_solids_sharing_a_vertex() {
        // The second box reuses the first one's corner at (10, 0, 0), as
        // welding does where two meshes meet: the pair is listed, touching,
        // with no points to check against the CAD.
        let (v, mut s) = two_boxes(10.0);
        let shared = s[0]
            .1
            .iter()
            .flatten()
            .copied()
            .find(|&i| v[i] == [10.0, 0.0, 0.0]);
        let own = s[1]
            .1
            .iter()
            .flatten()
            .copied()
            .find(|&i| v[i] == [10.0, 0.0, 0.0]);
        let (shared, own) = (shared.unwrap(), own.unwrap());
        for tri in s[1].1.iter_mut() {
            for i in tri.iter_mut() {
                if *i == own {
                    *i = shared;
                }
            }
        }
        let found = contact_samples(&v, &s, 0.1, 4);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].2.is_empty(), "{found:?}");
    }

    #[test]
    fn an_overlap_of_hollow_solids_whose_surfaces_stay_apart_is_found() {
        // a: [0,10]^3 with a [2,8]^3 void; b: [1,9]^3 with a [3,7]^3 void,
        // its void listed first. No surface of one comes near the other's,
        // yet the bodies overlap (for 1 < x < 2, say): a's void surface is
        // inside b, although a's outer surface and b's void surface are not.
        let mut v = Vec::new();
        let mut a = push_box(&mut v, [0.0; 3], [10.0; 3]);
        a.extend(push_box(&mut v, [2.0; 3], [8.0; 3]));
        let mut b = push_box(&mut v, [3.0; 3], [7.0; 3]);
        b.extend(push_box(&mut v, [1.0; 3], [9.0; 3]));
        let out = find_solid_overlaps(&v, &[(1, a), (2, b)], &[], 1e-6);
        assert_eq!(out.len(), 1, "{out:?}");
    }

    #[test]
    fn shell_representatives_find_each_connected_piece() {
        let mut v = Vec::new();
        let mut t = push_box(&mut v, [0.0; 3], [10.0; 3]);
        t.extend(push_box(&mut v, [2.0; 3], [8.0; 3]));
        assert_eq!(shell_representatives(&t).len(), 2);
        assert_eq!(shell_representatives(&t[..12]).len(), 1);
    }

    #[test]
    fn single_solid_has_nothing_to_overlap() {
        let mut v = Vec::new();
        let a = push_box(&mut v, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        assert!(find_solid_overlaps(&v, &[(1, a)], &[], 1e-9).is_empty());
    }

    #[test]
    fn overlap_vertices_include_the_pierced_triangle() {
        // One corner of a tetrahedron through a box's top: the corner is the
        // only feature inside, and the box triangle over it has to be named too.
        let mut v = Vec::new();
        let a = push_box(&mut v, [0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
        let o = v.len();
        v.extend([
            [6.0, 3.0, 9.9],
            [5.0, 2.0, 12.0],
            [8.0, 3.0, 12.0],
            [6.0, 5.0, 12.0],
        ]);
        let b = vec![
            [o, o + 2, o + 1],
            [o, o + 3, o + 2],
            [o, o + 1, o + 3],
            [o + 1, o + 2, o + 3],
        ];
        let out = find_solid_overlaps(&v, &[(1, a), (2, b)], &[], 1e-9);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].inside_vertices, 1);
        assert!(out[0].vertices.contains(&o));
        let top = out[0].vertices.iter().filter(|&&i| (4..8).contains(&i));
        assert_eq!(top.count(), 3, "{:?}", out[0].vertices);
    }
}
