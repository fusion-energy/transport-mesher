//! Taking the slivers out of a tet mesh.
//!
//! A sliver is a tet with a dihedral angle near 0 or 180 degrees. Splitting
//! long edges leaves them wherever the surface is coarse against the target
//! edge length, or has long, thin triangles: the sides of a cylinder, the wall
//! of a tube. Each is attacked, worst first, with whichever of these leaves the
//! worst tet it touches better than it was:
//!
//! - **edge removal**: the tets around an edge are replaced by the best
//!   triangulation of the ring of their other corners, joined to both its ends;
//! - **2-3 flip**: two tets sharing a face become three sharing an edge;
//! - **collapse**: a vertex inside the mesh is merged into a neighbour;
//! - **smoothing**: a vertex inside the mesh is moved;
//! - **insertion**: an edge inside the mesh is split at a new vertex, placed as
//!   smoothing would. Alone it takes out the tets with two faces on the
//!   surface, nearly flat across the edge between them: only a vertex behind
//!   that edge divides its angle.
//!
//! The faces bounding the mesh are never touched, nor their vertices, so
//! neither the surface nor the volume changes.

use super::dethash::HashSet;
use super::mesh_improve::{TetMesh, sorted_face, tet_faces};
use crate::vec3::{cross, dot, sub};
use rayon::prelude::*;
use smallvec::SmallVec;

/// Tets are left alone once the sine of every dihedral angle is over this
/// (30 to 150 degrees).
const GOOD: f64 = 0.5;

/// A change has to better the worst tet by this factor (of the squared sine),
/// so that passes end.
const GAIN: f64 = 1.02;

/// Vertices are only inserted for tets with a sine under this (10 degrees),
/// as each makes the mesh larger, and only where that about doubles the angle:
/// in a wall much thinner than the target edge length every tet is flat, and a
/// vertex in it makes more flat tets.
const POOR: f64 = 0.174;
const INSERT_GAIN: f64 = 4.0;

/// Most passes over the mesh. Each works on what the last changed.
const MAX_PASSES: usize = 12;

/// Steps of the search for a vertex's best position.
const STEPS: usize = 12;

/// Edges with more tets around them than this are not removed: the best ring
/// is rarely that large, and its triangulations grow with the cube.
const MAX_RING: usize = 9;

/// The least volume (times six) of a tet a change may make.
const MIN_VOLUME6: f64 = 6e-11;

type P = [f64; 3];

/// The squared sine of the tet's dihedral angle nearest 0 or 180 degrees, or
/// 0 for a tet that is inverted or has no volume.
pub(super) fn quality([a, b, c, d]: [P; 4]) -> f64 {
    let (ab, ac, ad) = (sub(b, a), sub(c, a), sub(d, a));
    let (bc, bd, cd) = (sub(c, b), sub(d, b), sub(d, c));
    // Twice the area of each face, squared; nX is opposite corner X.
    let area = |u, v| {
        let n = cross(u, v);
        dot(n, n)
    };
    let volume6 = dot(ab, cross(ac, ad));
    if volume6 <= MIN_VOLUME6 {
        return 0.0;
    }
    let (na, nb, nc, nd) = (area(bc, bd), area(ac, ad), area(ab, ad), area(ab, ac));
    // The sine of the angle at an edge is 6V |edge| / (2A 2A'), over the two
    // faces on it.
    let least = [
        dot(ab, ab) / (nc * nd),
        dot(ac, ac) / (nb * nd),
        dot(ad, ad) / (nb * nc),
        dot(bc, bc) / (na * nd),
        dot(bd, bd) / (na * nc),
        dot(cd, cd) / (na * nb),
    ]
    .into_iter()
    .fold(f64::INFINITY, f64::min);
    volume6 * volume6 * least
}

/// A change to the mesh: tets to remove, and tets to put in their place.
struct Change {
    old: SmallVec<[usize; 16]>,
    new: SmallVec<[[usize; 4]; 16]>,
    quality: f64,
}

/// What to do about a tet, worked out from the mesh as it is.
enum Plan {
    Replace(Change),
    /// The vertices of the tet tried in turn, of which moving the last to where given helps, if
    /// there is one.
    Move(SmallVec<[usize; 4]>, Option<P>),
    /// Moving the vertices tried does not help, but a new one here does. It is [`NEW`] in the
    /// change.
    Insert(SmallVec<[usize; 4]>, P, Change),
}

/// The vertex a [`Plan::Insert`] adds, until it has a number.
const NEW: usize = usize::MAX;

/// Most tets worked out at a time, on all threads, and the share of a pass that is.
const BATCH: usize = 8192;
const BATCHES: usize = 256;

/// Whether `order` lists the corners of tet `t` with its orientation.
fn even(t: [usize; 4], order: [usize; 4]) -> bool {
    let at = order.map(|v| t.iter().position(|&w| w == v));
    let swaps = (0..4)
        .flat_map(|i| (0..i).map(move |j| (j, i)))
        .filter(|&(j, i)| at[j] > at[i])
        .count();
    swaps % 2 == 0
}

/// Order the corners of every tet for a positive volume. The volume of a flat
/// tet is round-off, whatever its sign, so it is ordered as its neighbours say:
/// that is the way it is in the mesh, and will be once it has a volume.
fn orient(mesh: &mut TetMesh) {
    let mut flat: Vec<(f64, usize)> = Vec::new();
    for t in 0..mesh.tets.len() {
        let volume6 = mesh.orient(mesh.tets[t]);
        if volume6 < 0.0 {
            mesh.tets[t].swap(2, 3);
        }
        if volume6.abs() <= MIN_VOLUME6 {
            flat.push((volume6.abs(), t));
        }
    }
    // Largest first, each following its largest neighbour.
    flat.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut volumes: Vec<f64> = (mesh.tets.iter()).map(|&t| mesh.orient(t).abs()).collect();
    for &(_, t) in &flat {
        let v = mesh.tets[t];
        let neighbour = tet_faces(&v)
            .into_iter()
            .flat_map(|f| {
                mesh.face_tets
                    .get(&f)
                    .into_iter()
                    .flatten()
                    .map(move |&u| (f, u))
            })
            .filter(|&(_, u)| u != t && volumes[u] > 0.0)
            .max_by(|a, b| volumes[a.1].total_cmp(&volumes[b.1]).then(b.cmp(a)));
        if let Some((f, u)) = neighbour {
            // The two are on either side of the face between them.
            let side = |t: [usize; 4]| {
                let apex = t.into_iter().find(|w| !f.contains(w));
                apex.map(|w| even(t, [f[0], f[1], f[2], w]))
            };
            if side(v) == side(mesh.tets[u]) {
                mesh.tets[t].swap(2, 3);
            }
        }
        volumes[t] = volumes[t].max(f64::MIN_POSITIVE);
    }
}

struct Slivers<'a> {
    mesh: &'a mut TetMesh,
    /// Vertices not to move: those on the faces bounding the mesh.
    fixed: Vec<bool>,
    /// Vertices already smoothed in this pass. Again for every sliver on it, one
    /// in the middle of a coarse mesh, with hundreds of tets, takes seconds.
    smoothed: HashSet<usize>,
    /// The surface's triangles, which stay faces of the mesh.
    surface: &'a HashSet<[usize; 3]>,
    /// Edges longer than this are not made, unless they replace a longer one.
    max_edge_sq: f64,
    /// Counts the batches.
    batch: u32,
    /// The last batch each vertex was smoothed in, or a tet on it changed.
    touched: Vec<u32>,
}

/// Better the slivers of `mesh`. `max_edge` is the length mesh improvement
/// splits edges at. Returns how many changes were made.
pub(super) fn remove_slivers(
    mesh: &mut TetMesh,
    surface: &HashSet<[usize; 3]>,
    max_edge: f64,
) -> usize {
    orient(mesh);
    let mut fixed = vec![false; mesh.vertices.len()];
    for (face, tets) in &mesh.face_tets {
        if tets.len() != 2 || surface.contains(face) {
            face.iter().for_each(|&v| fixed[v] = true);
        }
    }
    let mut s = Slivers {
        mesh,
        fixed,
        smoothed: HashSet::default(),
        surface,
        max_edge_sq: max_edge * max_edge,
        batch: 0,
        touched: Vec::new(),
    };
    s.touched = vec![0; s.fixed.len()];
    let good = GOOD * GOOD;
    let mut queue: Vec<usize> = (0..s.mesh.tets.len()).collect();
    let mut changes = 0;
    for pass in 1..=MAX_PASSES {
        let mut bad: Vec<(f64, usize)> = queue
            .par_iter()
            .filter(|&&t| !s.mesh.is_dead[t])
            .map(|&t| (s.tet_quality(t), t))
            .filter(|&(q, _)| q < good)
            .collect();
        bad.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        // Drop the tets taken out so far from the lists of tets on each vertex.
        let dead = &s.mesh.is_dead;
        for on in &mut s.mesh.vert_tets {
            on.retain(|&t| !dead[t]);
        }
        let first = s.mesh.tets.len();
        let mut moved: Vec<usize> = Vec::new();
        let mut made = 0;
        s.smoothed.clear();
        // Each tet's plan holds until another touches the vertices of the tet, as it comes from
        // the tets on them alone. Then it is worked out again, so the mesh is the one that taking
        // the tets one by one makes.
        for batch in bad.chunks((bad.len() / BATCHES).clamp(1, BATCH)) {
            s.batch += 1;
            let work_out = |&(_, t): &(f64, usize)| s.plan(t);
            let plans: Vec<Option<Plan>> = if batch.len() > 1 {
                batch.par_iter().map(work_out).collect()
            } else {
                batch.iter().map(work_out).collect()
            };
            for (&(_, t), mut plan) in batch.iter().zip(plans) {
                if s.mesh.tets[t].iter().any(|&v| s.touched[v] == s.batch) {
                    plan = s.plan(t);
                }
                if let Some(plan) = plan
                    && s.carry_out(t, plan, &mut moved)
                {
                    made += 1;
                }
            }
        }
        changes += made;
        log::info!(
            "    [slivers] pass {pass}: {} of {} bettered",
            made,
            bad.len()
        );
        if made * 200 <= bad.len() {
            break;
        }
        // Next, the tets this pass made or moved, those sharing a vertex with
        // them, and the slivers it left.
        queue = (first..s.mesh.tets.len()).collect();
        queue.extend(&moved);
        let mut near: Vec<usize> = queue
            .iter()
            .filter(|&&t| !s.mesh.is_dead[t])
            .flat_map(|&t| s.mesh.tets[t])
            .collect();
        near.sort_unstable();
        near.dedup();
        queue = near
            .iter()
            .flat_map(|&v| s.mesh.vert_tets[v].iter().copied())
            .collect();
        queue.sort_unstable();
        queue.dedup();
    }
    mesh.compact_and_rebuild();
    changes
}

impl Slivers<'_> {
    fn corners(&self, t: [usize; 4]) -> [P; 4] {
        t.map(|v| self.mesh.vertices[v])
    }

    fn tet_quality(&self, t: usize) -> f64 {
        quality(self.corners(self.mesh.tets[t]))
    }

    fn worst(&self, tets: &[usize]) -> f64 {
        tets.iter()
            .map(|&t| self.tet_quality(t))
            .fold(f64::INFINITY, f64::min)
    }

    fn length_sq(&self, a: usize, b: usize) -> f64 {
        let e = sub(self.mesh.vertices[a], self.mesh.vertices[b]);
        dot(e, e)
    }

    /// The live tets on vertex `v`.
    fn star(&self, v: usize) -> SmallVec<[usize; 32]> {
        self.mesh.vert_tets[v]
            .iter()
            .copied()
            .filter(|&t| !self.mesh.is_dead[t])
            .collect()
    }

    /// The live tets around edge `p`-`q`.
    fn around(&self, p: usize, q: usize) -> SmallVec<[usize; 16]> {
        let on = &self.mesh.vert_tets;
        let (p, q) = if on[p].len() <= on[q].len() {
            (p, q)
        } else {
            (q, p)
        };
        (on[p].iter().copied())
            .filter(|&t| !self.mesh.is_dead[t] && self.mesh.tets[t].contains(&q))
            .collect()
    }

    /// Whether a face lies inside the mesh and may go.
    fn inside(&self, [a, b, c]: [usize; 3]) -> bool {
        let f = sorted_face(a, b, c);
        self.mesh.face_tets.get(&f).is_some_and(|t| t.len() == 2) && !self.surface.contains(&f)
    }

    /// How to better tet `t`: by the best change there is, or else by moving one of its vertices,
    /// or else by adding one. None for a tet that is good, or no longer there.
    fn plan(&self, t: usize) -> Option<Plan> {
        if self.mesh.is_dead[t] {
            return None;
        }
        let q = self.tet_quality(t);
        if q >= GOOD * GOOD {
            return None;
        }
        let v = self.mesh.tets[t];
        // Every change takes `t` out, so one that leaves no tet as bad as this
        // betters the worst it takes out.
        let floor = q * GAIN;
        let mut best: Option<Change> = None;
        let mut consider = |c: Option<Change>| {
            if let Some(c) = c
                && best.as_ref().is_none_or(|b| c.quality > b.quality)
            {
                best = Some(c);
            }
        };
        for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
            consider(self.edge_removal(v[i], v[j], floor));
        }
        for face in tet_faces(&v) {
            consider(self.flip_23(face, floor));
        }
        for (i, j) in (0..4).flat_map(|i| (0..4).map(move |j| (i, j))) {
            if i != j && !self.fixed[v[i]] {
                consider(self.collapse(v[i], v[j], floor));
            }
        }
        if let Some(c) = best {
            return Some(Plan::Replace(c));
        }
        let mut tried = SmallVec::new();
        for v in v {
            if !self.fixed[v] && !self.smoothed.contains(&v) {
                tried.push(v);
                if let Some(at) = self.smooth(v) {
                    return Some(Plan::Move(tried, Some(at)));
                }
            }
        }
        if q < POOR * POOR
            && let Some((at, change)) = self.insert(t)
        {
            return Some(Plan::Insert(tried, at, change));
        }
        Some(Plan::Move(tried, None))
    }

    /// Whether that bettered `t`. Tets moved are added to `moved`.
    fn carry_out(&mut self, t: usize, plan: Plan, moved: &mut Vec<usize>) -> bool {
        let corners = self.mesh.tets[t];
        match plan {
            Plan::Replace(change) => self.apply(change),
            Plan::Move(tried, at) => {
                self.mark_smoothed(&tried);
                let (Some(at), Some(&v)) = (at, tried.last()) else {
                    return false;
                };
                self.put(v, at, moved);
                // Those after it in the tet have it move first.
                for v in corners.into_iter().skip_while(|&w| w != v).skip(1) {
                    if !self.fixed[v] && self.smoothed.insert(v) {
                        self.touched[v] = self.batch;
                        if let Some(at) = self.smooth(v) {
                            self.put(v, at, moved);
                        }
                    }
                }
            }
            Plan::Insert(tried, at, mut change) => {
                self.mark_smoothed(&tried);
                let new = self.mesh.vertices.len();
                self.mesh.push_vertex(at);
                self.fixed.push(false);
                self.touched.push(self.batch);
                for w in change.new.iter_mut().flatten() {
                    if *w == NEW {
                        *w = new;
                    }
                }
                self.apply(change);
                moved.extend(self.star(new));
            }
        }
        true
    }

    fn mark_smoothed(&mut self, vertices: &[usize]) {
        for &v in vertices {
            self.smoothed.insert(v);
            self.touched[v] = self.batch;
        }
    }

    /// Move vertex `v`, adding the tets on it to `moved`.
    fn put(&mut self, v: usize, at: P, moved: &mut Vec<usize>) {
        self.mesh.vertices[v] = at;
        let star = self.star(v);
        for &t in &star {
            for w in self.mesh.tets[t] {
                self.touched[w] = self.batch;
            }
        }
        moved.extend(star);
    }

    fn apply(&mut self, change: Change) {
        for t in change.old {
            for v in self.mesh.tets[t] {
                self.touched[v] = self.batch;
            }
            self.mesh.kill_tet_and_faces(t);
        }
        for t in change.new {
            for v in t {
                self.touched[v] = self.batch;
            }
            self.mesh.push_tet_and_faces(t);
        }
    }

    /// The best way to fill the tets around edge `p`-`q` without it, if all of
    /// it is better than `floor`.
    fn edge_removal(&self, p: usize, q: usize, floor: f64) -> Option<Change> {
        let old = self.around(p, q);
        if !(3..=MAX_RING).contains(&old.len()) {
            return None;
        }
        // The ring of the other corners, in order about the edge: each tet
        // [p, q, a, b], positive, takes a to b.
        let mut steps: SmallVec<[(usize, usize); 16]> = SmallVec::new();
        for &t in &old {
            let mut o = self.mesh.tets[t].into_iter().filter(|&v| v != p && v != q);
            let (a, b) = (o.next()?, o.next()?);
            steps.push(if even(self.mesh.tets[t], [p, q, a, b]) {
                (a, b)
            } else {
                (b, a)
            });
        }
        let mut ring: SmallVec<[usize; 16]> = SmallVec::new();
        let mut at = steps[0].0;
        for _ in 0..steps.len() {
            if ring.contains(&at) || !self.inside([p, q, at]) {
                return None;
            }
            ring.push(at);
            at = steps.iter().find(|s| s.0 == at)?.1;
        }
        if at != ring[0] {
            return None;
        }
        // Klincsek's dynamic programme: best[i][j] is the quality of the best
        // triangulation of ring[i..=j], and cut[i][j] the corner that makes a
        // triangle with i and j in it.
        let n = ring.len();
        let mut best = [[f64::INFINITY; MAX_RING]; MAX_RING];
        let mut cut = [[0; MAX_RING]; MAX_RING];
        let longest = self.length_sq(p, q).max(self.max_edge_sq);
        for span in 2..n {
            for i in 0..n - span {
                let j = i + span;
                best[i][j] = 0.0;
                if span < n - 1 && self.length_sq(ring[i], ring[j]) > longest {
                    continue;
                }
                for k in i + 1..j {
                    let limit = best[i][k].min(best[k][j]);
                    if limit <= best[i][j].max(floor) {
                        continue;
                    }
                    let [up, down] = [
                        [ring[i], ring[k], ring[j], q],
                        [ring[k], ring[i], ring[j], p],
                    ]
                    .map(|t| quality(self.corners(t)));
                    let with = limit.min(up).min(down);
                    if with > best[i][j] {
                        best[i][j] = with;
                        cut[i][j] = k;
                    }
                }
            }
        }
        if best[0][n - 1] <= floor {
            return None;
        }
        let mut new = SmallVec::new();
        let mut spans: SmallVec<[(usize, usize); 16]> = SmallVec::from_slice(&[(0, n - 1)]);
        while let Some((i, j)) = spans.pop() {
            if j - i < 2 {
                continue;
            }
            let k = cut[i][j];
            new.push([ring[i], ring[k], ring[j], q]);
            new.push([ring[k], ring[i], ring[j], p]);
            spans.push((i, k));
            spans.push((k, j));
        }
        Some(Change {
            old,
            new,
            quality: best[0][n - 1],
        })
    }

    /// The three tets that would replace the two on `face`, if all are better
    /// than `floor`.
    fn flip_23(&self, face: [usize; 3], floor: f64) -> Option<Change> {
        if !self.inside(face) {
            return None;
        }
        let old: SmallVec<[usize; 16]> = SmallVec::from_slice(&self.mesh.face_tets[&face]);
        let apex = |t: usize| self.mesh.tets[t].into_iter().find(|v| !face.contains(v));
        let (mut p, mut q) = (apex(old[0])?, apex(old[1])?);
        let [a, b, c] = face;
        if !even(self.mesh.tets[old[1]], [a, b, c, q]) {
            std::mem::swap(&mut p, &mut q);
        }
        if self.length_sq(p, q) > self.max_edge_sq {
            return None;
        }
        let new = [[p, q, a, b], [p, q, b, c], [p, q, c, a]];
        let quality = new
            .iter()
            .map(|&t| quality(self.corners(t)))
            .fold(f64::INFINITY, f64::min);
        (quality > floor).then(|| Change {
            old,
            new: SmallVec::from_slice(&new),
            quality,
        })
    }

    /// Merge vertex `v`, inside the mesh, into its neighbour `u`, if that
    /// leaves every tet on `v` better than `floor`.
    fn collapse(&self, v: usize, u: usize, floor: f64) -> Option<Change> {
        let star = self.star(v);
        let mut new = SmallVec::new();
        let mut least = f64::INFINITY;
        for &t in &star {
            let t = self.mesh.tets[t];
            if t.contains(&u) {
                continue;
            }
            let t = t.map(|w| if w == v { u } else { w });
            least = least.min(quality(self.corners(t)));
            if least <= floor
                || t.iter()
                    .any(|&w| w != u && self.length_sq(u, w) > self.max_edge_sq)
            {
                return None;
            }
            new.push(t);
        }
        Some(Change {
            old: SmallVec::from_slice(&star),
            new,
            quality: least,
        })
    }

    /// Where to split an edge of tet `t` inside the mesh, and the change that is, if there is
    /// one that betters the worst tet around the edge.
    fn insert(&self, t: usize) -> Option<(P, Change)> {
        let v = self.mesh.tets[t];
        let mut best: Option<(f64, P, Change)> = None;
        for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
            let (p, q) = (v[i], v[j]);
            let old = self.around(p, q);
            let inside = old.iter().all(|&t| {
                self.mesh.tets[t]
                    .into_iter()
                    .all(|w| w == p || w == q || self.inside([p, q, w]))
            });
            if !inside {
                continue;
            }
            // Each tet, with p and then q giving way to the new vertex.
            let new: SmallVec<[[usize; 4]; 16]> = old
                .iter()
                .flat_map(|&t| {
                    let t = self.mesh.tets[t];
                    [p, q].map(|gone| t.map(|w| if w == gone { NEW } else { w }))
                })
                .collect();
            let others: Vec<[P; 3]> = new.iter().map(|&t| self.others(t, NEW)).collect();
            let (a, b) = (self.mesh.vertices[p], self.mesh.vertices[q]);
            let middle = [0, 1, 2].map(|k| 0.5 * (a[k] + b[k]));
            let (at, quality) = best_position(&others, middle, self.max_edge_sq);
            if quality > self.worst(&old) * INSERT_GAIN
                && best.as_ref().is_none_or(|b| quality > b.0)
            {
                best = Some((quality, at, Change { old, new, quality }));
            }
        }
        best.map(|(_, at, change)| (at, change))
    }

    /// Corners of the positive tet `t` other than `v`, ordered so that `v`
    /// then they are a positive tet.
    fn others(&self, t: [usize; 4], v: usize) -> [P; 3] {
        let [a, b, c, d] = t;
        let o = if v == a {
            [b, c, d]
        } else if v == b {
            [a, d, c]
        } else if v == c {
            [a, b, d]
        } else {
            [a, c, b]
        };
        o.map(|w| self.mesh.vertices[w])
    }

    /// Where to move vertex `v`, inside the mesh, if that betters the worst tet on it.
    fn smooth(&self, v: usize) -> Option<P> {
        let star = self.star(v);
        let others: Vec<[P; 3]> = star
            .iter()
            .map(|&t| self.others(self.mesh.tets[t], v))
            .collect();
        let (at, quality) = best_position(&others, self.mesh.vertices[v], self.max_edge_sq);
        (quality > self.worst(&star) * GAIN).then_some(at)
    }
}

/// Where a vertex near `start` makes the worst of its tets best, `others` being
/// the other corners of each, and the quality of that one: a search along
/// lines, its step halved as it stops helping. The vertex goes no further than
/// `max_edge_sq` allows from a corner, or than it was from the furthest.
fn best_position(others: &[[P; 3]], start: P, max_edge_sq: f64) -> (P, f64) {
    let distance_sq = |p: P, x: P| dot(sub(p, x), sub(p, x));
    let mut centre = [0.0; 3];
    let mut reach: f64 = 0.0;
    for &p in others.iter().flatten() {
        (0..3).for_each(|k| centre[k] += p[k] / (3 * others.len()) as f64);
        reach = reach.max(distance_sq(p, start));
    }
    let longest = reach.max(max_edge_sq);
    // The worst quality with the vertex at x, given up on once under `floor`.
    // The tet that ruled out one position goes first for the next, as it
    // mostly rules that out too.
    let mut others: SmallVec<[[P; 3]; 32]> = SmallVec::from_slice(others);
    let mut worst = |x: P, floor: f64| {
        let mut least = f64::INFINITY;
        for i in 0..others.len() {
            let [a, b, c] = others[i];
            let far = [a, b, c].iter().any(|&p| distance_sq(p, x) > longest);
            least = least.min(if far { 0.0 } else { quality([x, a, b, c]) });
            if least <= floor {
                others.swap(0, i);
                break;
            }
        }
        least
    };
    let r = 1.0 / 3f64.sqrt();
    let lines = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [r, r, r],
        [r, r, -r],
        [r, -r, r],
        [-r, r, r],
    ];
    let (mut at, mut q) = (start, worst(start, 0.0));
    let mut step = 0.25 * reach.sqrt();
    for _ in 0..STEPS {
        let mut best = None;
        let to_centre = sub(centre, at);
        let far = dot(to_centre, to_centre).sqrt().max(step);
        let towards = to_centre.map(|x| x / far);
        let ways = lines.iter().flat_map(|&d| [d, d.map(|x| -x)]);
        for d in std::iter::once(towards).chain(ways) {
            let x = [0, 1, 2].map(|k| at[k] + step * d[k]);
            let floor = best.map_or(q * GAIN, |(b, _)| b);
            let with = worst(x, floor);
            if with > floor {
                best = Some((with, x));
            }
        }
        match best {
            Some(b) => (q, at) = b,
            None => step *= 0.5,
        }
    }
    (at, q)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square pyramid whose base the surface cuts along one diagonal and its
    /// two tets along the other, with a flat tet between. Round-off can turn
    /// that one over, and a vertex inside gives it a volume all the same.
    #[test]
    fn a_flat_tet_on_the_surface_is_given_a_volume() {
        for bump in [-1e-17, 0.0, 1e-17] {
            let vertices = vec![
                [0.0, 0.0, bump],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.5, 0.5, 1.0],
            ];
            let tets = vec![[0, 1, 2, 3], [0, 1, 3, 4], [1, 2, 3, 4]];
            let mut mesh = TetMesh::new(vertices, tets, 5);
            let surface: HashSet<[usize; 3]> = [[0, 1, 2], [0, 2, 3]].into_iter().collect();
            remove_slivers(&mut mesh, &surface, 2.0);
            let six: f64 = mesh.tets.iter().map(|&t| mesh.orient(t)).sum();
            assert!((six - 2.0).abs() < 1e-12, "{six}");
            for &t in &mesh.tets {
                let q = quality(t.map(|v| mesh.vertices[v]));
                assert!(q > POOR * POOR, "{bump}: {t:?} has {q}");
            }
            for face in &surface {
                assert_eq!(mesh.face_tets[face].len(), 1, "{bump}: {face:?}");
            }
        }
    }
}
