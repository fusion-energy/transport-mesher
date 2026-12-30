//! A face's loops and grid in its parameter plane.

use std::collections::BTreeSet;

use springrep::geom::Surface;
use springrep::math::Vec3;
use transport_mesher::mesher::EdgeInput;

use super::WELD_REL_TOL;

/// The most grid columns (or rows) a curved face gets, and the samples of its surface each way
/// its spacing is worked out from.
pub(super) const MAX_GRID: usize = 256;
pub(super) const SPACING_SAMPLES: usize = 16;

/// The parameter steps `[du, dv]` of a curved face's grid: the longest each way that keeps every
/// edge of the mesh within the angle (radians) and the deflection of the surface and no longer
/// than `longest`, from the [`bends`] of the surface over the box the face's loops span. A
/// direction the surface does not curve in (along a cylinder) gets no grid lines: its step is the
/// box's extent.
pub(super) fn spacing(
    surface: &Surface,
    wires: &[Vec<EdgeInput>],
    lin: f64,
    ang: f64,
    longest: f64,
) -> [f64; 2] {
    let (lo, hi) = bounds(wires.iter().flatten().flat_map(|e| &e.uv_points));
    let extent = [hi[0] - lo[0], hi[1] - lo[1]];
    if !(extent[0] > 0.0 && extent[1] > 0.0) {
        return [1.0, 1.0];
    }
    let mut step = [f64::INFINITY; 2];
    for bend in bends(surface, lo, hi) {
        for k in 0..2 {
            let curvature = bend.along[k] + bend.twist;
            step[k] = step[k].min(chord(curvature, lin, ang).min(longest) / bend.speed[k]);
        }
    }
    // Each cell of the grid is split into two triangles along a diagonal, which spans both
    // directions: on a surface curved both ways it sags as much as a step each way together, and
    // turns through the angles of both. Steps shorter by √2 hold the diagonal to one step's
    // allowance.
    if step[0] < extent[0] && step[1] < extent[1] {
        step = step.map(|h| h * std::f64::consts::FRAC_1_SQRT_2);
    }
    [0, 1].map(|k| step[k].min(extent[k]).max(extent[k] / MAX_GRID as f64))
}

/// The longest a chord may be across the twist of a surface, anywhere in a box of its parameters:
/// infinite for one that has none.
///
/// The edges of a twisted face can be straight, as those of a ruled one are, and would then have no
/// points between their ends for the grid inside the face to join.
pub(super) fn twist_chord(
    surface: &Surface,
    lo: [f64; 2],
    hi: [f64; 2],
    lin: f64,
    ang: f64,
) -> f64 {
    bends(surface, lo, hi)
        .map(|bend| chord(bend.twist, lin, ang))
        .fold(f64::INFINITY, f64::min)
}

/// Whether a surface can curve between its parameters as well as along them. The others cannot, and
/// what comes out for them is round-off.
pub(super) fn can_twist(surface: &Surface) -> bool {
    matches!(surface, Surface::Nurbs(_) | Surface::Ruled(_))
}

/// The longest chord within the angle and the deflection where the curvature is `k`.
fn chord(k: f64, lin: f64, ang: f64) -> f64 {
    if k > 0.0 {
        (ang / k).min((8.0 * lin / k).sqrt())
    } else {
        f64::INFINITY
    }
}

/// The corners of the box round some points.
pub(super) fn bounds<'a>(points: impl Iterator<Item = &'a [f64; 2]>) -> ([f64; 2], [f64; 2]) {
    points.fold(
        ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]),
        |(lo, hi), p| {
            (
                [lo[0].min(p[0]), lo[1].min(p[1])],
                [hi[0].max(p[0]), hi[1].max(p[1])],
            )
        },
    )
}

/// How a surface bends at a point.
struct Bend {
    /// The length each parameter covers per unit.
    speed: [f64; 2],
    /// The size of the normal curvature along each parameter.
    along: [f64; 2],
    /// The size of the curvature mixed between the two. A hyperbolic paraboloid is straight along
    /// both of its parameters and has this alone. A step `a` one way and `b` the other leave the
    /// surface by at most ((along[0] + twist) a^2 + (along[1] + twist) b^2) / 2.
    twist: f64,
}

/// How a surface bends at a grid of samples over a box of its parameters, leaving out its poles.
fn bends(surface: &Surface, lo: [f64; 2], hi: [f64; 2]) -> impl Iterator<Item = Bend> {
    let n = SPACING_SAMPLES;
    let twists = can_twist(surface);
    let at = move |k: usize, i: usize| lo[k] + (hi[k] - lo[k]) * i as f64 / n as f64;
    (0..=n)
        .flat_map(move |i| (0..=n).map(move |j| (at(0, i), at(1, j))))
        .filter_map(move |(u, v)| {
            let (_, su, sv) = surface.d1(u, v);
            let normal = su.cross(sv);
            let area = normal.norm();
            // At a pole the normal is not the cross product's.
            if area.is_nan() || area <= 0.0 {
                return None;
            }
            let (suu, suv, svv) = surface.d2(u, v);
            let speed = [su.norm(), sv.norm()];
            let form = |dd: Vec3| (normal.dot(dd) / area).abs();
            Some(Bend {
                speed,
                along: [
                    form(suu) / (speed[0] * speed[0]),
                    form(svv) / (speed[1] * speed[1]),
                ],
                twist: if twists {
                    form(suv) / (speed[0] * speed[1])
                } else {
                    0.0
                },
            })
        })
}

/// Start each edge of a loop exactly where the one before it ends.
///
/// The curves of two edges meet at their vertex to within the precision of the CAD, a few
/// millionths of a millimetre. Two points that far apart would be two vertices of the face, with a
/// needle of a triangle between them that no other face has a side for.
pub(super) fn join_ends(wire: &mut [EdgeInput]) {
    let points = || wire.iter().flat_map(|e| &e.uv_points);
    let across = |k: usize| {
        let (lo, hi) = points().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(p[k]), hi.max(p[k]))
        });
        hi - lo
    };
    let near = [0, 1].map(|k| WELD_REL_TOL * across(k));
    for i in 0..wire.len() {
        let last = &wire[(i + wire.len() - 1) % wire.len()];
        let end = if last.reversed {
            last.uv_points.first()
        } else {
            last.uv_points.last()
        };
        let Some(&end) = end else { continue };
        let next = &mut wire[i];
        let start = if next.reversed {
            next.uv_points.last_mut()
        } else {
            next.uv_points.first_mut()
        };
        // Further apart than that they are on either side of a seam.
        if let Some(start) = start
            && (0..2).all(|k| (start[k] - end[k]).abs() <= near[k])
        {
            *start = end;
        }
    }
}

/// Lay each pole of a loop (an edge with no points yet) from the end of the edge before it to the
/// start of the edge after, at unit spacing. A pole with nothing to lay it by is dropped.
pub(super) fn fill_poles(wire: &mut Vec<EdgeInput>) {
    let n = wire.len();
    let start = |e: &EdgeInput| {
        if e.reversed {
            e.uv_points.last()
        } else {
            e.uv_points.first()
        }
        .copied()
    };
    let end = |e: &EdgeInput| {
        if e.reversed {
            e.uv_points.first()
        } else {
            e.uv_points.last()
        }
        .copied()
    };
    for i in 0..n {
        if !wire[i].uv_points.is_empty() {
            continue;
        }
        let laid = |d: usize| !wire[d % n].uv_points.is_empty();
        let a = (1..n)
            .map(|d| i + n - d)
            .find(|&d| laid(d))
            .and_then(|d| end(&wire[d % n]));
        let b = (1..n)
            .map(|d| i + d)
            .find(|&d| laid(d))
            .and_then(|d| start(&wire[d % n]));
        let (Some(a), Some(b)) = (a, b) else {
            continue;
        };
        let length = (b[0] - a[0]).hypot(b[1] - a[1]);
        if length > 1e-9 {
            let m = length.ceil() as usize;
            wire[i].uv_points = (0..=m)
                .map(|k| {
                    let t = k as f64 / m as f64;
                    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
                })
                .collect();
        }
    }
    wire.retain(|e| e.uv_points.len() >= 2);
}

/// The classes of the chords (start, end, class) that cross another between their ends.
pub(super) fn crossing_chords(mut chords: Vec<([f64; 2], [f64; 2], usize)>) -> BTreeSet<usize> {
    let left = |c: &([f64; 2], [f64; 2], usize)| c.0[0].min(c.1[0]);
    chords.sort_by(|a, b| left(a).total_cmp(&left(b)));
    let mut crossed = BTreeSet::new();
    for (i, a) in chords.iter().enumerate() {
        let right = a.0[0].max(a.1[0]);
        let (low, high) = (a.0[1].min(a.1[1]), a.0[1].max(a.1[1]));
        for b in chords[i + 1..].iter().take_while(|b| left(b) <= right) {
            if b.0[1].min(b.1[1]) > high || b.0[1].max(b.1[1]) < low {
                continue;
            }
            let (d, e) = (
                [a.1[0] - a.0[0], a.1[1] - a.0[1]],
                [b.1[0] - b.0[0], b.1[1] - b.0[1]],
            );
            let across = d[0] * e[1] - d[1] * e[0];
            let gap = [b.0[0] - a.0[0], b.0[1] - a.0[1]];
            let on_a = (gap[0] * e[1] - gap[1] * e[0]) / across;
            let on_b = (gap[0] * d[1] - gap[1] * d[0]) / across;
            // Chords that follow one another meet at an end of each, to within round-off.
            let inside = |t: f64| t > 1e-6 && t < 1.0 - 1e-6;
            if inside(on_a) && inside(on_b) {
                crossed.extend([a.2, b.2]);
            }
        }
    }
    crossed
}

/// Put every point of a face's loops that lies on one of its isolines exactly on it.
///
/// An edge along an isoline (a cylinder's rim, a sphere's meridian) comes back from its surface
/// with that parameter off by an ulp or two from point to point. The triangulation, whose
/// predicates are exact, then sees the edge as a row of very slight bends and fans thin
/// triangles along it, which on the curved surface lie over the neighbouring face. Each edge
/// whose points share a parameter to within a billionth of the face's extent, and every loop
/// point that close to it, is given that parameter exactly.
pub(super) fn snap_isolines(wires: &mut [Vec<EdgeInput>]) {
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in wires.iter().flatten().flat_map(|e| &e.uv_points) {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let tolerance = 1e-9 * (hi[0] - lo[0]).max(hi[1] - lo[1]);
    let mut isolines: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    for e in wires.iter().flatten() {
        for (k, values) in isolines.iter_mut().enumerate() {
            let first = e.uv_points[0][k];
            if e.uv_points
                .iter()
                .all(|p| (p[k] - first).abs() <= tolerance)
                && !values.iter().any(|c| (c - first).abs() <= tolerance)
            {
                values.push(first);
            }
        }
    }
    for p in wires
        .iter_mut()
        .flatten()
        .flat_map(|e| e.uv_points.iter_mut())
    {
        for (k, values) in isolines.iter().enumerate() {
            if let Some(&c) = values.iter().find(|c| (*c - p[k]).abs() <= tolerance) {
                p[k] = c;
            }
        }
    }
}

/// The nodes of a unit grid over a face's loops (given in units of its spacing) that lie inside
/// them, at least half a step from every loop so that no triangle along one is a sliver, and the
/// grid's lines. With `staggered`, for a curved face that bounds tets, every other row sits half
/// a step along, so that the triangles come out near equilateral.
pub(super) fn interior_points(
    wires: &[Vec<EdgeInput>],
    staggered: bool,
) -> (Vec<[f64; 2]>, [Vec<f64>; 2]) {
    let mut segments: Vec<([f64; 2], [f64; 2])> = Vec::new();
    for wire in wires {
        let mut polyline: Vec<[f64; 2]> = Vec::new();
        for e in wire {
            let mut points = e.uv_points.clone();
            if e.reversed {
                points.reverse();
            }
            for p in points {
                if polyline.last() != Some(&p) {
                    polyline.push(p);
                }
            }
        }
        let m = polyline.len();
        segments.extend((0..m).map(|k| (polyline[k], polyline[(k + 1) % m])));
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for &(p, _) in &segments {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let nx = (hi[0] - lo[0]).ceil() as usize;
    let ny = (hi[1] - lo[1]).ceil() as usize;
    // No grid line one way: the surface is straight that way, and its loops alone mesh it.
    if segments.is_empty() || nx < 2 || ny < 2 {
        return Default::default();
    }
    let step = [(hi[0] - lo[0]) / nx as f64, (hi[1] - lo[1]) / ny as f64];
    let shift = |j: usize| if staggered && j % 2 == 1 { 0.5 } else { 0.0 };
    let node = |i: usize, j: usize| {
        [
            lo[0] + (i as f64 + shift(j)) * step[0],
            lo[1] + j as f64 * step[1],
        ]
    };
    let line = |k: usize, n: usize| (0..=n).map(|i| lo[k] + i as f64 * step[k]).collect();
    let lines = [line(0, nx), line(1, ny)];
    let clear = 0.5 * step[0].min(step[1]);
    let mut near = vec![false; (nx + 1) * (ny + 1)];
    for &(a, b) in &segments {
        // One more to the left, for the nodes of a shifted row.
        let i0 = ((a[0].min(b[0]) - clear - lo[0]) / step[0] - 1.0)
            .floor()
            .max(0.0) as usize;
        let i1 = (((a[0].max(b[0]) + clear - lo[0]) / step[0]).ceil() as usize).min(nx);
        let j0 = ((a[1].min(b[1]) - clear - lo[1]) / step[1])
            .floor()
            .max(0.0) as usize;
        let j1 = (((a[1].max(b[1]) + clear - lo[1]) / step[1]).ceil() as usize).min(ny);
        for i in i0..=i1 {
            for j in j0..=j1 {
                if distance_to_segment(node(i, j), a, b) < clear {
                    near[i * (ny + 1) + j] = true;
                }
            }
        }
    }
    let mut points = Vec::new();
    for j in 1..ny {
        let v = node(0, j)[1];
        // Where the loops cross this row; a node is inside when an odd number lie left of it.
        let mut crossings: Vec<f64> = segments
            .iter()
            .filter(|(a, b)| (a[1] > v) != (b[1] > v))
            .map(|(a, b)| a[0] + (v - a[1]) / (b[1] - a[1]) * (b[0] - a[0]))
            .collect();
        crossings.sort_by(f64::total_cmp);
        let first = if shift(j) > 0.0 { 0 } else { 1 };
        for i in first..nx {
            let p = node(i, j);
            if crossings.partition_point(|&x| x < p[0]) % 2 == 1 && !near[i * (ny + 1) + j] {
                points.push(p);
            }
        }
    }
    (points, lines)
}

pub(super) fn distance_to_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let length_sq = d[0] * d[0] + d[1] * d[1];
    let t = if length_sq > 0.0 {
        (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / length_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p[0] - a[0] - t * d[0]).hypot(p[1] - a[1] - t * d[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edge(reversed: bool, uv_points: Vec<[f64; 2]>) -> EdgeInput {
        EdgeInput {
            edge_id: 0,
            reversed,
            uv_points,
        }
    }

    #[test]
    fn edges_that_meet_to_within_round_off_share_the_point() {
        let mut wire = vec![
            edge(false, vec![[0.0, 0.0], [100.0, 0.0]]),
            edge(true, vec![[100.0, 50.0], [100.0 + 1e-9, 1e-9]]),
            edge(false, vec![[100.0, 50.0], [1e-9, 1e-9]]),
        ];
        join_ends(&mut wire);
        assert_eq!(wire[1].uv_points[1], [100.0, 0.0]);
        assert_eq!(wire[0].uv_points[0], wire[2].uv_points[1]);
    }

    #[test]
    fn edges_on_either_side_of_a_seam_stay_apart() {
        let mut wire = vec![
            edge(false, vec![[0.0, 0.0], [6.0, 0.0]]),
            edge(false, vec![[0.0, 0.0], [0.0, 5.0]]),
        ];
        join_ends(&mut wire);
        assert_eq!(wire[1].uv_points[0], [0.0, 0.0]);
    }

    #[test]
    fn only_chords_that_cross_between_their_ends_are_found() {
        let square = vec![
            ([0.0, 0.0], [1.0, 0.0], 0),
            ([1.0, 0.0], [1.0, 1.0], 1),
            ([1.0, 1.0], [0.0, 0.0], 2),
        ];
        assert!(crossing_chords(square.clone()).is_empty());
        let mut crossed = square;
        crossed.push(([0.5, -0.5], [0.5, 0.2], 3));
        assert_eq!(crossing_chords(crossed), BTreeSet::from([0, 3]));
    }
}
