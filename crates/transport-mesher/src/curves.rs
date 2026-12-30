//! Sampling a curve so that its chords keep to a tolerance and an angle.
//!
//! Faces that share an edge stay conformal because it is sampled once, for all
//! of them.

use crate::vec3::{cross, dist, dot, norm};
/// The parameters to sample a curve at, from its value and first two
/// derivatives at a parameter, so that every chord stays within `tolerance` of
/// the curve and the curve turns by no more than `angular_tolerance` radians
/// along it.
///
/// `breaks` holds the ends of the range and, in order between them, every
/// parameter where the curve's derivatives may jump (a spline's knots). Any
/// curve that can be evaluated can be sampled this way, whatever kernel it
/// comes from.
///
/// The points share the curve's bending evenly. A chord may span a length of
/// `angular_tolerance / k` and of `sqrt(8 * tolerance / k)` where the curvature
/// is `k`, so the reciprocal of the shorter, integrated along the curve, is how
/// many chords it needs, and the points go where that integral passes equal
/// steps. Each chord is then checked, and halved while it breaks a tolerance.
/// A corner always gets a point.
pub fn sample_curve(
    derivatives: impl Fn(f64) -> [[f64; 3]; 3],
    breaks: &[f64],
    tolerance: f64,
    angular_tolerance: f64,
) -> Vec<f64> {
    /// Cells the integral takes between two breaks, and at least over a piece.
    const CELLS_PER_SPAN: usize = 4;
    const MIN_CELLS: usize = 64;
    /// How often a chord may be halved.
    const MAX_HALVINGS: u32 = 16;
    /// A closed curve needs a triangle to enclose anything.
    const MIN_CLOSED: usize = 3;

    let (Some(&first), Some(&last)) = (breaks.first(), breaks.last()) else {
        return Vec::new();
    };
    let margin = 1e-9 * (last - first);
    let mut spans = vec![first];
    for &b in &breaks[1..] {
        if b > spans[spans.len() - 1] + margin && b < last - margin {
            spans.push(b);
        }
    }
    spans.push(last);

    let turn = |a: f64, b: f64| angle3(derivatives(a)[1], derivatives(b)[1]);
    let mut corners = vec![0];
    corners.extend(
        (1..spans.len() - 1)
            .filter(|&i| turn(spans[i] - margin, spans[i] + margin) > angular_tolerance),
    );
    corners.push(spans.len() - 1);

    let mut params = vec![first];
    for piece in corners.windows(2) {
        let spans = &spans[piece[0]..=piece[1]];
        let cells = CELLS_PER_SPAN.max(MIN_CELLS.div_ceil(spans.len() - 1));
        let mut at = vec![spans[0]];
        let mut needed = vec![0.0];
        for span in spans.windows(2) {
            let width = (span[1] - span[0]) / cells as f64;
            for c in 0..cells {
                let [_, d1, d2] = derivatives(span[0] + (c as f64 + 0.5) * width);
                let speed = norm(d1);
                let curvature = norm(cross(d1, d2)) / speed.powi(3);
                let length = speed * width;
                // A cusp turns by half a turn at most, however sharp.
                let by_angle = (curvature * length).min(std::f64::consts::PI) / angular_tolerance;
                let by_deflection = (curvature / (8.0 * tolerance)).sqrt() * length;
                let chords = Some(by_angle.max(by_deflection))
                    .filter(|n| n.is_finite())
                    .unwrap_or(0.0);
                at.push(span[0] + (c as f64 + 1.0) * width);
                needed.push(needed[needed.len() - 1] + chords);
            }
        }
        let (start, end) = (spans[0], spans[spans.len() - 1]);
        let ends = [derivatives(start)[0], derivatives(end)[0]];
        let middle = derivatives(0.5 * (start + end))[0];
        let closed = dist(ends[0], ends[1]) <= 1e-9 * dist(ends[0], middle);
        let total = needed[needed.len() - 1];
        let n = ((total - 1e-6).ceil().max(1.0) as usize).max(if closed { MIN_CLOSED } else { 1 });
        let mut points = vec![start];
        for i in 1..n {
            let share = i as f64 / n as f64;
            points.push(if total > 0.0 {
                let want = share * total;
                let k = needed
                    .partition_point(|&x| x < want)
                    .clamp(1, needed.len() - 1);
                let within = (want - needed[k - 1]) / (needed[k] - needed[k - 1]);
                at[k - 1] + within * (at[k] - at[k - 1])
            } else {
                start + share * (end - start)
            });
        }
        points.push(end);

        for chord in points.windows(2) {
            let mut stack = vec![(chord[0], chord[1], 0)];
            while let Some((a, b, halvings)) = stack.pop() {
                let (pa, pb) = (derivatives(a)[0], derivatives(b)[0]);
                let strays = [0.25, 0.5, 0.75].iter().any(|s| {
                    let p = derivatives(a + s * (b - a))[0];
                    segment_distance3(p, pa, pb) > tolerance * (1.0 + 1e-6)
                });
                // Just inside its ends, where a corner's other side does not count.
                let inset = 1e-6 * (b - a);
                let m = 0.5 * (a + b);
                let turned = turn(a + inset, m) + turn(m, b - inset);
                let bends = dist(pa, pb) > tolerance && turned > angular_tolerance * (1.0 + 1e-2);
                if (strays || bends) && halvings < MAX_HALVINGS && m > a && m < b {
                    stack.push((m, b, halvings + 1));
                    stack.push((a, m, halvings + 1));
                } else {
                    params.push(b);
                }
            }
        }
    }
    params
}

/// The angle between two vectors, 0 when either has no length.
fn angle3(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm(cross(a, b)).atan2(dot(a, b))
}

fn segment_distance3(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let length_sq = dot(ab, ab);
    let t = if length_sq > 0.0 {
        (dot(ap, ab) / length_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    dist(p, [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]])
}

#[cfg(test)]
mod tests {
    use super::*;

    // A high-pole doubly-periodic seam curve (an imported plasma wall) drove
    // discretize_curve3 to subdivide forever because the tolerance test could
    // never be met. These two tests reproduce the two failure modes on a curve
    // that never satisfies the tolerance; both must return a BOUNDED number of
    // points (an unbounded run would emit ~(t1-t0)/1e-9 points and hang the test
    // process rather than fail an assert, so returning at all proves termination
    // and the bound proves it does not blow up).

    /// `[value, first, second]` derivatives of an ellipse, a circle when `a == b`.
    fn ellipse(a: f64, b: f64) -> impl Fn(f64) -> [[f64; 3]; 3] {
        move |t| {
            let (s, c) = t.sin_cos();
            [
                [a * c, b * s, 0.0],
                [-a * s, b * c, 0.0],
                [-a * c, -b * s, 0.0],
            ]
        }
    }

    #[test]
    fn a_line_is_sampled_at_its_ends() {
        let line = |t: f64| [[t, 2.0 * t, 0.0], [1.0, 2.0, 0.0], [0.0; 3]];
        assert_eq!(sample_curve(line, &[0.0, 1.0, 5.0], 0.1, 0.2), [0.0, 5.0]);
    }

    #[test]
    fn a_circle_is_sampled_evenly_with_as_few_points_as_its_tolerances_allow() {
        let full = std::f64::consts::TAU;
        // The angle binds, then the deflection: a chord of the angle s strays by s^2 r / 8.
        for (tolerance, angle, step) in [(1.0, 0.2, 0.2_f64), (1e-3, 1.0, (8e-3_f64 / 10.0).sqrt())]
        {
            let params = sample_curve(ellipse(10.0, 10.0), &[0.0, full], tolerance, angle);
            assert_eq!(params.len() - 1, (full / step).ceil() as usize);
            let first = params[1];
            assert!(
                params
                    .windows(2)
                    .all(|w| (w[1] - w[0] - first).abs() < 1e-9)
            );
        }
        assert_eq!(
            sample_curve(ellipse(1.0, 1.0), &[0.0, full], 50.0, 10.0).len(),
            4
        );
    }

    #[test]
    fn every_chord_of_an_ellipse_is_within_both_tolerances() {
        let e = ellipse(10.0, 1.0);
        let (tolerance, angle) = (0.01, 0.3);
        let params = sample_curve(&e, &[0.0, std::f64::consts::TAU], tolerance, angle);
        for w in params.windows(2) {
            let at = |s: f64| e(w[0] + s * (w[1] - w[0]));
            let stray = (1..20)
                .map(|i| segment_distance3(at(i as f64 / 20.0)[0], at(0.0)[0], at(1.0)[0]))
                .fold(0.0, f64::max);
            assert!(stray <= 1.05 * tolerance, "{stray}");
            assert!(angle3(at(0.0)[1], at(1.0)[1]) <= 1.02 * angle);
        }
    }

    #[test]
    fn a_corner_gets_a_point_and_a_smooth_knot_does_not() {
        // Along x to 1, then up y: a knot at 0.5 on the straight and one at the corner.
        let path = |t: f64| {
            if t < 1.0 {
                [[t, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0; 3]]
            } else {
                [[1.0, t - 1.0, 0.0], [0.0, 1.0, 0.0], [0.0; 3]]
            }
        };
        assert_eq!(
            sample_curve(path, &[0.0, 0.5, 1.0, 2.0], 0.1, 0.2),
            [0.0, 1.0, 2.0]
        );
    }
}
