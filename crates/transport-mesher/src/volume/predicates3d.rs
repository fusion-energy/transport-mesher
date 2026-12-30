#![allow(clippy::too_many_arguments)]
/// Robust 3D geometric predicates using Shewchuk's exact arithmetic.
use geometry_predicates::{insphere, orient2d, orient3d};

/// Returns positive if the tet (a, b, c, d) is positively oriented
/// (d is above the plane of a, b, c when a, b, c is CCW from d's view).
/// Negative if negatively oriented, zero if coplanar.
pub fn orient_3d(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    // geometry_predicates uses Shewchuk's convention where the sign is
    // opposite to the "positive tet orientation" convention. We negate.
    -orient3d(a, b, c, d)
}

/// Returns positive if e is inside the circumsphere of (a, b, c, d),
/// negative if outside, zero if on the sphere.
/// Assumes (a, b, c, d) are positively oriented (orient_3d > 0).
pub fn in_sphere(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], e: [f64; 3]) -> f64 {
    // With negated orient3d, insphere sign also flips.
    -insphere(a, b, c, d, e)
}

/// [`orient_3d`], with coplanar points given a side by Simulation of Simplicity
/// (Edelsbrunner and Mucke, ACM Trans. Graph. 9, 1990). `ia..id` are the
/// points' vertex indices.
///
/// Every point is imagined moved by amounts too small to alter a non-zero
/// result: along +z, then far less along -y, then far less again along +x, and
/// in each direction the point of lowest index by far the most. The orientation
/// is linear in each of these moves, and the factor of one of them is the
/// cofactor of the coordinate it moves: the 2-D orientation of the other three
/// points seen along that axis. The first factor that is not zero decides, and
/// is returned. As the moves belong to the vertices, every tet that shares some
/// points sees them moved alike.
///
/// Panics if the points lie on one line, or if one is repeated in a way that
/// leaves them on one: all the factors are then zero, and such a tet has no
/// side to give.
pub fn orient_3d_sos(
    a: [f64; 3],
    ia: usize,
    b: [f64; 3],
    ib: usize,
    c: [f64; 3],
    ic: usize,
    d: [f64; 3],
    id: usize,
) -> f64 {
    let exact = orient_3d(a, b, c, d);
    if exact != 0.0 {
        return exact;
    }
    let points = [a, b, c, d];
    let index = [ia, ib, ic, id];
    let mut by_index = [0, 1, 2, 3];
    by_index.sort_by_key(|&row| index[row]);

    // The two axes left when looking along z, y and x.
    [[0, 1], [0, 2], [1, 2]]
        .into_iter()
        .flat_map(|axes| by_index.map(|row| (axes, row)))
        .map(|(axes, row)| {
            let seen = |other: usize| axes.map(|k| points[other][k]);
            let [p, q, r] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]][row].map(seen);
            let factor = orient2d(p, q, r);
            // A cofactor's sign alternates over rows and columns. Moving along
            // -y undoes the columns' part, and `orient_3d` is negated.
            if row % 2 == 0 { -factor } else { factor }
        })
        .find(|&factor| factor != 0.0)
        .unwrap_or_else(|| {
            panic!("orient_3d_sos: vertices {ia}, {ib}, {ic} and {id} are on one line")
        })
}

/// Compute the volume of a tetrahedron (a, b, c, d).
/// Positive if (a, b, c, d) is positively oriented.
pub fn tet_volume(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    orient_3d(a, b, c, d) / 6.0
}

/// Squared distance between two 3D points.
pub fn dist_sq_3d(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    dx * dx + dy * dy + dz * dz
}

/// Cross product of (b-a) x (c-a).
pub fn cross(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ]
}

/// Dot product of two 3D vectors.
pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn orient3d_positive() {
        let a = [0.0, 0.0, 0.0];
        let b = [1.0, 0.0, 0.0];
        let c = [0.0, 1.0, 0.0];
        let d = [0.0, 0.0, 1.0];
        assert!(orient_3d(a, b, c, d) > 0.0);
    }

    #[test]
    fn orient3d_negative() {
        let a = [0.0, 0.0, 0.0];
        let b = [1.0, 0.0, 0.0];
        let c = [0.0, 1.0, 0.0];
        let d = [0.0, 0.0, -1.0];
        assert!(orient_3d(a, b, c, d) < 0.0);
    }

    #[test]
    fn tet_volume_unit() {
        let a = [0.0, 0.0, 0.0];
        let b = [1.0, 0.0, 0.0];
        let c = [0.0, 1.0, 0.0];
        let d = [0.0, 0.0, 1.0];
        let vol = tet_volume(a, b, c, d);
        assert!((vol - 1.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn insphere_inside() {
        let a = [0.0, 0.0, 0.0];
        let b = [4.0, 0.0, 0.0];
        let c = [0.0, 4.0, 0.0];
        let d = [0.0, 0.0, 4.0];
        let e = [1.0, 1.0, 1.0]; // inside circumsphere
        assert!(in_sphere(a, b, c, d, e) > 0.0);
    }

    #[test]
    fn insphere_outside() {
        let a = [0.0, 0.0, 0.0];
        let b = [1.0, 0.0, 0.0];
        let c = [0.0, 1.0, 0.0];
        let d = [0.0, 0.0, 1.0];
        let e = [10.0, 10.0, 10.0]; // far outside
        assert!(in_sphere(a, b, c, d, e) < 0.0);
    }

    // ---- Simulation-of-Simplicity (SoS) tie-break tests ----

    #[test]
    fn orient_3d_sos_coplanar_nonzero_and_parity_flips() {
        // Four coplanar points (z=0 plane) => exact orient_3d == 0.0.
        let p0 = [0.0, 0.0, 0.0];
        let p1 = [1.0, 0.0, 0.0];
        let p2 = [0.0, 1.0, 0.0];
        let p3 = [1.0, 1.0, 0.0];
        assert_eq!(
            orient_3d(p0, p1, p2, p3),
            0.0,
            "coplanar => float orient is 0"
        );

        let s = orient_3d_sos(p0, 0, p1, 1, p2, 2, p3, 3);
        assert!(s != 0.0, "SoS must resolve the coplanar tie to nonzero");

        // A single argument swap is one transposition => parity flips => the
        // SoS sign must invert (anti-symmetry).
        let s_swapped = orient_3d_sos(p1, 1, p0, 0, p2, 2, p3, 3);
        assert!(s_swapped != 0.0);
        assert_eq!(
            s.signum(),
            -s_swapped.signum(),
            "orient_3d_sos must flip sign under a single arg swap (parity)"
        );

        // Two swaps (even parity) => sign restored.
        let s_double = orient_3d_sos(p1, 1, p0, 0, p3, 3, p2, 2);
        assert_eq!(s.signum(), s_double.signum());

        // Determinism: identical call => identical bits.
        assert_eq!(s, orient_3d_sos(p0, 0, p1, 1, p2, 2, p3, 3));
    }

    #[test]
    fn orient_3d_sos_is_the_side_after_the_first_move_that_gives_one() {
        // The definition, applied to every coplanar four of a small lattice:
        // really move one point along one axis, in order of size of the moves,
        // until the exact predicate sees a side.
        let lattice: Vec<[f64; 3]> = (0..18)
            .map(|i| [i % 3, i / 3 % 3, i / 9].map(|x| x as f64))
            .collect();
        let mut signed = 0;
        for n in 0..18usize.pow(4) {
            let id = [n % 18, n / 18 % 18, n / 324 % 18, n / 5832];
            let p = id.map(|i| lattice[i]);
            let distinct = (0..4).all(|i| !id[..i].contains(&id[i]));
            if !distinct || orient_3d(p[0], p[1], p[2], p[3]) != 0.0 {
                continue;
            }
            let mut rows = [0, 1, 2, 3];
            rows.sort_by_key(|&r| id[r]);
            let moved = [(2, 1.0), (1, -1.0), (0, 1.0)]
                .into_iter()
                .flat_map(|step| rows.map(|r| (step, r)))
                .map(|((axis, by), r)| {
                    let mut m = p;
                    m[r][axis] += by;
                    orient_3d(m[0], m[1], m[2], m[3])
                })
                .find(|&s| s != 0.0);
            // None: the four are on one line, which has no side.
            if let Some(side) = moved {
                let s = orient_3d_sos(p[0], id[0], p[1], id[1], p[2], id[2], p[3], id[3]);
                assert_eq!(s.signum(), side.signum(), "vertices {id:?}");
                signed += 1;
            }
        }
        assert!(signed > 10_000, "only {signed} coplanar fours");
    }

    #[test]
    #[should_panic(expected = "on one line")]
    fn orient_3d_sos_refuses_points_on_one_line() {
        let p = |x: f64| [x, 2.0 * x, 3.0 * x];
        orient_3d_sos(p(0.0), 0, p(1.0), 1, p(2.0), 2, p(3.0), 3);
    }

    #[test]
    fn sos_sign_agrees_with_float_on_nondegenerate() {
        // Points clearly above and below the base triangle. SoS must return
        // EXACTLY the float value (it short-circuits when that is nonzero).
        let a = [0.0, 0.0, 0.0];
        let b = [4.0, 0.0, 0.0];
        let c = [0.0, 4.0, 0.0];

        let above = [0.1, 0.1, 1.0];
        let f_ori = orient_3d(a, b, c, above);
        let s_ori = orient_3d_sos(a, 0, b, 1, c, 2, above, 3);
        assert!(f_ori != 0.0);
        assert_eq!(
            f_ori, s_ori,
            "orient_3d_sos must equal orient_3d when nonzero"
        );

        let below = [0.1, 0.1, -1.0];
        let f_ori2 = orient_3d(a, b, c, below);
        let s_ori2 = orient_3d_sos(a, 0, b, 1, c, 2, below, 3);
        assert_eq!(f_ori2.signum(), -f_ori.signum());
        assert_eq!(f_ori2, s_ori2);
    }
}
