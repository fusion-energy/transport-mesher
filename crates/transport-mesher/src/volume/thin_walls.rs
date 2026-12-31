//! How thick a solid is behind each triangle of its surface.
//!
//! A tet whose edges are much longer than the wall it is in is flat, whatever
//! its corners. Shorter edges there are the only way to a better one, so the
//! edges of a thin wall are limited to a multiple of its thickness.

use super::aabb_bvh::TriangleBvh;
use crate::vec3::{cross, dot, sub};
use rayon::prelude::*;

/// Where on a triangle the thickness is taken: its middle, and towards each corner. The largest
/// is its thickness. Where a solid tapers to a sharp edge, the two sides then come out much the
/// same, and the last triangles before the edge are not split without end.
const SAMPLES: [[f64; 3]; 4] = [
    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    [0.8, 0.1, 0.1],
    [0.1, 0.8, 0.1],
    [0.1, 0.1, 0.8],
];

/// The thickness of a solid behind each of the triangles bounding it, straight in from the
/// triangle to the next one. Infinite where there is no telling.
pub(super) fn thicknesses(vertices: &[[f64; 3]], surface: &[[usize; 3]]) -> Vec<f64> {
    let corners: Vec<_> = (surface.iter())
        .map(|t| t.map(|v| vertices[v]).into())
        .collect();
    let bvh = TriangleBvh::new(&corners);
    corners
        .par_iter()
        .map(|&(a, b, c)| {
            let normal = cross(sub(b, a), sub(c, a));
            let twice_area = dot(normal, normal).sqrt();
            if twice_area == 0.0 {
                return f64::INFINITY;
            }
            let normal = normal.map(|x| x / twice_area);
            // Nearer than this is the triangle itself.
            let clear = 1e-6 * twice_area.sqrt();
            SAMPLES
                .iter()
                .map(|w| std::array::from_fn(|k| w[0] * a[k] + w[1] * b[k] + w[2] * c[k]))
                .map(|at| depth(&bvh, at, normal, clear))
                .fold(0.0, f64::max)
        })
        .collect()
}

/// The target edge length of each triangle: the one `wanted` where that is shorter than its own,
/// or, if splitting to those makes more than about `most` triangles of all of them, as many times
/// longer as it takes not to. And whether that was so.
pub(super) fn affordable(
    areas: &[f64],
    own: &[f64],
    wanted: &[f64],
    most: f64,
) -> (Vec<f64>, bool) {
    let at = |stretch: f64| own.iter().zip(wanted).map(move |(o, w)| o.min(w * stretch));
    let count = |stretch: f64| -> f64 {
        (areas.iter().zip(at(stretch)))
            .map(|(area, edge)| (area / (EQUILATERAL * edge * edge)).max(1.0))
            .sum()
    };
    let mut stretch = 1.0;
    while count(stretch) > most.max(count(f64::INFINITY)) {
        stretch *= 1.05;
    }
    (at(stretch).collect(), stretch > 1.0)
}

/// The area of an equilateral triangle with edges of length 1.
const EQUILATERAL: f64 = 0.433;

/// How far it is through the solid from a point on its surface, along the normal there.
fn depth(bvh: &TriangleBvh, at: [f64; 3], normal: [f64; 3], clear: f64) -> f64 {
    // The triangles of a surface shared by two solids are wound for one of them, so the inside is
    // the side with an odd number of triangles ahead.
    [normal, normal.map(|x| -x)]
        .into_iter()
        .find_map(|inward| {
            let ahead = (bvh.ray_distances(&at, &inward).into_iter()).filter(|&d| d > clear);
            let (count, nearest) = ahead.fold((0, f64::INFINITY), |(n, m), d| (n + 1, m.min(d)));
            (count % 2 == 1).then_some(nearest)
        })
        .unwrap_or(f64::INFINITY)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box from the origin.
    fn slab(size: [f64; 3]) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let v = (0..8)
            .map(|i| [i & 1, i >> 1 & 1, i >> 2].map(|x| x as f64))
            .map(|p| std::array::from_fn(|k| p[k] * size[k]))
            .collect();
        let quads = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let t = quads
            .iter()
            .flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
        (v, t.collect())
    }

    #[test]
    fn a_plate_is_as_thick_as_it_is_whichever_way_it_is_wound() {
        let (v, mut t) = slab([10.0, 8.0, 0.25]);
        for _ in 0..2 {
            let h = thicknesses(&v, &t);
            for (k, want) in [0.25, 0.25, 8.0, 8.0, 10.0, 10.0].into_iter().enumerate() {
                assert!((h[2 * k] - want).abs() < 1e-9 && (h[2 * k + 1] - want).abs() < 1e-9);
            }
            t.iter_mut().for_each(|t| t.swap(1, 2));
        }
    }

    #[test]
    fn the_wall_of_a_hollow_box_is_measured_and_not_the_hollow() {
        let (mut v, mut t) = slab([10.0; 3]);
        let (inner, holes) = slab([9.0; 3]);
        v.extend(inner.iter().map(|p| p.map(|x| x + 0.5)));
        t.extend(holes.iter().map(|t| [t[0] + 8, t[2] + 8, t[1] + 8]));
        let h = thicknesses(&v, &t);
        // From the hollow's sides, straight through the wall.
        assert!(h[12..].iter().all(|h| (h - 0.5).abs() < 1e-9), "{h:?}");
    }

    #[test]
    fn edges_are_only_as_short_as_there_are_triangles_for() {
        let (areas, own, wanted) = ([100.0; 4], [10.0; 4], [1.0, 1.0, 20.0, f64::INFINITY]);
        let (free, all) = affordable(&areas, &own, &wanted, 1e6);
        assert_eq!(free, [1.0, 1.0, 10.0, 10.0]);
        let (capped, less) = affordable(&areas, &own, &wanted, 100.0);
        assert!(!all && less);
        assert!(capped[0] > 2.0 && capped[0] < 2.6, "{capped:?}");
        assert_eq!((capped[0], capped[2]), (capped[1], 10.0));
        // Nothing is made longer than its own, however few there may be.
        assert_eq!(affordable(&areas, &own, &wanted, 0.0).0, own);
    }
}
