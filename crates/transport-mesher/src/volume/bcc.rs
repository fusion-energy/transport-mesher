/// BCC (body-centered cubic) lattice point generation for volume interiors.
use super::aabb_bvh::TriangleBvh;
use super::dethash::HashMap;
use super::predicates3d::{cross, dist_sq_3d, dot};
use crate::stopwatch::Stopwatch;
use rayon::prelude::*;

/// Generate BCC lattice points inside a closed surface mesh.
///
/// The BCC lattice places points at:
/// - Corner positions: (i*h, j*h, k*h)
/// - Body-center positions: ((i+0.5)*h, (j+0.5)*h, (k+0.5)*h)
///
/// where h = target_edge_length * sqrt(3)/2 (BCC cell size that produces
/// edges of approximately target_edge_length in the Delaunay tet mesh).
///
/// Points are filtered to keep only those strictly inside the boundary and
/// at least `clearance` times `target_edge_length` from it, and join up with the
/// surface through [`graded`] points where it is much finer than they are.
/// Uses a BVH for O(log n) inside/outside tests and nearest-point queries.
pub fn generate_bcc_interior_points(
    boundary_vertices: &[[f64; 3]],
    boundary_triangles: &[[usize; 3]],
    target_edge_length: f64,
    clearance: f64,
) -> Vec<[f64; 3]> {
    let h = target_edge_length * 2.0 / 3.0_f64.sqrt();
    let (min_bb, max_bb) = bounding_box(boundary_vertices);

    // Build BVH for fast inside/outside tests and nearest-surface queries
    let tri_data: Vec<([f64; 3], [f64; 3], [f64; 3])> = boundary_triangles
        .iter()
        .map(|tri| {
            (
                boundary_vertices[tri[0]],
                boundary_vertices[tri[1]],
                boundary_vertices[tri[2]],
            )
        })
        .collect();
    let bvh = TriangleBvh::new(&tri_data);
    drop(tri_data);

    let margin = target_edge_length * 0.5;
    let margin_sq = (clearance * target_edge_length).powi(2);

    // Build a coarse occupancy grid to skip BCC candidates outside the solid.
    // For thin geometries (e.g., toroidal coils), this can reject 90%+ of
    // candidates before any BVH query, turning 9M candidates into <1M.
    let voxel_size = h * 4.0; // coarse grid, 4x BCC cell size
    let nx = ((max_bb[0] - min_bb[0]) / voxel_size).ceil() as usize + 1;
    let ny = ((max_bb[1] - min_bb[1]) / voxel_size).ceil() as usize + 1;
    let nz = ((max_bb[2] - min_bb[2]) / voxel_size).ceil() as usize + 1;
    let mut occupied = vec![false; nx * ny * nz];

    // Mark voxels that contain or are near boundary triangles
    for tri in boundary_triangles {
        let verts = [
            boundary_vertices[tri[0]],
            boundary_vertices[tri[1]],
            boundary_vertices[tri[2]],
        ];
        // Find AABB of triangle and mark all overlapping voxels
        let mut tri_min = verts[0];
        let mut tri_max = verts[0];
        for v in &verts[1..] {
            for i in 0..3 {
                tri_min[i] = tri_min[i].min(v[i]);
                tri_max[i] = tri_max[i].max(v[i]);
            }
        }
        // Dilate by margin + voxel_size to ensure we don't miss interior points near boundaries
        let dilate = margin + voxel_size;
        let ix0 = ((tri_min[0] - dilate - min_bb[0]) / voxel_size)
            .floor()
            .max(0.0) as usize;
        let iy0 = ((tri_min[1] - dilate - min_bb[1]) / voxel_size)
            .floor()
            .max(0.0) as usize;
        let iz0 = ((tri_min[2] - dilate - min_bb[2]) / voxel_size)
            .floor()
            .max(0.0) as usize;
        let ix1 = ((tri_max[0] + dilate - min_bb[0]) / voxel_size).ceil() as usize;
        let iy1 = ((tri_max[1] + dilate - min_bb[1]) / voxel_size).ceil() as usize;
        let iz1 = ((tri_max[2] + dilate - min_bb[2]) / voxel_size).ceil() as usize;
        for ix in ix0..=ix1.min(nx - 1) {
            for iy in iy0..=iy1.min(ny - 1) {
                for iz in iz0..=iz1.min(nz - 1) {
                    occupied[ix * ny * nz + iy * nz + iz] = true;
                }
            }
        }
    }

    // The surface does not reach the others, so each is wholly inside or outside.
    occupied
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, occupied)| {
            if !*occupied {
                let cell = [i / (ny * nz), i / nz % ny, i % nz];
                let centre = [0, 1, 2].map(|k| min_bb[k] + (cell[k] as f64 + 0.5) * voxel_size);
                *occupied = bvh.is_point_inside(&centre);
            }
        });

    let is_occupied = |p: &[f64; 3]| -> bool {
        let ix = ((p[0] - min_bb[0]) / voxel_size) as usize;
        let iy = ((p[1] - min_bb[1]) / voxel_size) as usize;
        let iz = ((p[2] - min_bb[2]) / voxel_size) as usize;
        if ix >= nx || iy >= ny || iz >= nz {
            return false;
        }
        occupied[ix * ny * nz + iy * nz + iz]
    };

    // Collect BCC candidate points, pre-filtered by occupancy grid
    let mut candidates = Vec::new();

    // Generate corner lattice points
    let mut x = min_bb[0] + margin;
    while x <= max_bb[0] - margin {
        let mut y = min_bb[1] + margin;
        while y <= max_bb[1] - margin {
            let mut z = min_bb[2] + margin;
            while z <= max_bb[2] - margin {
                let p = [x, y, z];
                if is_occupied(&p) {
                    candidates.push(p);
                }
                z += h;
            }
            y += h;
        }
        x += h;
    }

    // Generate body-center lattice points (offset by half cell in each direction)
    let half = h * 0.5;
    let mut x = min_bb[0] + margin + half;
    while x <= max_bb[0] - margin {
        let mut y = min_bb[1] + margin + half;
        while y <= max_bb[1] - margin {
            let mut z = min_bb[2] + margin + half;
            while z <= max_bb[2] - margin {
                let p = [x, y, z];
                if is_occupied(&p) {
                    candidates.push(p);
                }
                z += h;
            }
            y += h;
        }
        x += h;
    }

    // Filter candidates: must be inside boundary and far enough from surface.
    // Use BVH nearest_point_on_surface (O(log n)) instead of O(n) vertex scan.
    // Parallelize with rayon for large candidate sets.
    log::info!(
        "    [bcc] {} candidates, {} boundary tris, filtering...",
        candidates.len(),
        boundary_triangles.len()
    );
    let t_filter = Stopwatch::start();
    let is_interior = |p: &[f64; 3]| {
        if !bvh.is_point_inside(p) {
            return false;
        }
        let nearest = bvh.nearest_point_on_surface(p);
        let dx = p[0] - nearest[0];
        let dy = p[1] - nearest[1];
        let dz = p[2] - nearest[2];
        dx * dx + dy * dy + dz * dz > margin_sq
    };
    retain_candidates(&mut candidates, is_interior);
    let mut points = graded(
        boundary_vertices,
        boundary_triangles,
        target_edge_length,
        &bvh,
        candidates,
    );

    log::info!(
        "    [bcc] filtered to {} interior points in {:.1}s",
        points.len(),
        t_filter.seconds()
    );

    // Filtering is complete. Release its large scratch allocations before
    // Hilbert sorting allocates one keyed entry per retained point.
    drop(bvh);
    drop(occupied);
    // Thin/skewed solids can reject almost every candidate. Do not keep
    // candidate-sized storage through sorting and the caller's point merge.
    super::point_storage::trim_spare_capacity(&mut points);

    // Sort points along a Hilbert-like space-filling curve for better
    // spatial locality during Delaunay insertion (reduces cavity search time).
    hilbert_sort_3d(&mut points, &min_bb, &max_bb);

    points
}

/// The surface is fine, against the tets behind it, where its edges are shorter
/// than this share of the target edge length.
const FINE: f64 = 0.4;
/// How far below its surface, or the layer before, a layer of [`graded`] points
/// is, in edge lengths of the layer.
const LAYER_DEPTH: f64 = 0.8;
/// How much longer the edges of each layer are than those of the one before.
const LAYER_GROWTH: f64 = 2.0;
/// How close two points may be, in the mean of their edge lengths.
const APART: f64 = 0.75;
/// How much of its depth a point must be clear of the surface by. A point that
/// is not has reached another wall.
const CLEAR: f64 = 0.7;

/// `lattice` with layers of points behind the parts of the surface meshed much
/// finer than the target edge length, where it bends tightly for the size of
/// the tets. Each layer is coarser than the one before, until the lattice is as
/// fine: tets that ran from small triangles straight to the lattice would be
/// long and thin.
fn graded(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    target: f64,
    bvh: &TriangleBvh,
    lattice: Vec<[f64; 3]>,
) -> Vec<[f64; 3]> {
    let distance = |a: [f64; 3], b: [f64; 3]| dist_sq_3d(a, b).sqrt();

    // Each vertex's edges, added up and counted, and its normal.
    let mut edges = vec![(0.0, 0.0); vertices.len()];
    let mut normals = vec![[0.0; 3]; vertices.len()];
    for t in triangles {
        let [a, b, c] = t.map(|v| vertices[v]);
        let n = cross(a, b, c);
        for k in 0..3 {
            let (u, v) = (t[k], t[(k + 1) % 3]);
            let length = distance(vertices[u], vertices[v]);
            for w in [u, v] {
                edges[w].0 += length;
                edges[w].1 += 1.0;
            }
            (0..3).for_each(|d| normals[u][d] += n[d]);
        }
    }

    // The layers behind each vertex, as points with their edge lengths.
    let layers = |v: usize| {
        let mut out = Vec::new();
        let n = normals[v];
        let size = dot(n, n).sqrt();
        let first = edges[v].0 / f64::max(edges[v].1, 1.0);
        if size == 0.0 || first == 0.0 || first >= FINE * target {
            return out;
        }
        // The triangles may be wound either way.
        for sign in [1.0, -1.0] {
            let (mut length, mut depth) = (first, 0.0);
            while length < target {
                depth += LAYER_DEPTH * length;
                let p = [0, 1, 2].map(|d| vertices[v][d] + sign * depth * n[d] / size);
                if !bvh.is_point_inside(&p)
                    || distance(bvh.nearest_point_on_surface(&p), p) < CLEAR * depth.min(length)
                {
                    break;
                }
                out.push((length, p));
                length *= LAYER_GROWTH;
            }
        }
        out
    };
    let mut points: Vec<(f64, [f64; 3])> = (0..vertices.len())
        .into_par_iter()
        .flat_map_iter(layers)
        .collect();
    if points.is_empty() {
        return lattice;
    }

    // The finest first, each kept if it is not too close to one that was.
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    points.extend(lattice.into_iter().map(|p| (target, p)));
    let mut cells: HashMap<[i64; 3], Vec<(f64, [f64; 3])>> = HashMap::default();
    let mut kept = Vec::new();
    for (length, p) in points {
        let [x, y, z] = p.map(|x| (x / target).floor() as i64);
        let near =
            (-1..=1).flat_map(|i| (-1..=1).flat_map(move |j| (-1..=1).map(move |k| (i, j, k))));
        let close = near
            .filter_map(|(i, j, k)| cells.get(&[x + i, y + j, z + k]))
            .flatten()
            .any(|&(other, q)| distance(p, q) < APART * 0.5 * (length + other));
        if !close {
            cells.entry([x, y, z]).or_default().push((length, p));
            kept.push(p);
        }
    }
    kept
}

fn retain_candidates(
    candidates: &mut Vec<[f64; 3]>,
    is_interior: impl Fn(&[f64; 3]) -> bool + Sync,
) {
    if candidates.len() > 1_000 {
        // Rust bools occupy one byte each. The indexed parallel iterator
        // preserves predicate order, so the following compaction is stable.
        let keep: Vec<bool> = candidates.par_iter().map(&is_interior).collect();
        let mut write = 0;
        for (read, retain) in keep.into_iter().enumerate() {
            if retain {
                candidates[write] = candidates[read];
                write += 1;
            }
        }
        candidates.truncate(write);
    } else {
        candidates.retain(is_interior);
    }
}

/// Sort 3D points along a Hilbert-like space-filling curve.
///
/// Uses a recursive octant-based approach that approximates the 3D Hilbert curve.
/// Points are assigned a sort key based on their position in a recursive octree
/// subdivision, then sorted by that key.
fn hilbert_sort_3d(points: &mut [[f64; 3]], min: &[f64; 3], max: &[f64; 3]) {
    if points.len() <= 1 {
        return;
    }
    let inv = [
        if max[0] > min[0] {
            1.0 / (max[0] - min[0])
        } else {
            0.0
        },
        if max[1] > min[1] {
            1.0 / (max[1] - min[1])
        } else {
            0.0
        },
        if max[2] > min[2] {
            1.0 / (max[2] - min[2])
        } else {
            0.0
        },
    ];
    let depth = 16; // 16 levels of recursion → 48-bit key
    let mut keyed: Vec<(u64, [f64; 3])> = points
        .iter()
        .map(|p| {
            let nx = ((p[0] - min[0]) * inv[0]).clamp(0.0, 1.0);
            let ny = ((p[1] - min[1]) * inv[1]).clamp(0.0, 1.0);
            let nz = ((p[2] - min[2]) * inv[2]).clamp(0.0, 1.0);
            (hilbert_key_3d(nx, ny, nz, depth), *p)
        })
        .collect();
    keyed.sort_unstable_by_key(|k| k.0);
    for (i, (_, p)) in keyed.into_iter().enumerate() {
        points[i] = p;
    }
}

/// Compute a 3D Hilbert-like curve index for a point in the unit cube.
fn hilbert_key_3d(mut x: f64, mut y: f64, mut z: f64, depth: u32) -> u64 {
    let mut key = 0u64;
    for _ in 0..depth {
        let xi = if x >= 0.5 { 1u8 } else { 0 };
        let yi = if y >= 0.5 { 1u8 } else { 0 };
        let zi = if z >= 0.5 { 1u8 } else { 0 };
        let octant = (xi << 2) | (yi << 1) | zi;
        // Use a Gray-code-like mapping for better locality
        let mapped = HILBERT_OCTANT_MAP[octant as usize];
        key = (key << 3) | mapped as u64;
        // Zoom into the octant
        x = (x - xi as f64 * 0.5) * 2.0;
        y = (y - yi as f64 * 0.5) * 2.0;
        z = (z - zi as f64 * 0.5) * 2.0;
        // Apply rotation for this octant to maintain Hilbert locality
        let (nx, ny, nz) = hilbert_rotate_3d(x, y, z, octant);
        x = nx;
        y = ny;
        z = nz;
    }
    key
}

/// Rotation table for 3D Hilbert curve octants.
/// Maps octant index to a Gray-code ordering that improves spatial locality.
const HILBERT_OCTANT_MAP: [u8; 8] = [0, 1, 3, 2, 7, 6, 4, 5];

/// Apply coordinate rotation/reflection for a given octant to maintain
/// Hilbert curve locality across recursive levels.
fn hilbert_rotate_3d(x: f64, y: f64, z: f64, octant: u8) -> (f64, f64, f64) {
    match octant {
        0 => (z, x, y),
        1 => (y, z, x),
        2 => (y, z, x),
        3 => (1.0 - x, 1.0 - y, z),
        4 => (1.0 - x, 1.0 - y, z),
        5 => (1.0 - y, 1.0 - z, x),
        6 => (1.0 - y, 1.0 - z, x),
        7 => (z, x, y),
        _ => (x, y, z),
    }
}

// Ray casting and inside/outside tests use TriangleBvh::is_point_inside()

fn bounding_box(vertices: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut min = [f64::MAX; 3];
    let mut max = [f64::MIN; 3];
    for v in vertices {
        for i in 0..3 {
            min[i] = min[i].min(v[i]);
            max[i] = max[i].max(v[i]);
        }
    }
    (min, max)
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_middle_of_a_large_solid_is_filled_too() {
        let mut vertices = Vec::new();
        for x in [0.0, 30.0] {
            for y in [0.0, 30.0] {
                for z in [0.0, 30.0] {
                    vertices.push([x, y, z]);
                }
            }
        }
        let triangles = [
            [0, 1, 3],
            [0, 3, 2],
            [4, 7, 5],
            [4, 6, 7],
            [0, 5, 1],
            [0, 4, 5],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ];
        let points = generate_bcc_interior_points(&vertices, &triangles, 1.0, 0.25);
        let middle = |p: &&[f64; 3]| p.iter().all(|x| (10.0..20.0).contains(x));
        // Two points for each cell of side 2/sqrt(3).
        let expected = 2.0 * 1000.0 / (2.0 / 3f64.sqrt()).powi(3);
        let found = points.iter().filter(middle).count() as f64;
        assert!(
            (found / expected - 1.0).abs() < 0.2,
            "{found} of {expected}"
        );
    }

    #[test]
    fn compaction_preserves_order_on_both_sides_of_parallel_threshold() {
        for n in [0, 1, 999, 1000, 1001, 2051] {
            let original: Vec<_> = (0..n).map(|i| [i as f64, 0.0, 0.0]).collect();
            for stride in [0, 1, 7] {
                let predicate =
                    |p: &[f64; 3]| stride != 0 && (p[0] as usize).is_multiple_of(stride);
                let expected: Vec<_> = original.iter().copied().filter(predicate).collect();
                let mut actual = original.clone();
                retain_candidates(&mut actual, predicate);
                super::super::point_storage::trim_spare_capacity(&mut actual);
                assert_eq!(actual, expected);
                assert!(actual.capacity() <= actual.len().saturating_mul(2));
            }
        }
    }

    /// A cube in triangles of a tenth of the target edge length.
    #[test]
    fn a_fine_surface_has_layers_of_points_behind_it() {
        let n = 20;
        let at = |i: usize| i as f64 / n as f64;
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for axis in 0..3 {
            for side in [0.0, 1.0] {
                let first = vertices.len();
                for i in 0..=n {
                    for j in 0..=n {
                        let mut p = [0.0; 3];
                        p[axis] = side;
                        p[(axis + 1) % 3] = at(i);
                        p[(axis + 2) % 3] = at(j);
                        vertices.push(p);
                    }
                }
                for i in 0..n {
                    for j in 0..n {
                        let a = first + i * (n + 1) + j;
                        let [b, c, d] = [a + n + 1, a + n + 2, a + 1];
                        triangles.extend(if side == 1.0 {
                            [[a, b, c], [a, c, d]]
                        } else {
                            [[a, c, b], [a, d, c]]
                        });
                    }
                }
            }
        }
        let points = generate_bcc_interior_points(&vertices, &triangles, 0.5, 0.25);
        let depth = |p: &[f64; 3]| p.iter().map(|&x| x.min(1.0 - x)).fold(1.0, f64::min);
        let behind = |range: std::ops::Range<f64>| {
            points.iter().filter(|p| range.contains(&depth(p))).count()
        };
        // Fewer points in each layer, and none in the first against a wall.
        assert_eq!(behind(-1.0..0.03), 0);
        assert!(behind(0.03..0.08) > 2 * behind(0.08..0.2), "{points:?}");
        assert!(behind(0.08..0.2) > 2 * behind(0.2..0.5));
        assert!(behind(0.2..0.5) > 0);
        // About as many if the triangles are wound inwards.
        let inwards: Vec<_> = triangles.iter().map(|&[a, b, c]| [a, c, b]).collect();
        let again = generate_bcc_interior_points(&vertices, &inwards, 0.5, 0.25);
        assert!(again.len().abs_diff(points.len()) < points.len() / 50);
    }

    #[test]
    fn sparse_prism_does_not_return_candidate_sized_storage() {
        let (mut vertices, triangles) = unit_cube();
        for point in &mut vertices {
            let [u, v, w] = *point;
            *point = [10.0 * u, 10.0 * u + 0.4 * v, w];
        }
        let run = || generate_bcc_interior_points(&vertices, &triangles, 0.1, 0.25);
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(run);
        let four = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(run);
        assert!(!one.is_empty());
        assert_eq!(one, four);
        assert_eq!(one.capacity(), one.len());
        assert_eq!(four.capacity(), four.len());
    }

    /// Unit cube boundary: 8 vertices, 12 triangles.
    fn unit_cube() -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let verts = vec![
            [0.0, 0.0, 0.0], // 0
            [1.0, 0.0, 0.0], // 1
            [1.0, 1.0, 0.0], // 2
            [0.0, 1.0, 0.0], // 3
            [0.0, 0.0, 1.0], // 4
            [1.0, 0.0, 1.0], // 5
            [1.0, 1.0, 1.0], // 6
            [0.0, 1.0, 1.0], // 7
        ];
        // Outward-facing triangles (CCW when viewed from outside)
        let tris = vec![
            // Bottom (z=0), normal -Z
            [0, 2, 1],
            [0, 3, 2],
            // Top (z=1), normal +Z
            [4, 5, 6],
            [4, 6, 7],
            // Front (y=0), normal -Y
            [0, 1, 5],
            [0, 5, 4],
            // Back (y=1), normal +Y
            [2, 3, 7],
            [2, 7, 6],
            // Left (x=0), normal -X
            [0, 4, 7],
            [0, 7, 3],
            // Right (x=1), normal +X
            [1, 2, 6],
            [1, 6, 5],
        ];
        (verts, tris)
    }

    #[test]
    fn bcc_generates_interior_points() {
        let (verts, tris) = unit_cube();
        let points = generate_bcc_interior_points(&verts, &tris, 0.3, 0.25);
        assert!(
            !points.is_empty(),
            "Should generate interior points for a unit cube"
        );
        // All points should be strictly inside [0, 1]^3
        for p in &points {
            assert!(p[0] > 0.0 && p[0] < 1.0, "x={} out of bounds", p[0]);
            assert!(p[1] > 0.0 && p[1] < 1.0, "y={} out of bounds", p[1]);
            assert!(p[2] > 0.0 && p[2] < 1.0, "z={} out of bounds", p[2]);
        }
    }

    #[test]
    fn bcc_no_points_for_tiny_target() {
        let (verts, tris) = unit_cube();
        // With a very large target edge length relative to the box, should get few/no interior points
        let points = generate_bcc_interior_points(&verts, &tris, 5.0, 0.25);
        // May or may not generate points depending on margin, but shouldn't panic
        let _ = points;
    }

    #[test]
    fn ray_test_inside_cube() {
        let (verts, tris) = unit_cube();
        let tri_data: Vec<([f64; 3], [f64; 3], [f64; 3])> = tris
            .iter()
            .map(|tri| (verts[tri[0]], verts[tri[1]], verts[tri[2]]))
            .collect();
        let bvh = TriangleBvh::new(&tri_data);
        assert!(bvh.is_point_inside(&[0.5, 0.5, 0.5]));
        assert!(!bvh.is_point_inside(&[2.0, 0.5, 0.5]));
    }
}
