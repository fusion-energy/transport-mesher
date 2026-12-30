//! A square with a point every unit along its sides, refined in adaptive
//! mode to edges of one unit.
//!
//! Refinement inserts circumcenters, and a right triangle's circumcenter is
//! the middle of its longest side: on a side of the square, that split the
//! boundary segment there without keeping the new point on the boundary.
//! Smoothing then moved the point inside, which left a notch at the side
//! with no triangle in it, and the face's neighbour, holding the whole
//! segment, an open edge. The square must be covered, and bounded by the
//! points it was given and no others.

use std::collections::HashMap;

use transport_mesher::mesher::{EdgeInput, FaceInput, MeshMode, mesh_face};
use transport_mesher::size_field::SizeField;

#[test]
fn a_square_refined_to_its_size_field_keeps_its_boundary() {
    // From a to b in four equal steps, the points exact.
    let side = |a: [f64; 2], b: [f64; 2], id: u64| EdgeInput {
        edge_id: id,
        uv_points: (0..=4)
            .map(|i| {
                let k = f64::from(i) / 4.0;
                [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]
            })
            .collect(),
        reversed: false,
    };
    let n = 20 * 20;
    let face = FaceInput {
        face_id: 0,
        boundary_edges: vec![
            side([0.0, 0.0], [4.0, 0.0], 0),
            side([4.0, 0.0], [4.0, 4.0], 1),
            side([4.0, 4.0], [0.0, 4.0], 2),
            side([0.0, 4.0], [0.0, 0.0], 3),
        ],
        holes: vec![],
        is_planar: true,
        mode: MeshMode::Adaptive {
            size_field: Box::new(SizeField {
                nu: 20,
                nv: 20,
                u_min: 0.0,
                u_max: 4.0,
                v_min: 0.0,
                v_max: 4.0,
                target_h: vec![1.0; n],
                // A metric sampled from a plane is one only to rounding.
                metric_e: vec![1.0 + 1e-9; n],
                metric_f: vec![0.0; n],
                metric_g: vec![1.0; n],
            }),
        },
    };

    let out = mesh_face(&face).expect("the face meshes");
    let mut uv = out.boundary_uv_vertices.clone();
    uv.extend(&out.interior_uv_vertices);
    let area: f64 = out
        .triangles
        .iter()
        .map(|t| {
            let (a, b, c) = (uv[t[0]], uv[t[1]], uv[t[2]]);
            0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
        })
        .sum();
    assert!(
        (area - 16.0).abs() < 1e-9,
        "the triangles cover {area} of 16"
    );

    // Edges of one triangle only: the boundary, through the 16 points given.
    let mut uses: HashMap<(usize, usize), usize> = HashMap::new();
    for t in &out.triangles {
        for i in 0..3 {
            let (a, b) = (t[i], t[(i + 1) % 3]);
            *uses.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let rim: Vec<_> = uses
        .iter()
        .filter(|&(_, &c)| c == 1)
        .map(|(e, _)| *e)
        .collect();
    assert_eq!(out.num_boundary_vertices, 16);
    assert_eq!(rim.len(), 16, "the boundary has {} edges", rim.len());
    assert!(
        rim.iter().all(|&(a, b)| a < 16 && b < 16),
        "a boundary edge ends at a point that was not given"
    );
}
