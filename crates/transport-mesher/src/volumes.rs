//! The volume a triangle surface encloses, and that of a tet mesh.

/// Undirected edge `(min, max)` → the triangles on it, each with the directed
/// half-edge `(u, v)` it traverses. Two triangles agreeing on direction across a
/// shared edge means one of them is wound the wrong way.
type EdgeIncidence = std::collections::HashMap<(usize, usize), Vec<(usize, (usize, usize))>>;

/// Signed volume enclosed by a triangulated surface, via the divergence
/// theorem: V = (1/6) Σ a·(b×c) over all triangles.
///
/// The per-face surface meshes that feed the volume mesher are each oriented by
/// their own surface normal, so the concatenated boundary triangles are NOT
/// guaranteed to wind consistently (some point outward, some inward). A naive
/// `Σ a·(b×c)` would then partially cancel and underestimate (or zero out) the
/// volume. To be winding-robust we first propagate a CONSISTENT orientation
/// across the closed manifold (BFS over shared edges: neighbours that traverse
/// a shared edge in the same direction are flipped), then sum. The result is
/// `|V|`, independent of whether the consistent orientation came out inward or
/// outward. This is exact (no tolerance) and is the reference the carved-volume
/// gate is compared against.
pub fn surface_enclosed_volume(vertices: &[[f64; 3]], triangles: &[[usize; 3]]) -> f64 {
    use std::collections::HashMap;

    let (verts, tris) = (vertices, triangles);

    let n = tris.len();
    if n == 0 {
        return 0.0;
    }

    // Map each undirected edge → the (at most two, for a manifold) triangles
    // incident to it, recording the directed half-edge (u, v) per triangle so
    // we can tell whether two neighbours agree or disagree on orientation.
    // Key: sorted (min, max). Value: list of (tri_idx, directed (u, v)).
    let mut edge_map: EdgeIncidence = HashMap::new();
    for (ti, t) in tris.iter().enumerate() {
        for &(u, v) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let key = (u.min(v), u.max(v));
            edge_map.entry(key).or_default().push((ti, (u, v)));
        }
    }

    // BFS orientation propagation. `flip[ti]` = should triangle ti be reversed
    // to match the seed component's consistent orientation. `seen` marks
    // visited triangles. Disconnected components each seed independently.
    let mut flip = vec![false; n];
    let mut seen = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();

    for seed in 0..n {
        if seen[seed] {
            continue;
        }
        seen[seed] = true;
        stack.push(seed);
        while let Some(ti) = stack.pop() {
            let t = tris[ti];
            // Directed half-edges of ti AS CURRENTLY ORIENTED (accounting for
            // its own flip state).
            let dir_edges = if flip[ti] {
                [(t[1], t[0]), (t[2], t[1]), (t[0], t[2])]
            } else {
                [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]
            };
            for &(u, v) in &dir_edges {
                let key = (u.min(v), u.max(v));
                if let Some(incident) = edge_map.get(&key) {
                    for &(nbr, (nu, nv)) in incident {
                        if nbr == ti || seen[nbr] {
                            continue;
                        }
                        // Neighbour's directed half-edge on this shared edge,
                        // accounting for its current (unflipped) orientation.
                        // For a CONSISTENT orientation across a shared edge the
                        // two triangles must traverse it in OPPOSITE directions.
                        // If they traverse it the SAME way, the neighbour must be
                        // flipped.
                        let nbr_same_dir = (nu, nv) == (u, v);
                        flip[nbr] = nbr_same_dir;
                        seen[nbr] = true;
                        stack.push(nbr);
                    }
                }
            }
        }
    }

    // ── NESTED COMPONENTS (hollow solids) ──
    // A hollow solid's surface has several connected components (outer shell +
    // sealed cavities, e.g. a shell around a separate inner solid). Each
    // component's |signed volume| measures the region IT encloses, but the
    // BFS orients components independently, so a naive |Σ| can come out as
    // V_outer + V_cavity instead of the material volume V_outer − V_cavity
    // (observed: shell 2.667e9 vs true 7.41e8). Compute per-component
    // volumes, then sign each by its NESTING DEPTH: a component contained in
    // an odd number of other components is a cavity boundary → subtract.
    // Containment is decided by strict AABB inclusion: exact for the
    // per-solid meshing domain (cavities lie strictly inside the outer shell;
    // disjoint solids are meshed separately).
    //
    // First: component id per triangle (re-run the same BFS grouping).
    let mut comp = vec![usize::MAX; n];
    let mut ncomp = 0usize;
    {
        let mut stack: Vec<usize> = Vec::new();
        for seed in 0..n {
            if comp[seed] != usize::MAX {
                continue;
            }
            comp[seed] = ncomp;
            stack.push(seed);
            while let Some(ti) = stack.pop() {
                let t = tris[ti];
                for &(u, v) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    let key = (u.min(v), u.max(v));
                    if let Some(incident) = edge_map.get(&key) {
                        for &(nbr, _) in incident {
                            if comp[nbr] == usize::MAX {
                                comp[nbr] = ncomp;
                                stack.push(nbr);
                            }
                        }
                    }
                }
            }
            ncomp += 1;
        }
    }

    // Per-component signed volume (consistent within the component thanks to
    // the flip propagation) and AABB.
    let mut vol_c = vec![0.0f64; ncomp];
    let mut bb_min = vec![[f64::INFINITY; 3]; ncomp];
    let mut bb_max = vec![[f64::NEG_INFINITY; 3]; ncomp];
    for (ti, t) in tris.iter().enumerate() {
        let (i0, i1, i2) = if flip[ti] {
            (t[0], t[2], t[1])
        } else {
            (t[0], t[1], t[2])
        };
        let a = verts[i0];
        let b = verts[i1];
        let c = verts[i2];
        let cross = [
            b[1] * c[2] - b[2] * c[1],
            b[2] * c[0] - b[0] * c[2],
            b[0] * c[1] - b[1] * c[0],
        ];
        vol_c[comp[ti]] += a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2];
        for &vi in &[i0, i1, i2] {
            for k in 0..3 {
                bb_min[comp[ti]][k] = bb_min[comp[ti]][k].min(verts[vi][k]);
                bb_max[comp[ti]][k] = bb_max[comp[ti]][k].max(verts[vi][k]);
            }
        }
    }

    let mut total = 0.0f64;
    for c in 0..ncomp {
        // Nesting depth: number of OTHER components whose AABB strictly
        // contains this component's AABB.
        let depth = (0..ncomp)
            .filter(|&d| {
                d != c && (0..3).all(|k| bb_min[d][k] < bb_min[c][k] && bb_max[d][k] > bb_max[c][k])
            })
            .count();
        let sign = if depth % 2 == 1 { -1.0 } else { 1.0 };
        total += sign * (vol_c[c] / 6.0).abs();
    }
    total.abs()
}

/// Total volume of a tetrahedral mesh: the sum of the absolute volume of every
/// tetrahedron. Used to verify that an interior tetrahedralisation fills the
/// same region its boundary surface encloses.
pub fn tet_mesh_volume(vertices: &[[f64; 3]], tetrahedra: &[[usize; 4]]) -> f64 {
    tetrahedra
        .iter()
        .map(|t| {
            let a = vertices[t[0]];
            let b = vertices[t[1]];
            let c = vertices[t[2]];
            let d = vertices[t[3]];
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let ad = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
            // ab · (ac × ad) / 6
            let cross = [
                ac[1] * ad[2] - ac[2] * ad[1],
                ac[2] * ad[0] - ac[0] * ad[2],
                ac[0] * ad[1] - ac[1] * ad[0],
            ];
            (ab[0] * cross[0] + ab[1] * cross[1] + ab[2] * cross[2]).abs() / 6.0
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a unit cube mesh (12 triangles, outward normals) for testing.
    fn unit_cube() -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let v = vec![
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
        let t = vec![
            // bottom (z=0): normal -z
            [0, 2, 1],
            [0, 3, 2],
            // top (z=1): normal +z
            [4, 5, 6],
            [4, 6, 7],
            // front (y=0): normal -y
            [0, 1, 5],
            [0, 5, 4],
            // back (y=1): normal +y
            [2, 3, 7],
            [2, 7, 6],
            // left (x=0): normal -x
            [0, 4, 7],
            [0, 7, 3],
            // right (x=1): normal +x
            [1, 2, 6],
            [1, 6, 5],
        ];
        (v, t)
    }

    #[test]
    fn surface_enclosed_volume_unit_cube() {
        let (v, t) = unit_cube();
        let vol = surface_enclosed_volume(&v, &t);
        assert!(
            (vol - 1.0).abs() < 1e-12,
            "unit cube enclosed volume should be 1.0, got {vol}"
        );
    }

    #[test]
    fn surface_enclosed_volume_orientation_independent() {
        let (v, t) = unit_cube();
        // Reverse every triangle's winding; the magnitude must be unchanged.
        let flipped: Vec<[usize; 3]> = t.iter().map(|tri| [tri[0], tri[2], tri[1]]).collect();
        let vol = surface_enclosed_volume(&v, &flipped);
        assert!(
            (vol - 1.0).abs() < 1e-12,
            "reversed winding should give the same magnitude, got {vol}"
        );
    }

    #[test]
    fn surface_enclosed_volume_mixed_winding() {
        // The bug this function used to have. Per-face surface meshes are each
        // oriented by their own surface normal, so a concatenated boundary is
        // not consistently wound. Under the old naive `|sum a.(b x c)|` the
        // contributions partially cancel: TruncatedCone read 145.4 against a
        // true 406.17. Flip half the cube's triangles and the volume must not
        // move.
        let (v, t) = unit_cube();
        let mixed: Vec<[usize; 3]> = t
            .iter()
            .enumerate()
            .map(|(i, tri)| {
                if i % 2 == 0 {
                    *tri
                } else {
                    [tri[0], tri[2], tri[1]]
                }
            })
            .collect();
        let vol = surface_enclosed_volume(&v, &mixed);
        assert!(
            (vol - 1.0).abs() < 1e-12,
            "inconsistently wound cube must still enclose 1.0, got {vol}"
        );
    }

    #[test]
    fn surface_enclosed_volume_hollow_subtracts_cavity() {
        // A hollow solid's surface has several components: an outer shell plus
        // sealed cavities. The material volume is outer MINUS cavity, not their
        // sum -- the naive version added them, so a shell solid came out at
        // 2.667e9 against a true 7.41e8.
        let (outer_v, outer_t) = unit_cube();
        // Inner cube of side 0.5 centred inside the unit cube.
        let inner_v: Vec<[f64; 3]> = outer_v
            .iter()
            .map(|p| [0.25 + p[0] * 0.5, 0.25 + p[1] * 0.5, 0.25 + p[2] * 0.5])
            .collect();
        let off = outer_v.len();
        let mut v = outer_v.clone();
        v.extend_from_slice(&inner_v);
        let mut tris = outer_t.clone();
        tris.extend(outer_t.iter().map(|f| [f[0] + off, f[1] + off, f[2] + off]));

        let vol = surface_enclosed_volume(&v, &tris);
        let expected = 1.0 - 0.5f64.powi(3);
        assert!(
            (vol - expected).abs() < 1e-12,
            "hollow cube should be {expected} (outer minus cavity), got {vol}"
        );
    }

    #[test]
    fn tet_mesh_volume_single_tet() {
        // Corner tetrahedron of the unit cube has volume 1/6.
        let v = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let t = vec![[0usize, 1, 2, 3]];
        let vol = tet_mesh_volume(&v, &t);
        assert!(
            (vol - 1.0 / 6.0).abs() < 1e-12,
            "unit corner tet volume should be 1/6, got {vol}"
        );
    }
}
