/// Input for volume (tetrahedral) meshing.
#[derive(Clone, Debug)]
pub struct VolumeInput {
    /// Boundary vertices in 3D (the surface mesh vertices).
    pub boundary_vertices: Vec<[f64; 3]>,
    /// Boundary triangles as indices into `boundary_vertices`.
    /// Must form a closed, manifold surface.
    pub boundary_triangles: Vec<[usize; 3]>,
    /// Target edge length for interior tetrahedra.
    pub target_edge_length: f64,
}

/// Borrowed input for volume meshing.
///
/// This is useful for callers that already own boundary arrays and do not need
/// to transfer them into a separate [`VolumeInput`] allocation.
#[derive(Clone, Copy, Debug)]
pub struct VolumeInputRef<'a> {
    /// Boundary vertices in 3D (the surface mesh vertices).
    pub boundary_vertices: &'a [[f64; 3]],
    /// Boundary triangles as indices into `boundary_vertices`.
    pub boundary_triangles: &'a [[usize; 3]],
    /// Target edge length for interior tetrahedra.
    pub target_edge_length: f64,
}

impl<'a> From<&'a VolumeInput> for VolumeInputRef<'a> {
    fn from(input: &'a VolumeInput) -> Self {
        Self {
            boundary_vertices: &input.boundary_vertices,
            boundary_triangles: &input.boundary_triangles,
            target_edge_length: input.target_edge_length,
        }
    }
}

/// Output from volume meshing.
#[derive(Clone, Debug)]
pub struct VolumeOutput {
    /// Interior vertices (not on the boundary surface).
    /// The full vertex list is: boundary_vertices ++ interior_vertices.
    /// Indices 0..N reference boundary vertices, N.. reference these.
    pub interior_vertices: Vec<[f64; 3]>,
    /// Tetrahedra as 4-tuples of vertex indices into the combined list.
    ///
    /// INVARIANT: every tet is POSITIVELY ORIENTED, i.e. its signed volume
    /// `det([v1-v0, v2-v0, v3-v0]) / 6` is strictly positive. See
    /// [`VolumeOutput::first_non_positive_tet`] for why this matters and
    /// [`crate::volume::mesh_volume`] for where it is enforced.
    pub tetrahedra: Vec<[usize; 4]>,
}

impl VolumeOutput {
    /// The full vertex list this output's tet indices address:
    /// `boundary_vertices ++ interior_vertices`.
    ///
    /// Allocates. Prefer [`VolumeOutput::vertex`] on hot paths.
    pub fn all_vertices(&self, boundary_vertices: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let mut all = boundary_vertices.to_vec();
        all.extend_from_slice(&self.interior_vertices);
        all
    }

    /// One vertex of the combined `boundary_vertices ++ interior_vertices`
    /// list, without materialising it.
    #[inline]
    pub fn vertex(&self, boundary_vertices: &[[f64; 3]], index: usize) -> [f64; 3] {
        match boundary_vertices.get(index) {
            Some(v) => *v,
            None => self.interior_vertices[index - boundary_vertices.len()],
        }
    }

    /// Index and signed volume of the first tet that is not positively
    /// oriented, or `None` when the whole mesh satisfies the invariant.
    ///
    /// WHY THE INVARIANT EXISTS. A tet's four faces are conventionally named by
    /// a FIXED table of vertex orderings (face `i` opposite vertex `i`), and the
    /// normal such a table yields points OUTWARD only for a positively oriented
    /// tet; for a negatively oriented one all four point inward instead. Any
    /// consumer that then selects a face by the sign of `dot(direction, normal)`
    /// reads an inverted tet backwards. One element walk picked an ENTRY face as
    /// its exit, so it hopped backwards or left the mesh early, and an
    /// unstructured track-length tally read 33% low with nothing raised. The
    /// failure mode is silent and shows up an entire pipeline away, which is why the mesher checks at the point it hands tets over
    /// instead of relying on a consumer to re-orient defensively.
    ///
    /// The sign test is Shewchuk's exact `orient3d` (via
    /// `predicates3d::tet_volume`), the same predicate the mesher's own
    /// orientation passes use, so this can only fire on a tet no pass fixed.
    /// Cost is O(number of tets) with no allocation.
    pub fn first_non_positive_tet(&self, boundary_vertices: &[[f64; 3]]) -> Option<(usize, f64)> {
        for (i, t) in self.tetrahedra.iter().enumerate() {
            let signed = super::predicates3d::tet_volume(
                self.vertex(boundary_vertices, t[0]),
                self.vertex(boundary_vertices, t[1]),
                self.vertex(boundary_vertices, t[2]),
                self.vertex(boundary_vertices, t[3]),
            );
            if signed <= 0.0 {
                return Some((i, signed));
            }
        }
        None
    }
}
