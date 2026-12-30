//! Locks the positive-orientation invariant of every tet this crate emits.
//!
//! A tet's four faces are conventionally named by a FIXED table of vertex
//! orderings, and the normals such a table yields point OUTWARD only for a
//! positively oriented tet. A consumer that selects a face by the sign of
//! `dot(direction, normal)` therefore reads an inverted tet backwards: the
//! element walk in the sibling neutronics mesher picked an ENTRY face as its
//! exit, hopped backwards or left the mesh early, and an unstructured
//! track-length tally read 33% low with nothing raised
//! . These tests
//! keep the source honest so a mesher regression fails where it is introduced.
//!
//! Covers the default pipeline and the boundary-only one.

mod common;

use common::{
    assert_positively_oriented, cube, cylinder, first_inward_face, icosphere, signed_tet_volume,
};
use transport_mesher::volume::VolumeOutput;

/// Default pipeline, over flat-faced,
/// spherical and cylindrical solids at several scales and resolutions.
#[test]
fn emitted_tets_are_positively_oriented() {
    let (v, t) = cube(1.0);
    assert_positively_oriented("cube s=1 tel=0.5", v, t, 0.5);

    let (v, t) = cube(5.0);
    assert_positively_oriented("cube s=5 tel=1.5", v, t, 1.5);

    let (v, t) = cube(10.0);
    assert_positively_oriented("cube s=10 tel=2.0", v, t, 2.0);

    let (v, t) = icosphere(1.0, 2);
    assert_positively_oriented("sphere r=1 tel=0.35", v, t, 0.35);

    let (v, t) = icosphere(10.0, 3);
    assert_positively_oriented("sphere r=10 tel=2.0", v, t, 2.0);

    let (v, t) = cylinder(1.0, 4.0, 24);
    assert_positively_oriented("cylinder r=1 h=4 tel=0.5", v, t, 0.5);

    // Thin disc: an aspect ratio that pushes the filter towards flat slivers.
    let (v, t) = cylinder(50.0, 5.0, 48);
    assert_positively_oriented("cylinder r=50 h=5 tel=6.0", v, t, 6.0);
}

/// Boundary-only pipeline: a target edge length coarser than the solid seeds no
/// interior points, so `mesh_boundary_only` (a separate orientation pass and a
/// separate degenerate-tet drop) emits the mesh.
#[test]
fn boundary_only_tets_are_positively_oriented() {
    let (v, t) = cube(1.0);
    assert_positively_oriented("cube s=1 tel=10 (boundary-only)", v, t, 10.0);

    let (v, t) = icosphere(1.0, 1);
    assert_positively_oriented("sphere r=1 tel=10 (boundary-only)", v, t, 10.0);
}

/// The guard is not vacuous: it accepts a positively oriented tet and rejects
/// the same tet with two vertices swapped (the inversion the pipeline's
/// orientation passes undo).
#[test]
fn guard_rejects_an_inverted_tet() {
    let boundary = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    assert!(signed_tet_volume(boundary[0], boundary[1], boundary[2], boundary[3]) > 0.0);

    let good = VolumeOutput {
        interior_vertices: vec![],
        tetrahedra: vec![[0, 1, 2, 3]],
    };
    assert!(good.first_non_positive_tet(&boundary).is_none());

    let inverted = VolumeOutput {
        tetrahedra: vec![[0, 1, 3, 2]],
        ..good
    };
    let (idx, signed) = inverted
        .first_non_positive_tet(&boundary)
        .expect("inverted tet must be reported");
    assert_eq!(idx, 0);
    assert!(
        signed < 0.0,
        "expected a negative signed volume, got {signed}"
    );
}

/// The face-normal check is not vacuous either, and the copied face table is
/// the right one: a positively oriented reference tet has four outward normals,
/// and swapping two vertices turns them inward.
#[test]
fn face_normals_follow_orientation() {
    let v = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    assert!(signed_tet_volume(v[0], v[1], v[2], v[3]) > 0.0);
    assert_eq!(first_inward_face(&v, [0, 1, 2, 3]), None);
    assert_eq!(first_inward_face(&v, [0, 1, 3, 2]), Some(0));
}

/// `first_non_positive_tet` addresses interior vertices through the same
/// `boundary ++ interior` indexing the tets use, so it must see a bad tet whose
/// apex is an interior vertex too (an off-by-one there would silently pass every
/// real mesh, where most tets touch interior points).
#[test]
fn guard_indexes_interior_vertices() {
    let boundary = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let out = VolumeOutput {
        interior_vertices: vec![[0.0, 0.0, -1.0]],
        // Apex below the base plane: negatively oriented.
        tetrahedra: vec![[0, 1, 2, 3]],
    };
    assert_eq!(out.vertex(&boundary, 3), [0.0, 0.0, -1.0]);
    let (idx, signed) = out
        .first_non_positive_tet(&boundary)
        .expect("inverted tet with an interior apex must be reported");
    assert_eq!(idx, 0);
    assert!(signed < 0.0);
}
