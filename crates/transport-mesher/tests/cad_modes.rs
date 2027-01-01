//! The two kinds of mesh, conformal and one surface for each solid, and what the second needs.

use springrep::math::{Frame, Transform, Vec3};
use springrep::primitive::block;
use springrep::step::{Instance, Part, write_assembly};
use transport_mesher::cad::{CadModel, Imprint, MeshOptions, Meshed};

/// A STEP file of blocks, each a name, its corner and its size.
fn blocks(blocks: &[(&str, [f64; 3], [f64; 3])]) -> Vec<u8> {
    let vec = |[x, y, z]: [f64; 3]| Vec3::new(x, y, z);
    let breps: Vec<_> = blocks
        .iter()
        .map(|&(name, at, size)| {
            let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].map(vec);
            let frame = Frame::new(vec(at), axes[0], axes[1]).unwrap();
            block(&frame, vec(size), name).unwrap()
        })
        .collect();
    let named = || blocks.iter().map(|b| b.0).enumerate();
    let parts: Vec<_> = named()
        .map(|(i, name)| Part::new(name, &breps[i], None))
        .collect();
    let placed: Vec<_> = named()
        .map(|(i, name)| Instance::new(name, i, Transform::IDENTITY))
        .collect();
    write_assembly("blocks", &parts, &placed)
        .unwrap()
        .into_bytes()
}

/// Two cubes that share a face and one just clear of the second.
fn boxes() -> Vec<u8> {
    let cube = |name, x| (name, [x, 0.0, 0.0], [10.0; 3]);
    blocks(&[cube("left", 0.0), cube("right", 10.0), cube("apart", 20.05)])
}

fn mesh(step: &[u8], imprint: Imprint, contact_tolerance: Option<f64>) -> (CadModel, Meshed) {
    let model = CadModel::read(step, imprint, 1.0).unwrap();
    let n = model.names.len();
    let meshed = model
        .mesh(&MeshOptions {
            tolerance: &vec![0.1; n],
            angular_tolerance: &vec![0.2; n],
            target_edge_length: &vec![None; n],
            check: true,
            preserve_face_volumes: true,
            contact_tolerance,
        })
        .unwrap();
    (model, meshed)
}

#[test]
fn touching_solids_share_a_face_only_when_imprinted() {
    let shared = |m: &Meshed| m.face_owners.iter().filter(|o| o.len() == 2).count();
    let (model, conformal) = mesh(&boxes(), Imprint::Partial, None);
    assert!(model.imprinted());
    assert_eq!((conformal.face_owners.len(), shared(&conformal)), (17, 1));
    assert_eq!(conformal.contact_tolerance, None);
    let (model, apart) = mesh(&boxes(), Imprint::None, Some(0.1));
    assert!(!model.imprinted());
    assert_eq!((apart.face_owners.len(), shared(&apart)), (18, 0));
    assert_eq!(apart.separated, [(2, 3)]);
    assert!(apart.overlaps.is_empty());
}

#[test]
fn the_smaller_solid_takes_an_overlap_and_a_nested_one_is_taken_off_once() {
    // The small one is inside the mid one, which pokes 1 into the big one.
    let nested = blocks(&[
        ("big", [-5.0; 3], [10.0; 3]),
        ("mid", [4.0, -2.0, -2.0], [4.0; 3]),
        ("small", [4.5, -1.0, -1.0], [2.0; 3]),
    ]);
    let (model, meshed) = mesh(&nested, Imprint::None, None);
    let wins = model.smaller_wins(&meshed.overlaps);
    let mut pairs = wins.pairs.clone();
    pairs.sort_unstable();
    assert_eq!(pairs, [(1, 2), (1, 3), (2, 3)]);
    // big gives up 1 x 4 x 4 to mid, in which the small box's share of big lies too.
    for (got, want) in wins.volumes.iter().zip([1000.0 - 16.0, 64.0 - 8.0, 8.0]) {
        assert!((got - want).abs() < 1e-6, "{got} for {want}");
    }
}

#[test]
fn a_contact_tolerance_is_refused_for_an_imprinted_model() {
    let model = CadModel::read(&boxes(), Imprint::Partial, 10.0).unwrap();
    assert!((model.volumes()[0] - 1.0).abs() < 1e-9);
    let options = MeshOptions {
        tolerance: &[0.1; 3],
        angular_tolerance: &[0.2; 3],
        target_edge_length: &[None; 3],
        check: true,
        preserve_face_volumes: true,
        contact_tolerance: Some(0.1),
    };
    let refused = model.mesh(&options).unwrap_err().to_string();
    assert!(refused.contains("not imprinted"), "{refused}");
}
