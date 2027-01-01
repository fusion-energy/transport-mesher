//! The faces and edges of the imprinted parts, numbered for meshing.

use std::collections::HashMap;

use rayon::prelude::*;
use springrep::geom::Surface;
use springrep::measure;
use springrep::topo::{EdgeId, FaceId};

use super::{CadModel, is_flat};

/// A face of a part, meshed once, with the solids it bounds.
pub(super) struct MeshFace {
    pub(super) part: usize,
    pub(super) face: FaceId,
    /// Each solid it bounds (1-based) with whether its triangles, wound along the surface's
    /// parametric normal, point into that solid.
    pub(super) owners: Vec<(u32, bool)>,
    /// Its surface is a plane.
    pub(super) planar: bool,
    /// It is flat, on a plane or on a spline that lies in one.
    pub(super) flat: bool,
    /// Its CAD area.
    pub(super) area: f64,
}

/// The faces and edges of the imprinted parts, numbered for meshing.
pub(super) struct Topology {
    /// Indexed by face id less one.
    pub(super) faces: Vec<MeshFace>,
    /// `[part][face index]`: the face id (1-based) of each face of each part. Both faces of
    /// a contact have the first's.
    pub(super) face_of: Vec<Vec<u32>>,
    /// `[part][edge index]`: the edge's class. The edges a contact pairs are one class, sampled
    /// once.
    pub(super) class_of: Vec<Vec<usize>>,
    /// The edge each class is sampled on.
    pub(super) classes: Vec<(usize, EdgeId)>,
}

impl CadModel {
    /// Number the faces and edges: one face for both faces of a contact, and one edge class
    /// for the edges a contact pairs.
    pub(super) fn topology(&self) -> Topology {
        let mut offset = vec![0];
        for part in &self.parts {
            offset.push(offset[offset.len() - 1] + part.edge_ids().count());
        }
        fn find(root: &mut [usize], mut i: usize) -> usize {
            while root[i] != i {
                root[i] = root[root[i]];
                i = root[i];
            }
            i
        }
        let mut root: Vec<usize> = (0..offset[offset.len() - 1]).collect();
        let mut twin = HashMap::new();
        for c in &self.contacts {
            twin.insert((c.b.0, c.b.1.index()), (c.a.0, c.a.1));
            for (ea, eb) in &c.edges {
                let x = find(&mut root, offset[c.a.0] + ea.index());
                let y = find(&mut root, offset[c.b.0] + eb.index());
                root[x.max(y)] = x.min(y);
            }
        }
        let mut class_index: HashMap<usize, usize> = HashMap::new();
        let mut classes = Vec::new();
        let mut class_of = Vec::new();
        for (p, part) in self.parts.iter().enumerate() {
            let mut of = Vec::new();
            for e in part.edge_ids() {
                let r = find(&mut root, offset[p] + e.index());
                let k = *class_index.entry(r).or_insert_with(|| {
                    classes.push((p, e));
                    classes.len() - 1
                });
                of.push(k);
            }
            class_of.push(of);
        }
        // springrep keeps each face's area once it is worked out, which takes longest on large
        // spline faces, so they are all worked out here, on every thread.
        let all: Vec<_> = (self.parts.iter())
            .flat_map(|part| part.face_ids().map(move |f| (part, f)))
            .collect();
        all.par_iter().with_max_len(1).for_each(|&(part, f)| {
            measure::face_area(part, f);
        });
        let mut faces: Vec<MeshFace> = Vec::new();
        let mut face_of: Vec<Vec<u32>> = Vec::new();
        for (p, part) in self.parts.iter().enumerate() {
            let sid = p as u32 + 1;
            let mut of = vec![0; part.face_count()];
            for f in part.face_ids() {
                let face = part.face(f);
                if let Some(&(ap, af)) = twin.get(&(p, f.index())) {
                    // The triangles are wound along the first face's parametric normal, which
                    // points into this solid exactly where it points out of the first.
                    let id = face_of[ap][af.index()];
                    let first = self.parts[ap].face(af).reversed;
                    faces[id as usize - 1].owners.push((sid, !first));
                    of[f.index()] = id;
                    continue;
                }
                faces.push(MeshFace {
                    part: p,
                    face: f,
                    owners: vec![(sid, face.reversed)],
                    planar: matches!(face.surface, Surface::Plane(_)),
                    flat: is_flat(&face.surface),
                    area: measure::face_area(part, f),
                });
                of[f.index()] = faces.len() as u32;
            }
            face_of.push(of);
        }
        Topology {
            faces,
            face_of,
            class_of,
            classes,
        }
    }
}
