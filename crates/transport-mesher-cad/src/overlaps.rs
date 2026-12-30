//! Solids that share material, touch, or nearly do.

use std::collections::{BTreeMap, HashMap};

use rayon::prelude::*;
use springrep::math::Vec3;
use springrep::rays::Rays;
use springrep::topo::Brep;
use springrep::{boolean, measure};

use super::surface::SurfaceMesh;
use super::{CONTACT_DEPTH, CadModel, Error, Result, springrep_error};

/// Two solids share material in the CAD if it is more than this share of the smaller one.
const OVERLAP_REL_TOL: f64 = 1e-9;

/// What two solids share: its volume, surface area and bounding box `[x0, y0, z0, x1, y1, z1]`.
pub type SharedRegion = (f64, f64, [f64; 6]);

/// Two solids that share material in the CAD.
#[derive(Debug, Clone, PartialEq)]
pub struct Overlap {
    /// The solids' 1-based ids, the lower first.
    pub solids: (u32, u32),
    /// How far one reaches into the other.
    pub depth: f64,
    /// The volume and the surface area of what they share.
    pub volume: f64,
    pub area: f64,
    /// Its bounding box, `[x0, y0, z0, x1, y1, z1]`.
    pub bounds: [f64; 6],
}

/// Which solid has each overlap, from [`CadModel::smaller_wins`].
#[derive(Debug, Clone, PartialEq)]
pub struct SmallerWins {
    /// `(low, high)` ids for each overlap: `high`, the smaller solid, has it.
    pub pairs: Vec<(u32, u32)>,
    /// Each solid's volume without what it gives up.
    pub volumes: Vec<f64>,
}

impl CadModel {
    /// Give each of `overlaps` to the smaller of its two solids.
    pub fn smaller_wins(&self, overlaps: &[Overlap]) -> SmallerWins {
        let volumes = self.volumes();
        let vol = |s: u32| volumes[s as usize - 1];
        let mut given_up = vec![0.0; volumes.len()];
        let mut shared = HashMap::new();
        let mut pairs = Vec::new();
        for o in overlaps {
            let (a, b) = o.solids;
            let (low, high) = if (-vol(a), a) <= (-vol(b), b) {
                (a, b)
            } else {
                (b, a)
            };
            given_up[low as usize - 1] += o.volume;
            shared.insert((low, high), o.volume);
            pairs.push((low, high));
        }
        // A solid giving up overlaps to two solids, one of which lies wholly inside the other,
        // would have the inner one's share taken off twice.
        let inside = |outer, inner| {
            (shared.get(&(outer, inner))).is_some_and(|v| *v >= (1.0 - 1e-6) * vol(inner))
        };
        for &(low, high) in &pairs {
            if pairs
                .iter()
                .any(|&(l, other)| l == low && other != high && inside(other, high))
            {
                given_up[low as usize - 1] -= shared[&(low, high)];
            }
        }
        let volumes = (volumes.iter().zip(&given_up))
            .map(|(v, g)| (v - g).max(0.0))
            .collect();
        SmallerWins { pairs, volumes }
    }

    /// The pairs of solids whose bounding boxes meet, by 1-based id: the ones that can overlap.
    pub fn near_pairs(&self) -> Vec<(u32, u32)> {
        let boxes = self.boxes();
        let meet =
            |a: &[f64; 6], b: &[f64; 6]| (0..3).all(|k| a[k] <= b[k + 3] && b[k] <= a[k + 3]);
        let n = boxes.len();
        (0..n)
            .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
            .filter(|&(i, j)| meet(&boxes[i], &boxes[j]))
            .map(|(i, j)| (i as u32 + 1, j as u32 + 1))
            .collect()
    }

    /// The volume, area and bounding box of the material solids `a` and `b` (1-based ids) share,
    /// worked out exactly, or None.
    pub fn shared_region(&self, a: u32, b: u32) -> Result<Option<SharedRegion>> {
        let part = |id: u32| {
            (id as usize)
                .checked_sub(1)
                .and_then(|i| self.parts.get(i))
                .ok_or_else(|| Error(format!("there is no solid {id}")))
        };
        shared_material(part(a)?, part(b)?).map_err(springrep_error)
    }

    /// Solids that come within `contact_tolerance` of each other in the mesh and do not touch in
    /// the CAD, whose gap transport must keep. A mesh vertex lies on its solid's CAD surface, so
    /// its distance to the other solid is zero where the two touch and the gap where they do not.
    pub(super) fn find_separated(
        &self,
        mesh: &SurfaceMesh,
        solids: &[(usize, Vec<[usize; 3]>)],
        contact_tolerance: f64,
    ) -> Vec<(u32, u32)> {
        let samples = transport_mesher::overlap::contact_samples(
            &mesh.vertices,
            solids,
            contact_tolerance,
            8,
        );
        let eps = 1e-3 * contact_tolerance;
        let mut separated: Vec<(u32, u32)> = samples
            .par_iter()
            .filter(|(_, _, points)| !points.is_empty())
            .filter_map(|(a, b, points)| {
                let part = &self.parts[b - 1];
                let rays = Rays::new(part).ok();
                let touches = points.iter().any(|p| {
                    let q = Vec3::new(p[0], p[1], p[2]);
                    measure::face_at(part, q).is_some_and(|(_, d)| d <= eps)
                        || rays.as_ref().is_some_and(|r| r.holds(q) != Some(false))
                });
                (!touches).then_some(((*a).min(*b) as u32, (*a).max(*b) as u32))
            })
            .collect();
        separated.sort_unstable();
        separated.dedup();
        separated
    }

    /// Whether two solids (1-based ids) share no material, worked out exactly. False if it could
    /// not be.
    pub(super) fn only_touch(&self, (a, b): (usize, usize)) -> bool {
        let (a, b) = (&self.parts[a - 1], &self.parts[b - 1]);
        shared_material(a, b).is_ok_and(|shared| shared.is_none_or(|s| is_contact(s.0, a, b)))
    }

    /// Each solid's bounding box, `[x0, y0, z0, x1, y1, z1]`.
    pub(super) fn boxes(&self) -> Vec<[f64; 6]> {
        self.parts
            .iter()
            .map(|p| {
                let b = measure::bbox(p);
                [b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z]
            })
            .collect()
    }

    /// The solids that share material in the CAD, and one problem for each pair for which that
    /// could not be worked out.
    ///
    /// The exact answer is slow on curved solids, so it is only worked out for pairs whose meshes
    /// overlap at all, and for those in one box: the meshes of solids in one place do not cross.
    /// `touching` has the pairs for which [`Self::only_touch`] has been asked.
    pub(super) fn find_overlaps(
        &self,
        mesh: &SurfaceMesh,
        solids: &[(usize, Vec<[usize; 3]>)],
        touching: &HashMap<(usize, usize), bool>,
    ) -> (Vec<Overlap>, Vec<String>) {
        let boxes = self.boxes();
        let contact = CONTACT_DEPTH * self.size();
        let mut suspects: BTreeMap<(usize, usize), f64> =
            transport_mesher::overlap::find_solid_overlaps(&mesh.vertices, solids, &[], contact)
                .into_iter()
                .map(|o| {
                    let pair = (o.solid_a.min(o.solid_b), o.solid_a.max(o.solid_b));
                    (pair, o.max_depth)
                })
                .collect();
        for (i, a) in boxes.iter().enumerate() {
            for (j, b) in boxes.iter().enumerate().skip(i + 1) {
                if a.iter().zip(b).all(|(x, y)| (x - y).abs() <= contact) {
                    suspects.entry((i + 1, j + 1)).or_insert(0.0);
                }
            }
        }
        let worked_out: Vec<_> = suspects
            .into_par_iter()
            .filter(|(pair, _)| touching.get(pair) != Some(&true))
            .map(|((a, b), depth)| {
                let (x, y) = (&self.parts[a - 1], &self.parts[b - 1]);
                (a, b, depth, shared_material(x, y))
            })
            .collect();
        let (mut overlaps, mut problems) = (Vec::new(), Vec::new());
        for (a, b, depth, shared) in worked_out {
            let (name_a, name_b) = (self.name(a as u32), self.name(b as u32));
            match shared {
                Ok(Some(region))
                    if !is_contact(region.0, &self.parts[a - 1], &self.parts[b - 1]) =>
                {
                    let (volume, area, bounds) = region;
                    // Nothing crosses in the meshes of solids in one place.
                    let depth = if depth > 0.0 {
                        depth
                    } else {
                        2.0 * volume / area
                    };
                    overlaps.push(Overlap {
                        solids: (a as u32, b as u32),
                        depth,
                        volume,
                        area,
                        bounds,
                    });
                }
                Ok(_) => {}
                Err(e) => problems.push(format!(
                    "{name_a} and {name_b} may overlap in the CAD, by up to {depth:.3}: what they \
                     share could not be worked out ({e})"
                )),
            }
        }
        (overlaps, problems)
    }
}

/// Whether the volume two solids share is no more than rounding makes of solids that touch.
fn is_contact(shared: f64, a: &Brep, b: &Brep) -> bool {
    shared <= OVERLAP_REL_TOL * measure::volume(a).min(measure::volume(b))
}

/// The material two solids share, worked out exactly: its volume, area and box. None if they
/// share none.
pub(super) fn shared_material(a: &Brep, b: &Brep) -> springrep::Result<Option<SharedRegion>> {
    // springrep's `overlap::between` would mesh both solids finely first, gigabytes of it for large
    // spline solids.
    let region = boolean::intersection(a, b)?;
    if region.face_count() == 0 {
        return Ok(None);
    }
    let volume = measure::volume(&region);
    let bounds = measure::bbox(&region);
    let (lo, hi) = (bounds.min, bounds.max);
    Ok(Some((
        volume,
        measure::area(&region),
        [lo.x, lo.y, lo.z, hi.x, hi.y, hi.z],
    )))
}
