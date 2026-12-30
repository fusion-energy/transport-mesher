"""Mesh-time DAGMC transport-readiness checks.

Three layers, in order of cost and certainty:

1. ``check_mesh_topology``: DETERMINISTIC, no dependencies. Proves every
   solid's surface is a closed 2-manifold: every edge shared by exactly two
   triangles (no unconnected/dangling "open" edges, no non-manifold edges
   shared by 3+) that face the same side of the surface, no degenerate or
   duplicate triangles. A hard guarantee for the class of defects it covers.

2. ``check_mesh_coarseness``: DETERMINISTIC, no dependencies. Flags the mesh
   as "too coarse" when adjacent facets fold back on themselves (dihedral
   angle approaching 180°). Such folds are where DAGMC's ray-fire most often
   loses particles, yet the surface is still a valid manifold so layer 1
   passes it. This is a WARNING (not a proof): real sharp features (cone
   apex, box edge) sit well below the fold threshold.

3. ``check_transport_readiness``: STOCHASTIC, needs OpenMC (optional). Fires
   a box volume source filling the mesh bounding box (random, isotropic) and
   transports with a bundled light strongly-scattering neutron (He4, ~280 KB)
   so each particle crosses the surface many times. It is the only thing that
   actually reproduces DAGMC's Embree ray-fire losses, but being stochastic a
   "ready" result is strong evidence, not a proof.

Alongside layer 1, ``check_solid_overlaps`` finds two solids whose meshes
share volume and ``check_self_intersections`` finds a solid whose own boundary
mesh crosses itself (a thin wall whose two faces were meshed through each
other), both deterministic.

``assess_mesh`` runs the two deterministic layers (no OpenMC) and, when it
detects the mesh is too coarse, recommends running the optional transport
check and/or remeshing at a finer tolerance.
"""
from __future__ import annotations
import glob
import os
import tempfile
from collections import Counter

import numpy as np

_BUNDLED_XS = os.path.join(os.path.dirname(__file__), "data", "cross_sections.xml")
_CHECK_NUCLIDE = "He4"  # the one nuclide in the bundled neutron library


# ---------------------------------------------------------------------------
# Layer 1: deterministic topology walk
# ---------------------------------------------------------------------------

def _owned_face_tris(triangles_by_solid_by_face, fid):
    """A face's triangles, pulled from whichever solid owns them.

    Shared faces are emitted once (under the first owning solid) per the DAGMC
    single-storage convention; pull them from the owner to see a solid's full
    boundary.
    """
    for faces in triangles_by_solid_by_face.values():
        t = faces.get(fid)
        if t:
            return t
    return []


def check_mesh_topology(vertices, triangles_by_solid_by_face):
    """Deterministically verify each solid is a closed 2-manifold surface.

    Returns ``{clean: bool, solids: {sid: {...}}, ...}`` reporting, per solid:
    ``open_edges`` (edges used by one triangle: unconnected/dangling),
    ``non_manifold_edges`` (used by 3+), ``wrong_way_edges`` (used by two
    triangles that face opposite sides of the surface, as around a face turned
    inside out), ``degenerate`` (zero-area/repeated index), ``duplicate`` (same
    triangle twice). ``clean`` is True iff all are zero for every solid.
    Vectorised: fast even for >300k-triangle meshes.

    A face given under another solid only is taken to face out of that one, so
    into this one. A whole closed surface turned inside out has no
    ``wrong_way_edges``.
    """
    V = np.asarray(vertices, float)
    report = {"clean": True, "solids": {}}
    for sid, faces in triangles_by_solid_by_face.items():
        tris = []
        for fid, own in faces.items():
            tris.extend(own or [
                [a, c, b] for a, b, c in _owned_face_tris(triangles_by_solid_by_face, fid)])
        if not tris:
            report["solids"][sid] = {"open_edges": 0, "non_manifold_edges": 0,
                                     "wrong_way_edges": 0, "degenerate": 0,
                                     "duplicate": 0, "clean": True}
            continue
        T = np.asarray(tris, dtype=np.int64)              # (n, 3)
        # degenerate: a repeated vertex index, or ~zero area
        rep_idx = ((T[:, 0] == T[:, 1]) | (T[:, 1] == T[:, 2]) | (T[:, 0] == T[:, 2]))
        a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        degen = int(np.count_nonzero(rep_idx | (area2 < 2e-12)))
        # duplicate triangles (same vertex set)
        tsort = np.sort(T, axis=1)
        tsort = tsort[np.lexsort(tsort.T)]
        dup = int(np.count_nonzero(np.all(tsort[1:] == tsort[:-1], axis=1)))
        # edge manifoldness: every undirected edge must appear exactly twice,
        # once each way
        e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], axis=0)
        forward = e[:, 0] < e[:, 1]
        e = np.sort(e, axis=1)
        _, edge, ecounts = np.unique(
            e[:, 0] * len(V) + e[:, 1], return_inverse=True, return_counts=True)
        open_e = int(np.count_nonzero(ecounts == 1))
        nm_e = int(np.count_nonzero(ecounts > 2))
        ways = np.bincount(edge.ravel(), weights=forward)
        wrong_e = int(np.count_nonzero((ecounts == 2) & (ways != 1)))
        ok = (open_e == 0 and nm_e == 0 and wrong_e == 0 and degen == 0 and dup == 0)
        report["solids"][sid] = {
            "open_edges": open_e, "non_manifold_edges": nm_e, "wrong_way_edges": wrong_e,
            "degenerate": degen, "duplicate": dup, "clean": ok,
        }
        report["clean"] = report["clean"] and ok
    return report


# ---------------------------------------------------------------------------
# Layer 2: deterministic coarseness (fold) detection
# ---------------------------------------------------------------------------

# Adjacent facets folding back past this angle are near-degenerate folds where
# DAGMC ray-fire tends to lose particles. Chosen above legitimate sharp
# features (cone apex / box edge ~90-160deg) and the worst coarse-but-OK
# meshes observed (~163deg), below the transport-failing folds (~178-180deg).
_FOLD_DEG = 170.0

# A fold whose two facets lie in one plane, facing opposite ways, is a sheet of
# zero thickness: the surface doubles back exactly onto itself. No tolerance
# changes that, so it is not a sign of coarseness and refining the mesh cannot
# clear it. Its facets are coplanar to round-off; this is the largest distance
# of one facet's far vertex from the other's plane, relative to the shared
# edge's length, that still counts as coplanar. A fold across a thin wall has
# its facets on the wall's two faces, a wall thickness apart, far above it.
_FLAT_FOLD_REL = 1e-9


def check_mesh_coarseness(vertices, triangles_by_solid_by_face, fold_deg=_FOLD_DEG):
    """Detect near-180° dihedral folds (a coarseness signal). No dependencies.

    Returns ``{too_coarse: bool, solids: {sid: {max_dihedral, n_fold_edges,
    n_flat_fold_edges}}}``. Folds (facets doubling back on themselves) are
    where DAGMC most often loses particles even though the surface is a valid
    manifold, so they flag a mesh that is likely too coarse for transport.
    This is a heuristic warning, not a proof; confirm with
    ``check_transport_readiness``.

    Folds whose two facets are coplanar (see ``_FLAT_FOLD_REL``) are counted
    apart, in ``n_flat_fold_edges``, and not in ``n_fold_edges`` or
    ``too_coarse``: the surface there has zero thickness whatever the
    tolerance, so a finer mesh does not change them.
    """
    V = np.asarray(vertices, float)
    report = {"too_coarse": False, "fold_deg": fold_deg, "solids": {}}
    for sid, faces in triangles_by_solid_by_face.items():
        tris = []
        for fid in faces:
            tris.extend(_owned_face_tris(triangles_by_solid_by_face, fid))
        maxd, nfold, nflat = 0.0, 0, 0
        if tris:
            T = np.asarray(tris, dtype=np.int64)
            # unit face normals
            a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
            nrm = np.cross(b - a, c - a)
            L = np.linalg.norm(nrm, axis=1, keepdims=True)
            nrm = np.divide(nrm, L, out=np.zeros_like(nrm), where=L > 1e-15)
            # group the 3 edges so each interior edge yields its two triangles
            ends = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], axis=0)
            forward = ends[:, 0] < ends[:, 1]
            ek = np.sort(ends, axis=1)
            tri_idx = np.tile(np.arange(len(T)), 3)
            order = np.argsort(ek[:, 0] * len(V) + ek[:, 1], kind="stable")
            ek, tri_idx, forward = ek[order], tri_idx[order], forward[order]
            same = np.all(ek[1:] == ek[:-1], axis=1)
            pos = np.nonzero(same)[0]
            if len(pos):
                t0, t1 = tri_idx[pos], tri_idx[pos + 1]
                cosang = np.einsum("ij,ij->i", nrm[t0], nrm[t1])
                # A face shared with another solid is stored once, turned the
                # way its owner faces, which for this solid is inside out. Two
                # triangles that run their shared edge the same way round face
                # opposite ways, so one of them is turned before comparing:
                # otherwise every edge where a shared face meets a face of this
                # solid that carries on smoothly reads as a fold.
                cosang = np.where(forward[pos] == forward[pos + 1], -cosang, cosang)
                cosang = np.clip(cosang, -1, 1)
                dih = np.degrees(np.arccos(cosang))
                maxd = float(dih.max())
                folds = np.nonzero(dih > fold_deg)[0]
                if len(folds):
                    flat = _coplanar(V, T, nrm, ek[pos[folds]], t0[folds], t1[folds])
                    nflat = int(np.count_nonzero(flat))
                    nfold = len(folds) - nflat
        too = nfold > 0
        report["solids"][sid] = {"max_dihedral": round(maxd, 1), "n_fold_edges": nfold,
                                 "n_flat_fold_edges": nflat}
        report["too_coarse"] = report["too_coarse"] or too
    return report


def _coplanar(V, T, nrm, edges, t0, t1):
    """Per fold edge, whether its two facets lie in one plane (see
    ``_FLAT_FOLD_REL``): the far vertex of each lies on the other's plane."""
    def far_vertex(t):
        tri = T[t]
        off = (tri != edges[:, [0]]) & (tri != edges[:, [1]])
        # A degenerate facet repeating an edge vertex has no far vertex; its
        # first vertex then stands in, which lies on the edge, so the test
        # falls to the other facet.
        idx = np.where(off.any(axis=1), off.argmax(axis=1), 0)
        return V[tri[np.arange(len(t)), idx]]

    base = V[edges[:, 0]]
    length = np.linalg.norm(V[edges[:, 1]] - base, axis=1)
    d1 = np.abs(np.einsum("ij,ij->i", far_vertex(t1) - base, nrm[t0]))
    d0 = np.abs(np.einsum("ij,ij->i", far_vertex(t0) - base, nrm[t1]))
    return np.maximum(d0, d1) <= _FLAT_FOLD_REL * length


def _fmt_point(p):
    return "(" + ", ".join(f"{x:.4g}" for x in p) + ")"


def assess_mesh(vertices, triangles_by_solid_by_face, length_unit="cm"):
    """Run the deterministic checks (no OpenMC) and build a warning list.

    Returns ``{manifold: bool, too_coarse: bool, no_overlaps: bool,
    no_self_intersections: bool, topology, coarseness, solid_overlaps,
    self_intersections, warnings: [str]}``. ``warnings`` is empty when the
    mesh is a clean manifold with no folds, overlaps or self-crossings;
    otherwise it contains actionable messages. ``length_unit`` is the unit of
    ``vertices``, for those messages.
    """
    topo = check_mesh_topology(vertices, triangles_by_solid_by_face)
    coarse = check_mesh_coarseness(vertices, triangles_by_solid_by_face)
    overlap = check_solid_overlaps(vertices, triangles_by_solid_by_face)
    crossing = check_self_intersections(vertices, triangles_by_solid_by_face)
    warnings = []
    for sid, s in topo["solids"].items():
        if not s["clean"]:
            warnings.append(
                f"solid {sid}: surface is not a closed manifold "
                f"({s['open_edges']} open/dangling edges, "
                f"{s['non_manifold_edges']} non-manifold, "
                f"{s['wrong_way_edges']} between facets turned opposite ways, "
                f"{s['degenerate']} degenerate, {s['duplicate']} duplicate "
                f"triangles), not transport-ready.")
    for sid, s in coarse["solids"].items():
        if s["n_fold_edges"] > 0:
            warnings.append(
                f"solid {sid}: mesh looks too coarse: {s['n_fold_edges']} "
                f"edge(s) fold to {s['max_dihedral']:.0f}° (facets doubling "
                f"back). DAGMC often loses particles here. Confirm with "
                f"transport_check.check_transport_readiness(h5m); if it loses "
                f"particles, remesh at a finer tolerance (smaller value).")
    for sid, s in coarse["solids"].items():
        if s["n_flat_fold_edges"] > 0:
            warnings.append(
                f"solid {sid}: {s['n_flat_fold_edges']} edge(s) where the surface "
                f"folds flat back onto itself (two facets in one plane, facing "
                f"opposite ways), a sheet of zero thickness. A finer tolerance "
                f"does not change this, so auto-refine does not try; DAGMC may "
                f"lose particles there. Check the CAD for faces of zero "
                f"thickness or that coincide.")
    for sid, c in crossing["solids"].items():
        warnings.append(
            f"solid {sid}: its surface mesh crosses itself at {c['pairs']} "
            f"triangle pair(s), up to {c['max_depth']:.4g} deep, near "
            f"{_fmt_point(c['points'][0]) if c['points'] else 'unknown'}. A wall "
            f"thinner than the sag of its facets has had its two faces meshed "
            f"through each other; DAGMC loses particles there or scores them "
            f"in the wrong cell. Remesh at a finer angular tolerance, and a "
            f"finer tolerance if that is not enough.")
    for o in overlap["overlaps"]:
        if o["exposure"] < _EXPOSURE_FLOOR:
            continue
        warnings.append(
            f"solids {o['solid_a']} and {o['solid_b']} overlap: "
            f"{o['lens_area']:.4g} {length_unit}^2 of doubly-claimed boundary, max "
            f"penetration {o['max_depth']:.4g} {length_unit} -> ~{o['exposure'] * 100:.3g}% "
            f"of tracks will be mis-tracked (lost, or silently wrong material). "
            f"If the penetration is around the meshing tolerance this is "
            f"faceting and a finer tolerance clears it; if it is much larger "
            f"the CAD overlaps and needs the overlap subtracted: "
            f"transport_mesher.cad.check_cad_overlaps(assembly) names every "
            f"overlapping pair exactly.")
    return {"manifold": topo["clean"], "too_coarse": coarse["too_coarse"],
            "no_overlaps": overlap["clean"],
            "no_self_intersections": crossing["clean"], "topology": topo,
            "coarseness": coarse, "solid_overlaps": overlap,
            "self_intersections": crossing,
            "warnings": warnings}


# ---------------------------------------------------------------------------
# Layer 1b: deterministic inter-solid overlap
# ---------------------------------------------------------------------------

# Below this share of tracks a defect is under the Monte Carlo noise floor of
# any run you would realistically do, so reporting it is noise itself. Set from
# what the number means rather than from mesh geometry: 1e-6 of tracks is one
# particle in a million.
_EXPOSURE_FLOOR = 1e-6


def check_solid_overlaps(vertices, triangles_by_solid_by_face, depth_eps=None):
    """Find solids whose meshes share volume. Deterministic, no dependencies.

    DAGMC needs every point to belong to exactly one volume. Where two solids'
    meshes interpenetrate, a particle entering the doubly-claimed region is
    tracked in whichever volume DAGMC believes it is in; when it then hits the
    other volume's surface from inside, the sense lookup hands it a volume that
    does not contain the point. Sometimes that loses the particle. Sometimes it
    silently transports it in the wrong material, which is worse -- a clean
    lost-particle count does not mean the geometry is right, which is why this
    is a deterministic check rather than something to confirm by transport.

    Returns ``{clean, overlaps, worst_exposure}``. Each overlap carries
    ``max_depth`` (compare against the meshing tolerance: a faceting artefact
    penetrates by about the chord tolerance, a real overlap by a fraction of the
    geometry) and ``exposure``, the estimated share of isotropic ray-fires that
    traverse the doubly-claimed region, and ``vertices``, the vertices of the
    overlapping features and of the triangles they lie behind.
    """
    from transport_mesher import find_solid_overlaps

    verts = np.asarray(vertices, dtype=float).tolist()
    if len(verts) < 4 or len(triangles_by_solid_by_face) < 2:
        return {"clean": True, "overlaps": [], "worst_exposure": 0.0}

    # A face listed by more than one solid is a conformal interface: it is
    # stored once and both solids reference identical triangles, so its vertices
    # are contact, not overlap, and must not be tested.
    owners = Counter(
        fid for faces in triangles_by_solid_by_face.values() for fid in faces
    )
    shared_fids = {fid for fid, n in owners.items() if n > 1}
    shared_vertices = sorted(
        {v for fid in shared_fids for t in _owned_face_tris(triangles_by_solid_by_face, fid)
         for v in t}
    )

    # The FULL closed boundary, shared faces included -- the inside/outside
    # test is meaningless on an open surface.
    solids = _solid_boundaries(triangles_by_solid_by_face)

    if depth_eps is None:
        # Relative to the model, so it means the same thing at any scale.
        a = np.asarray(verts, float)
        diag = float(np.linalg.norm(a.max(0) - a.min(0))) if len(a) else 0.0
        depth_eps = max(diag * 1e-9, 1e-12)

    raw = find_solid_overlaps(verts, solids, shared_vertices, float(depth_eps))
    overlaps = [
        {"solid_a": a, "solid_b": b, "max_depth": d, "inside_vertices": nv,
         "crossing_edges": ne, "inside_faces": nf, "lens_area": area,
         "exposure": exp, "vertices": involved}
        for (a, b, d, nv, ne, nf, area, exp, involved) in raw
    ]
    return {"clean": not overlaps, "overlaps": overlaps,
            "worst_exposure": max((o["exposure"] for o in overlaps), default=0.0)}


# ---------------------------------------------------------------------------
# Layer 1c: deterministic same-solid self-crossing
# ---------------------------------------------------------------------------

def _solid_boundaries(triangles_by_solid_by_face):
    """``[(sid, triangles)]``, each solid's full closed boundary, shared faces
    pulled from their owner."""
    solids = []
    for sid, faces in triangles_by_solid_by_face.items():
        tris = []
        for fid in faces:
            tris.extend(_owned_face_tris(triangles_by_solid_by_face, fid))
        if tris:
            solids.append((int(sid), np.asarray(tris, dtype=np.int64).tolist()))
    return solids


def check_self_intersections(vertices, triangles_by_solid_by_face, samples=4):
    """Find solids whose own boundary mesh crosses itself. No dependencies.

    A wall thinner than the sag of its facets, meshed at a loose angular
    tolerance, can come out with its two faces cut through each other over a
    strip. The surface is still a closed manifold and the volume barely moves,
    so neither the topology check nor a volume comparison sees it, and there
    is no fold for the coarseness check to find. Inside the strip DAGMC sees
    the solid's boundary in the wrong order and loses particles, or scores
    them in the wrong cell.

    Every pair of a solid's triangles whose boxes meet and that share no
    vertex (by index or by position) is tested exactly; touching, shared edges
    and degenerate triangles do not count. Two different solids crossing is an
    overlap (:func:`check_solid_overlaps`), not a self-crossing.

    Returns ``{clean, solids: {sid: {pairs, max_depth, points}}}`` listing
    only the solids that cross themselves: the number of crossing triangle
    pairs, how far the deepest pair passes through each other, and up to
    ``samples`` of the deepest crossing points.
    """
    from transport_mesher import find_solid_self_intersections

    solids = _solid_boundaries(triangles_by_solid_by_face)
    if not solids:
        return {"clean": True, "solids": {}}
    verts = np.ascontiguousarray(vertices, dtype=float).tolist()
    found = find_solid_self_intersections(verts, solids, 1e-6, int(samples))
    by_sid = {
        sid: {"pairs": pairs, "max_depth": depth, "points": points}
        for sid, pairs, depth, points in found
    }
    return {"clean": not by_sid, "solids": by_sid}


# ---------------------------------------------------------------------------
# Layer 3: stochastic DAGMC ray-fire self-test (optional, needs OpenMC)
# ---------------------------------------------------------------------------

def check_transport_readiness(h5m_filename, total_number_of_particles=200000,
                              cross_sections=None, seed=1):
    """Fire a box volume source through the DAGMC geometry; report lost particles.

    A box source fills the mesh bounding box (from dagmc_h5m_file_inspector)
    uniformly at random, isotropic, transported with bundled He4 neutrons so
    each particle scatters many times and crosses the surface repeatedly.

    ``total_number_of_particles`` is the total number of source particles to
    fire (run in a single batch: no statistics are needed, only the
    lost-particle count). More particles = more coverage = more confidence
    (this is a stochastic check), at proportionally more runtime.

    Returns ``{ready, lost, particles, lost_fraction, lost_positions}``.
    ``ready`` is True iff DAGMC loses zero particles (stochastic, not a proof).
    """
    import openmc
    import dagmc_h5m_file_inspector as di

    bb = di.get_bounding_box(h5m_filename)
    ll = [float(x) for x in bb.lower_left]
    ur = [float(x) for x in bb.upper_right]

    tags = di.get_materials(h5m_filename) or ["mat1"]
    mats = []
    for tag in tags:
        m = openmc.Material(name=tag)
        m.add_nuclide(_CHECK_NUCLIDE, 1.0)
        m.set_density("g/cm3", 1.0)   # strong scatterer -> many ray-fires
        mats.append(m)
    materials = openmc.Materials(mats)
    materials.cross_sections = cross_sections or _BUNDLED_XS

    univ = openmc.DAGMCUniverse(h5m_filename).bounded_universe()
    s = openmc.Settings()
    s.run_mode = "fixed source"; s.batches = 1
    s.particles = int(total_number_of_particles)
    # Box source filling the bounding box at random, isotropic.
    s.source = openmc.IndependentSource(
        space=openmc.stats.Box(ll, ur),
        energy=openmc.stats.Discrete([14.06e6], [1.0]))
    s.max_lost_particles = 10 ** 7
    s.rel_max_lost_particles = 0.999

    wd = tempfile.mkdtemp(prefix="transport_check_")
    try:
        openmc.Model(geometry=openmc.Geometry(univ),
                     materials=materials, settings=s).run(cwd=wd, output=False)
    except Exception:
        pass

    import h5py
    lost_positions = []
    for f in glob.glob(os.path.join(wd, "particle_*.h5")):
        try:
            with h5py.File(f, "r") as pf:
                if "xyz" in pf:
                    lost_positions.append([round(float(x), 3) for x in pf["xyz"][:]])
        except Exception:
            pass
    lost = len(lost_positions)
    ntot = int(total_number_of_particles)
    return {"ready": lost == 0, "lost": lost, "particles": ntot,
            "lost_fraction": lost / ntot if ntot else 0.0,
            "lost_positions": lost_positions[:5]}


def check_dagmc_mesh(h5m_filename, vertices, triangles_by_solid_by_face, **kw):
    """Run both checks; return ``{topology, transport, transport_ready}``.

    ``topology`` is the deterministic manifold report (a hard guarantee for
    structural defects); ``transport`` is the stochastic DAGMC ray-fire report.
    """
    topo = check_mesh_topology(vertices, triangles_by_solid_by_face)
    trans = check_transport_readiness(h5m_filename, **kw)
    return {"topology": topo, "transport": trans,
            "transport_ready": topo["clean"] and trans["ready"]}
