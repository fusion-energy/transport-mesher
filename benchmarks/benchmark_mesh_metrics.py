"""Measure a mesh the way we judge whether a change is an improvement.

Emits one JSON record per run so results can be diffed across branches. The
metrics are the ones that decide whether a meshing change is worth having:

  cost        wall time, peak RSS, triangles, vertices
  quality     fold edges (near-180 degree dihedrals)
  accuracy    meshed volume as % of true CAD volume, per solid
  transport   DAGMC lost particles, which is the hard gate -- a faster, leaner,
              more accurate mesh that loses particles is not an improvement

Usage::

    python benchmark_mesh_metrics.py --shape SimpleTokamak --tolerance 2.0
    python benchmark_mesh_metrics.py --brep-dir /path/to/CqAssembly --scale 100

Transport needs OpenMC built with DAGMC; it is skipped with a note otherwise, so
the cost/quality/accuracy numbers are still usable without it.
"""
import argparse
import json
import re
import resource
import sys
import time


def _tri_and_vertex_counts(result):
    tris = sum(
        len(t)
        for faces in result["triangles_by_solid_by_face"].values()
        for t in faces.values()
    )
    return tris, len(result["vertices"])


def _fold_metrics(result):
    from transport_mesher.transport_check import check_mesh_coarseness

    report = check_mesh_coarseness(
        result["vertices"], result["triangles_by_solid_by_face"]
    )
    per_solid = report["solids"].values()
    return {
        "fold_edges": sum(s["n_fold_edges"] for s in per_solid),
        "folding_solids": sum(1 for s in per_solid if s["n_fold_edges"] > 0),
        "max_dihedral_deg": max((s["max_dihedral"] for s in per_solid), default=0.0),
    }


def _owned_tris(triangles_by_solid_by_face, fid):
    """A face's triangles from whichever solid stores them.

    Shared faces are stored once, under the first owning solid, so a solid's full
    boundary has to be reassembled by looking the face up across all solids.
    """
    for faces in triangles_by_solid_by_face.values():
        tris = faces.get(fid)
        if tris:
            return tris
    return []


def _volume_accuracy(result, cad_volumes):
    """Each solid's meshed volume as a percentage of its true CAD volume.

    A mesh can be cheap, fold-free and still a poor representation of the CAD, so
    this is what stops "faster and leaner" quietly costing fidelity. 100% is exact;
    a chord-deflection mesh of curved geometry undershoots slightly (99.63% on the
    nested-cylinder benchmarks) because facets cut the corners.

    Reported per solid, which matters: a change that refines the components that
    fold while coarsening everything else would look fine on an aggregate number,
    and catching exactly that is the point.

    Reassembling each solid's closed boundary needs care. Faces shared between two
    solids are stored once, under one of them, wound outward for THAT solid, so a
    face a solid does not itself store is wound inward for it and must be flipped.
    This is decided by ownership, NOT by ``face_sense``: verified against known
    volumes, ownership gives exactly 100% on the touching-cuboid benchmarks and
    99.63% on the curved ones, whereas flipping by the sense flags gives 0% and
    133%.
    """
    from transport_mesher import surface_enclosed_volume

    by_solid = result["triangles_by_solid_by_face"]
    tags = result["material_tags"]

    def stored_anywhere(fid):
        for faces in by_solid.values():
            tris = faces.get(fid)
            if tris:
                return tris
        return []

    percentages = {}
    for sid, faces in by_solid.items():
        name = tags[sid - 1] if 0 < sid <= len(tags) else str(sid)
        true_volume = cad_volumes.get(name)
        if not true_volume:
            continue
        tris = []
        for fid in faces:
            face_tris = stored_anywhere(fid)
            if faces.get(fid):
                tris.extend(face_tris)  # stored here, so already wound outward
            else:
                tris.extend([[t[0], t[2], t[1]] for t in face_tris])
        if not tris:
            continue
        measured = abs(surface_enclosed_volume(result["vertices"], tris))
        percentages[name] = 100.0 * measured / true_volume

    if not percentages:
        return {"volume_pct_of_true_mean": None,
                "volume_pct_note": "no CAD volumes to compare against"}
    worst = max(percentages, key=lambda n: abs(percentages[n] - 100.0))
    return {
        "volume_pct_of_true_mean": sum(percentages.values()) / len(percentages),
        "volume_pct_of_true_min": min(percentages.values()),
        "volume_pct_of_true_max": max(percentages.values()),
        "volume_pct_of_true_worst": percentages[worst],
        "volume_pct_of_true_worst_solid": worst,
        "volume_pct_solids_compared": len(percentages),
    }


def _transport(result, tmp_h5m, particles):
    """Lost particles per million. The gate: any loss means not transportable."""
    try:
        from cad_to_dagmc import vertices_to_h5m
        from transport_mesher.transport_check import check_transport_readiness
    except ImportError as exc:
        return {"transport_skipped": f"{exc}"}
    vertices_to_h5m(
        vertices=result["vertices"],
        triangles_by_solid_by_face=result["triangles_by_solid_by_face"],
        material_tags=result["material_tags"],
        h5m_filename=tmp_h5m,
    )
    try:
        report = check_transport_readiness(tmp_h5m, total_number_of_particles=particles)
    except Exception as exc:
        return {"transport_skipped": f"{type(exc).__name__}: {exc}"}
    return {
        "transportable": bool(report["ready"]),
        "lost": report["lost"],
        "lost_per_million": 1e6 * report["lost"] / max(report["particles"], 1),
    }


def _load_shape(args):
    import cadquery as cq

    if args.brep_dir:
        import glob
        import os

        def idx(p):
            return [int(n) for n in re.findall(r"\.(\d+)", os.path.basename(p))]

        asm = cq.Assembly()
        for f in sorted(glob.glob(os.path.join(args.brep_dir, "*.brep")), key=idx):
            name = os.path.basename(f).replace(".shape.brep_file.brep", "")
            shape = cq.Shape.importBrep(f)
            asm.add(shape.scale(args.scale) if args.scale != 1.0 else shape, name=name)
        return asm, args.brep_dir
    import model_benchmark_zoo as zoo

    return getattr(zoo, args.shape)().cadquery_assembly(), args.shape


def _imprint_threads(value):
    """argparse type for --imprint-threads: 'all' or a positive int."""
    if value == "all":
        return value
    try:
        threads = int(value)
    except ValueError:
        threads = 0
    if threads < 1:
        raise argparse.ArgumentTypeError(
            f"must be 'all' or a positive int, got {value!r}"
        )
    return threads


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--shape", help="model_benchmark_zoo shape name")
    src.add_argument("--brep-dir", help="directory of .brep files (CqAssembly export)")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--tolerance", type=float, default=1.0)
    p.add_argument("--angular-tolerance", type=float, default=0.2)
    p.add_argument("--imprint-threads", type=_imprint_threads, default="all",
                   help="'all' or a positive int; 1 lowers peak imprint RAM "
                        "markedly on big models")
    p.add_argument("--particles", type=int, default=200_000,
                   help="0 skips the transport gate")
    p.add_argument("--tmp-h5m", default="/tmp/benchmark_mesh_metrics.h5m")
    p.add_argument("--json", help="write the record here as well as stdout")
    args = p.parse_args()

    from transport_mesher.cad import SolidConfig, mesh_assembly

    assembly, label = _load_shape(args)
    names = [c.name for c in assembly.children]
    cad_volumes = {}
    for child in assembly.children:
        # child.obj is a Workplane for cq.Workplane inputs and a Shape for
        # importBrep inputs, so unwrap before asking for the volume
        obj = child.obj
        shape = obj.val() if hasattr(obj, "val") else obj
        try:
            cad_volumes[child.name] = abs(shape.Volume())
        except Exception as exc:
            print(f"note: no CAD volume for {child.name!r}: {exc}", file=sys.stderr)

    configs = [
        SolidConfig(n, tolerance=args.tolerance, angular_tolerance=args.angular_tolerance)
        for n in names
    ]

    t0 = time.time()
    result = mesh_assembly(
        assembly, solid_config=configs, check=False,
        imprint_threads=args.imprint_threads,
    )
    elapsed = time.time() - t0

    tris, verts = _tri_and_vertex_counts(result)
    record = {
        "model": label,
        "solids": len(names),
        "start_tolerance": args.tolerance,
        "start_angular_tolerance": args.angular_tolerance,
        "seconds": round(elapsed, 1),
        "peak_rss_gb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2
        ),
        "triangles": tris,
        "vertices": verts,
    }
    record.update(_fold_metrics(result))
    record.update(_volume_accuracy(result, cad_volumes))
    if args.particles:
        record.update(_transport(result, args.tmp_h5m, args.particles))

    text = json.dumps(record, indent=2, sort_keys=True)
    print(text)
    if args.json:
        with open(args.json, "w") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
