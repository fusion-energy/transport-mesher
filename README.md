# transport-mesher

[![CI](https://github.com/fusion-energy/transport-mesher/actions/workflows/ci.yml/badge.svg)](https://github.com/fusion-energy/transport-mesher/actions/workflows/ci.yml)

Meshes CAD for Monte Carlo particle transport: watertight triangles to track
particles on, and tetrahedra to tally on.

This is a performant, accurate and low RAM usage permissively licensed mesher,
distributed as a Rust crate with a Python package on top, originally made for
[cad_to_dagmc](https://github.com/fusion-energy/cad_to_dagmc) (DAGMC geometry for OpenMC and other codes) and for [YAMC](https://github.com/fusion-energy/yamc-and-yani).
Now released as a separate Python package and Rust crate in case it is useful for
others.

- **Watertight surfaces.** Each edge is discretised once and shared by its faces,
  and a face between two solids is meshed once for both.
- **Exact tets.** A solid's tets fill its surface to rounding error, meet the tets
  of the solids it touches face to face, and are all positively oriented.
- **Volumes kept.** The facets of a curved solid enclose its CAD volume, so its
  mass is right at coarse tolerances too.
- **Few settings.** A tolerance for a surface mesh or an edge length for tets, set
  solid by solid. Faces that fold and thin walls that cross themselves are
  refined automatically.
- **Pure Rust.** Imprinting, which makes touching solids share faces, was added to
  [springrep](https://github.com/springcraft-ai/springrep) for this mesher, so that
  no C++ CAD kernel is needed. Everything from the STEP file to the tets is Rust,
  and also builds for WebAssembly and runs in [Pyodide](https://pyodide.org).
- **Nothing else to install.** The Python package reads STEP files with
  springrep, a Rust CAD kernel compiled into it, and takes CadQuery assemblies if
  you have CadQuery. In the Rust crate springrep is optional: without it, the
  crate takes curves, surfaces or points.

## Python

```bash
pip install transport-mesher
```

```python
import cadquery as cq
from transport_mesher.cad import SolidConfig, mesh_assembly

assembly = cq.Assembly()
assembly.add(cq.Workplane().cylinder(10, 3), name="fuel")
assembly.add(cq.Workplane().circle(5).circle(3).extrude(10)
             .translate((0, 0, -5)), name="water")

result = mesh_assembly(
    assembly,
    solid_config=[
        SolidConfig("fuel", target_edge_length=1.0),  # triangles and tets
        SolidConfig("water", tolerance=0.05),         # triangles only
    ],
)

result["vertices"]                    # [[x, y, z], ...]
result["triangles_by_solid_by_face"]  # {solid: {face: [[a, b, c], ...]}}
result["material_tags"]               # ["fuel", "water"]
result["tet_data"][1]["tetrahedra"]   # [[a, b, c, d], ...] of solid 1
```

In walls much thinner than `target_edge_length` the edges are made shorter, as the
tetrahedra would be flat otherwise.

`transport_mesher.cad.mesh_step` does the same for a STEP file, given its path or
its bytes, with every length in centimetres unless `length_unit` says otherwise.
`mesh_shape` does it for a single CadQuery shape. To write a DAGMC file, pass the
first three to `cad_to_dagmc.vertices_to_h5m`, as the scripts in
[examples/python](examples/python) do.

## Rust

```bash
cargo add transport-mesher                 # the mesher alone
cargo add transport-mesher --features cad  # and the STEP reader
```

The [crate's documentation](https://docs.rs/transport-mesher) lists its entry
points: `mesher` for faces, `volume` for tets, `overlap` and `self_intersection`
for checking surfaces. The `cad` feature adds `cad`, which reads, imprints and
meshes STEP files with springrep. Progress goes to the `log` crate.

## Threads and imprinting

`mesh_assembly` imprints the assembly first, so that touching solids share faces.

- `imprint`: `"partial"` (the default) makes solids share the faces where they
  touch. `"full"` is for faces that coincide whole, and does not split faces that
  coincide in part. `None` does what `"partial"` does and also tests every pair
  of solids for shared material. `False` skips the imprint and gives each solid a
  surface of its own, for transport that tracks solids separately. DAGMC needs the
  imprint. The result then also has what such transport needs: `overlaps`,
  `contact_tolerance`, and `separated`, the pairs of solids closer than that which
  do not touch in the CAD.
- `imprint_threads` and `mesh_threads`: `"all"` (the default) or a number. Fewer
  threads use less memory. The mesh is the same on any number.

## Checking CAD for overlaps

DAGMC needs every point to belong to exactly one volume, so two solids that
share material are invalid however well they mesh. Meshing raises
`OverlappingSolidsError` for them, with how much they share and where. It works
that out exactly for the solids whose meshes overlap, whatever `check` is. With
`imprint=False` the mesh is returned, and its `overlaps` lists those pairs.

A surface that still crosses itself after being meshed again finer raises
`MeshFidelityError`, unless `imprint=False` or `check=False`.

`check_cad_overlaps` works it out for every pair of solids whose bounding boxes
meet, without meshing them:

```python
from transport_mesher.cad import check_cad_overlaps

report = check_cad_overlaps(assembly)
print(report)
```

```text
Checking 1 solid pair(s) whose bounding boxes overlap...
  found: 'steel' and 'water' overlap by 100 cm³ along a contact surface (0.020% of 'steel', 0.1% of 'water'): a layer about 0.01 cm thick, spanning 100 x 100 x 0.01 cm around (0, 0, -0.005)
Done in 0.0 min: 1 overlapping, 0 failed, 0 unchecked.
```

`report.overlaps` lists each pair as a `CadOverlap` (`name_a`, `name_b`,
`shared` in cm³, `thickness`, `box`, `is_contact_layer`), largest first, and
`report.clean` is true only when every pair was checked and none overlaps.

It is slow for large curved solids. To spend the time where it matters:

- `solids=["blanket_3"]` checks only the pairs involving those solids, for a
  suspect or to split the check across runs;
- `max_seconds=600` stops starting new pairs after that long, and the report
  counts the pairs it did not reach;
- each overlap is printed as soon as it is found.

Compare an overlap's `thickness` with the meshing tolerance: a layer far
thinner than the faceting does not change transport, while one
solid sunk into another does. The fix is in the CAD: boolean-subtract one solid
from the other (`b = b.cut(a)`), or move a face that was pressed into its
neighbour back to the contact.

## CadQuery

`mesh_assembly` and `mesh_shape` have CadQuery write the model as STEP. Its STEP
writer leaves out, without saying so, every face that has an offset curve for an
edge ([OCCT#1968](https://github.com/Open-Cascade-SAS/OCCT/issues/1968)), so parts
that would lose faces are converted to splines first. `mesh_step` cannot tell that
a file has lost faces that way.

## Development

```bash
cargo test
maturin develop --release
pytest tests/test_mesh_shape.py
```

The Python tests also need [model_benchmark_zoo](https://github.com/fusion-energy/model_benchmark_zoo)
and OpenMC; [ci.yml](.github/workflows/ci.yml) shows how to install them and which
suites run on a pull request. A release tagged `X.Y.Z` publishes that version to
PyPI, as wheels and source, and crates.io.

## Licence

MIT or Apache-2.0, at your option.
