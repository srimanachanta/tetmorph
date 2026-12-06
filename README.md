# tetmorph

Deterministic, parallel remeshing of tetrahedral meshes with tags, as a Rust library and a Python package.

A mesh has a tag for each tet and triangles that stay: the faces between tets of different tags, the faces on the outside
and any other faces that are given keep their vertices where they are. `remesh` splits, merges, swaps and moves the tets
between them until no single such change makes their edges fit the sizes better, or with the same fit gives them a better
shape. `smooth_surfaces` smooths the triangles with the steps of Taubin while no tet gets worse than a given quality.
Results do not depend on the number of threads, and remeshing a mesh again changes nothing.

Sizes follow the triangles. At a vertex of a triangle the size is the mean length of the edges of the triangles there,
away from them it grows with the distance, and a cap limits it everywhere.

## Python

```python
import tetmorph

mesh = tetmorph.Mesh(points, tets, tags, triangles, triangle_tags)
mesh.remesh(cap, affine)             # a 3D array of the largest edge lengths, or one number, or nothing
mesh.smooth_surfaces(10, step=0.3)
mesh.remesh(cap, affine)
points, tets, tags, triangles, triangle_tags = mesh.arrays()
```

Build a wheel with `maturin build --release`. The stub `python/tetmorph/_tetmorph.pyi` is generated: after a change to
the bindings, run `maturin generate-stubs --out python` with the oldest Python that is supported.

## Rust

```rust
use tetmorph::{Cap, Mesh, Remesh, Smoothing};

let mut mesh = Mesh::new(&points, &tets, &tags, &triangles, &triangle_tags)?;
let options = Remesh { cap: Cap::Uniform(2.0), ..Remesh::default() };
mesh.remesh(&options)?;
mesh.smooth_surfaces(&Smoothing { steps: 10, ..Smoothing::default() })?;
mesh.remesh(&options)?;
let now = mesh.arrays();
```

Licensed under Apache-2.0.
