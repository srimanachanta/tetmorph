//! Remeshing of tetrahedral meshes with tags, in parallel and with results that do not depend on the number of threads.

#![warn(missing_docs)]

mod adjacency;
mod buckets;
mod collapse;
mod engine;
mod geom;
mod improve;
mod insert;
mod mesh;
mod order;
mod shift;
mod size;
mod store;
mod surface;
mod swap;

pub use mesh::{Arrays, Cap, Error, Mesh, Remesh, SizeGrid, Smoothing};
