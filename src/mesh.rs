use std::fmt;

use rayon::prelude::*;

use crate::adjacency::Link;
use crate::geom::{Point, det};
use crate::improve::adapt;
use crate::size::{Largest, Sizes};
use crate::store::{Compact, Store};
use crate::surface::smooth;

/// The largest size of tets at every position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cap<'a> {
    /// Sizes are only limited by how far away the triangles are.
    None,
    /// The same everywhere. Positive and finite.
    Uniform(f64),
    /// From a grid.
    Grid(SizeGrid<'a>),
}

/// Sizes on a grid of voxels, as an image holds values, and linear between the centers of the voxels. Positions outside
/// the grid take the size at the nearest place on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SizeGrid<'a> {
    /// The size at each voxel, with the first index changing fastest. Each is positive and finite.
    pub values: &'a [f32],
    /// The number of voxels along each axis.
    pub shape: [usize; 3],
    /// The first three rows of the affine transformation from the indices of a voxel to the position of its center.
    pub affine: [[f64; 4]; 3],
}

/// How to remesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Remesh<'a> {
    /// The largest size of tets.
    pub cap: Cap<'a>,
    /// How much sizes grow per unit of length away from the triangles, as mmg's `hgradreq`. At least 1 and finite.
    pub gradation: f64,
    /// Whether vertices may be added and removed. If not, they only move, and tets only swap.
    pub insert: bool,
}

impl Default for Remesh<'_> {
    fn default() -> Self {
        Self { cap: Cap::None, gradation: 2.3, insert: true }
    }
}

/// How to smooth triangles, with the steps of Taubin (1995).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Smoothing<'a> {
    /// The number of steps.
    pub steps: usize,
    /// How far each step moves vertices towards the center of their neighbors on the triangles, as a part of the way.
    /// The step back out that follows is 1.05 times as long. Finite.
    pub step: f64,
    /// Only the vertices of triangles with these tags move, or those of all if there are none.
    pub tags: Option<&'a [i32]>,
    /// A step leaves no tet with a lower quality, the volume over the cubed root mean square edge length, 1 for a
    /// regular tet: the vertices of such tets go back to where they were before the step. Above 0 and at most 1.
    pub min_quality: f64,
}

impl Default for Smoothing<'_> {
    fn default() -> Self {
        Self { steps: 1, step: 0.3, tags: None, min_quality: 0.1 }
    }
}

/// The arrays of a mesh. Vertices are numbered from 0.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Arrays {
    /// The positions of the vertices, in an order that has neighbors close to each other.
    pub points: Vec<[f64; 3]>,
    /// The vertices of the tets, with a positive volume, in an order that has neighbors close to each other.
    pub tets: Vec<[u32; 4]>,
    /// The tags of the tets.
    pub tags: Vec<i32>,
    /// The vertices of the triangles that the mesh was made with, in the same order and orientation.
    pub triangles: Vec<[u32; 3]>,
    /// The tags of the triangles.
    pub triangle_tags: Vec<i32>,
}

/// A tetrahedral mesh with a tag for each tet, and triangles that stay as they are.
///
/// The faces between tets of different tags, the faces on the outside and the given triangles keep their vertices, and
/// remeshing leaves those where they are, so each tag keeps its volume and every tet the tag of the region it is in.
/// Results do not depend on the number of threads. Everything runs on the [`rayon`] thread pool that it is called in.
///
/// ```
/// use tetmorph::{Cap, Mesh, Remesh};
///
/// // Eight tets around the center of an octahedron, the upper half with one tag and the lower half with another
/// let mut points = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]];
/// points.extend([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0; 3]]);
/// let tets: Vec<[u32; 4]> = (0..4).flat_map(|i| [[i, (i + 1) % 4, 4, 6], [i, (i + 1) % 4, 5, 6]]).collect();
/// let tags: Vec<i32> = (0..8).map(|t| 1 + t % 2).collect();
/// // The triangles between the halves, with a tag of their own
/// let triangles: Vec<[u32; 3]> = (0..4).map(|i| [i, (i + 1) % 4, 6]).collect();
/// let mut mesh = Mesh::new(&points, &tets, &tags, &triangles, &[12; 4])?;
/// mesh.remesh(&Remesh { cap: Cap::Uniform(0.4), ..Remesh::default() })?;
/// let now = mesh.arrays();
/// assert!(now.tets.len() > 8);
/// assert_eq!(now.triangles[0].map(|v| now.points[v as usize]), [points[0], points[1], points[6]]);
/// # Ok::<(), tetmorph::Error>(())
/// ```
#[derive(Debug)]
pub struct Mesh {
    store: Store,
    triangles: Vec<[u32; 3]>,
    triangle_tags: Vec<i32>,
}

impl Mesh {
    /// A mesh of tets, in either orientation, with a tag each, and triangles with a tag each. Every triangle has to be
    /// a face of a tet.
    pub fn new(
        points: &[[f64; 3]],
        tets: &[[u32; 4]],
        tags: &[i32],
        triangles: &[[u32; 3]],
        triangle_tags: &[i32],
    ) -> Result<Self, Error> {
        if triangle_tags.len() != triangles.len() {
            return Err(Error::TriangleTagCount { triangles: triangles.len(), tags: triangle_tags.len() });
        }
        let (store, index) = Store::build(points, tets, tags, triangles)?;
        let triangles = triangles.par_iter().map(|f| f.map(|v| index[v as usize])).collect();
        Ok(Self { store, triangles, triangle_tags: triangle_tags.to_vec() })
    }

    /// Splits, merges, swaps and moves tets until no single such change makes their edges fit the sizes better, or
    /// with the same fit gives them a better shape. Another call with the same options changes nothing.
    ///
    /// The size at a vertex of a triangle is the mean length of the edges of the triangles there, but at least 0.3 of
    /// the cap. Away from the triangles sizes grow with the distance, up to the cap. Tets with a quality below 0.2, the
    /// volume over the cubed root mean square edge length, are made better first, whatever that does to edges.
    ///
    /// # Panics
    ///
    /// If the mesh grows to 2^29 tets.
    pub fn remesh(&mut self, options: &Remesh) -> Result<(), Error> {
        let Some(largest) = Largest::new(&options.cap) else {
            return Err(Error::InvalidOption { name: "cap" });
        };
        if !(options.gradation >= 1.0 && options.gradation.is_finite()) {
            return Err(Error::InvalidOption { name: "gradation" });
        }
        let sizes = Sizes::new(&self.store, largest, options.gradation);
        adapt(&mut self.store, &sizes, options.insert);
        Ok(())
    }

    /// Smooths the triangles. Their vertices move, the other vertices stay, and no tet gets worse than the smallest
    /// quality allows.
    pub fn smooth_surfaces(&mut self, options: &Smoothing) -> Result<(), Error> {
        if !options.step.is_finite() {
            return Err(Error::InvalidOption { name: "step" });
        }
        if !(options.min_quality > 0.0 && options.min_quality <= 1.0) {
            return Err(Error::InvalidOption { name: "min_quality" });
        }
        smooth(&self.store, &self.triangles, &self.triangle_tags, options);
        Ok(())
    }

    /// The mesh as it is now.
    pub fn arrays(&self) -> Arrays {
        let Compact { points, tets, tags, index } = self.store.compact();
        Arrays {
            points,
            tets,
            tags,
            triangles: self.triangles.par_iter().map(|f| f.map(|v| index[v as usize])).collect(),
            triangle_tags: self.triangle_tags.clone(),
        }
    }
}

/// What makes a mesh or the options unusable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// There is not exactly one tag for each tet.
    TagCount {
        /// The number of tets.
        tets: usize,
        /// The number of tags.
        tags: usize,
    },
    /// The tet has a vertex that does not exist.
    VertexOutOfRange {
        /// The index of the tet.
        tet: usize,
    },
    /// The tet has a vertex more than once.
    RepeatedVertex {
        /// The index of the tet.
        tet: usize,
    },
    /// The vertex has a coordinate that is infinite or not a number.
    NotFinite {
        /// The index of the vertex.
        vertex: usize,
    },
    /// The tet has no volume.
    Degenerate {
        /// The index of the tet.
        tet: usize,
    },
    /// The tet has a face that more than one other tet has too.
    NonManifoldFace {
        /// The index of the tet.
        tet: usize,
    },
    /// The tet is on the same side of a face as another one with that face.
    Folded {
        /// The index of the tet.
        tet: usize,
    },
    /// There are too many elements for 32 bit numbers.
    TooLarge,
    /// There is not exactly one tag for each triangle.
    TriangleTagCount {
        /// The number of triangles.
        triangles: usize,
        /// The number of tags.
        tags: usize,
    },
    /// The triangle is not a face of a tet of the mesh.
    TriangleNotInMesh {
        /// The index of the triangle.
        triangle: usize,
    },
    /// The option with this name is out of its range.
    InvalidOption {
        /// The name of the field.
        name: &'static str,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TagCount { tets, tags } => write!(f, "{tets} tets have {tags} tags"),
            Self::VertexOutOfRange { tet } => {
                write!(f, "tet {tet} has a vertex that does not exist")
            }
            Self::RepeatedVertex { tet } => write!(f, "tet {tet} has a vertex more than once"),
            Self::NotFinite { vertex } => {
                write!(f, "vertex {vertex} has a coordinate that is not finite")
            }
            Self::Degenerate { tet } => write!(f, "tet {tet} has no volume"),
            Self::NonManifoldFace { tet } => {
                write!(f, "tet {tet} has a face that more than two tets have")
            }
            Self::Folded { tet } => write!(f, "tet {tet} overlaps another one with the same face"),
            Self::TooLarge => f.write_str("the mesh has too many elements"),
            Self::TriangleTagCount { triangles, tags } => write!(f, "{triangles} triangles have {tags} tags"),
            Self::TriangleNotInMesh { triangle } => write!(f, "triangle {triangle} is not a face of the mesh"),
            Self::InvalidOption { name } => write!(f, "the option {name} is out of its range"),
        }
    }
}

impl std::error::Error for Error {}

pub(crate) fn validate(points: &[Point], tets: &[[u32; 4]], tags: &[i32]) -> Result<(), Error> {
    if tags.len() != tets.len() {
        return Err(Error::TagCount { tets: tets.len(), tags: tags.len() });
    }
    // Leaves room to grow
    let most = Link::MAX_TETS as usize / 2;
    if tets.len() > most || points.len() > most {
        return Err(Error::TooLarge);
    }
    if let Some(vertex) = points.par_iter().position_first(|p| p.iter().any(|c| !c.is_finite())) {
        return Err(Error::NotFinite { vertex });
    }
    let problem = tets.par_iter().enumerate().find_map_first(|(tet, v)| {
        if v.iter().any(|&i| i as usize >= points.len()) {
            Some(Error::VertexOutOfRange { tet })
        } else if (1..4).any(|i| v[..i].contains(&v[i])) {
            Some(Error::RepeatedVertex { tet })
        } else {
            (det(v.map(|i| points[i as usize])) == 0.0).then_some(Error::Degenerate { tet })
        }
    });
    problem.map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::tests::TetMesh;

    fn two_tets() -> TetMesh {
        TetMesh {
            points: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0; 3]],
            tets: vec![[0, 1, 2, 3], [4, 1, 2, 3]],
            tags: vec![1, 2],
        }
    }

    fn check(mesh: &TetMesh) -> Result<(), Error> {
        validate(&mesh.points, &mesh.tets, &mesh.tags)
    }

    fn error_after(change: fn(&mut TetMesh)) -> Error {
        let mut mesh = two_tets();
        change(&mut mesh);
        check(&mesh).unwrap_err()
    }

    #[test]
    fn a_proper_mesh_is_valid() {
        assert_eq!(check(&two_tets()), Ok(()));
        assert_eq!(check(&TetMesh::default()), Ok(()));
    }

    #[test]
    fn problems_come_with_where_they_are() {
        assert_eq!(error_after(|m| m.tags.truncate(1)), Error::TagCount { tets: 2, tags: 1 });
        assert_eq!(error_after(|m| m.tets[1][2] = 5), Error::VertexOutOfRange { tet: 1 });
        assert_eq!(error_after(|m| m.tets[1][2] = 1), Error::RepeatedVertex { tet: 1 });
        assert_eq!(error_after(|m| m.points[2][1] = f64::NAN), Error::NotFinite { vertex: 2 });
        assert_eq!(error_after(|m| m.points[4] = m.points[3]), Error::Degenerate { tet: 1 });
    }
}
