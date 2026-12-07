use std::borrow::Cow;

use numpy::ndarray::{Array2, ArrayView, Dimension, Ix1, Ix2, Ix3};
use numpy::{AllowTypeChange, Element, IntoPyArray, PyArray1, PyArray2, PyArrayLike};
use pyo3::exceptions::PyValueError;
use pyo3::inspect::PyStaticExpr;
use pyo3::prelude::*;
use pyo3::{type_hint_identifier, type_hint_subscript, type_hint_union};
use rayon::{ThreadPool, ThreadPoolBuilder};
use tetmorph::{Cap, Remesh, SizeGrid, Smoothing};

fn invalid(error: impl ToString) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// The numpy crate gives the stub no types, so this names the one of `PyArrayLike`.
struct Given<'py, T: Element, D: Dimension>(PyArrayLike<'py, T, D, AllowTypeChange>);

impl<'a, 'py, T, D> FromPyObject<'a, 'py> for Given<'py, T, D>
where
    T: Element + 'py,
    D: Dimension + 'py,
    Vec<T>: FromPyObject<'a, 'py>,
{
    type Error = PyErr;

    const INPUT_TYPE: PyStaticExpr = type_hint_identifier!("numpy.typing", "ArrayLike");

    fn extract(given: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        given.extract().map(Self)
    }
}

/// The values with the last index changing fastest, whatever the layout of the array is.
fn in_order<'a, T: Copy, D: Dimension>(view: ArrayView<'a, T, D>) -> Cow<'a, [T]> {
    view.to_slice().map_or_else(|| view.iter().copied().collect(), Cow::Borrowed)
}

impl<T: Element + Copy, D: Dimension> Given<'_, T, D> {
    fn values(&self) -> Cow<'_, [T]> {
        in_order(self.0.as_array())
    }
}

impl<T: Element + Copy> Given<'_, T, Ix2> {
    fn columns<const N: usize>(&self, name: &str) -> PyResult<()> {
        let n = self.0.as_array().ncols();
        if n == N { Ok(()) } else { Err(invalid(format!("{name} has {n} columns in place of {N}"))) }
    }
}

enum GivenCap<'py> {
    Uniform(f64),
    Grid(Given<'py, f32, Ix3>),
}

impl<'a, 'py> FromPyObject<'a, 'py> for GivenCap<'py> {
    type Error = PyErr;

    const INPUT_TYPE: PyStaticExpr = type_hint_union!(
        type_hint_identifier!("builtins", "float"),
        type_hint_identifier!("numpy.typing", "ArrayLike")
    );

    fn extract(given: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        // A number is no array with three axes, but an array of one value may pass for a number
        given.extract().map(Self::Grid).or_else(|_| given.extract().map(Self::Uniform))
    }
}

/// Names the type of the values for the stub, as `Given` does.
struct Table<'py, T, const N: usize>(Bound<'py, PyArray2<T>>);

impl<'py, T: Element, const N: usize> Table<'py, T, N> {
    fn new(py: Python<'py>, rows: Vec<[T; N]>) -> Self {
        Self(Array2::from(rows).into_pyarray(py))
    }
}

struct Column<'py>(Bound<'py, PyArray1<i32>>);

macro_rules! typed {
    ($array:ty, $inner:ty, $dtype:literal) => {
        impl<'py> IntoPyObject<'py> for $array {
            type Target = $inner;
            type Output = Bound<'py, $inner>;
            type Error = std::convert::Infallible;

            const OUTPUT_TYPE: PyStaticExpr = type_hint_subscript!(
                type_hint_identifier!("numpy.typing", "NDArray"),
                type_hint_identifier!("numpy", $dtype)
            );

            fn into_pyobject(self, _: Python<'py>) -> Result<Self::Output, Self::Error> {
                Ok(self.0)
            }
        }
    };
}

typed!(Table<'py, f64, 3>, PyArray2<f64>, "float64");
typed!(Table<'py, i32, 3>, PyArray2<i32>, "int32");
typed!(Table<'py, i32, 4>, PyArray2<i32>, "int32");
typed!(Column<'py>, PyArray1<i32>, "int32");

type Arrays<'py> = (Table<'py, f64, 3>, Table<'py, i32, 4>, Column<'py>, Table<'py, i32, 3>, Column<'py>);

/// A tetrahedral mesh with a tag for each tetrahedron, and triangles that stay as they are.
///
/// The faces between tetrahedra of different tags, the faces on the outside and the given triangles keep their
/// vertices, and remeshing leaves those where they are. Results do not depend on the number of threads.
///
/// Parameters
/// ----------
/// points : (n, 3) array of float
///     The positions of the vertices.
/// tets : (m, 4) array of int
///     The vertices of the tetrahedra, numbered from 0, in either orientation.
/// tags : (m,) array of int
///     The tag of each tetrahedron.
/// triangles : (k, 3) array of int
///     Triangles that stay. Each has to be a face of a tetrahedron.
/// triangle_tags : (k,) array of int
///     The tag of each triangle.
/// threads : int, optional
///     The number of threads to work with. As many as there are cores by default.
#[pyclass(module = "tetmorph")]
struct Mesh {
    mesh: tetmorph::Mesh,
    pool: ThreadPool,
}

#[pymethods]
impl Mesh {
    #[new]
    #[pyo3(signature = (points, tets, tags, triangles, triangle_tags, threads=None))]
    fn new(
        py: Python<'_>,
        points: Given<'_, f64, Ix2>,
        tets: Given<'_, u32, Ix2>,
        tags: Given<'_, i32, Ix1>,
        triangles: Given<'_, u32, Ix2>,
        triangle_tags: Given<'_, i32, Ix1>,
        threads: Option<usize>,
    ) -> PyResult<Self> {
        points.columns::<3>("points")?;
        tets.columns::<4>("tets")?;
        triangles.columns::<3>("triangles")?;
        let (points, tets, triangles) = (points.values(), tets.values(), triangles.values());
        let (points, tets, triangles) = (points.as_chunks().0, tets.as_chunks().0, triangles.as_chunks().0);
        let (tags, triangle_tags) = (tags.values(), triangle_tags.values());
        let pool = ThreadPoolBuilder::new().num_threads(threads.unwrap_or(0)).build().map_err(invalid)?;
        let mesh = py.detach(|| pool.install(|| tetmorph::Mesh::new(points, tets, &tags, triangles, &triangle_tags)));
        Ok(Self { mesh: mesh.map_err(invalid)?, pool })
    }

    /// Split, merge, swap and move tetrahedra until no single such change makes their edges fit the sizes better, or
    /// with the same fit gives them a better shape. Another call with the same arguments changes nothing.
    ///
    /// The size at a vertex of a triangle is the mean length of the edges of the triangles there, but at least 0.3 of
    /// the cap. Away from the triangles, sizes grow with the distance, up to the cap.
    ///
    /// Parameters
    /// ----------
    /// cap : float or 3D array of float, optional
    ///     The largest length of edges, everywhere or at each voxel of a grid. Unlimited by default.
    /// affine : (4, 4) or (3, 4) array of float, optional
    ///     The transformation from the indices of a voxel of the grid to the position of its center.
    /// gradation : float
    ///     How much sizes grow per unit of length away from the triangles, as the hgradreq of mmg.
    /// insert : bool
    ///     Whether vertices may be added and removed. If not, they only move, and tetrahedra only swap.
    #[pyo3(signature = (cap=None, affine=None, *, gradation=2.3, insert=true))]
    fn remesh(
        &mut self,
        py: Python<'_>,
        cap: Option<GivenCap<'_>>,
        affine: Option<Given<'_, f64, Ix2>>,
        gradation: f64,
        insert: bool,
    ) -> PyResult<()> {
        let values;
        let cap = match &cap {
            None => Cap::None,
            Some(GivenCap::Uniform(size)) => Cap::Uniform(*size),
            Some(GivenCap::Grid(given)) => {
                let affine = affine.as_ref().ok_or_else(|| invalid("a cap on a grid needs its affine"))?;
                let affine = affine.0.as_array();
                if !matches!(affine.dim(), (3 | 4, 4)) {
                    return Err(invalid("affine is not a (4, 4) or (3, 4) array"));
                }
                let grid = given.0.as_array();
                let (x, y, z) = grid.dim();
                // With the first index changing fastest, which is how the array is stored if it is in Fortran order
                values = in_order(grid.reversed_axes());
                let affine = std::array::from_fn(|r| std::array::from_fn(|c| affine[[r, c]]));
                Cap::Grid(SizeGrid { values: &values, shape: [x, y, z], affine })
            }
        };
        let options = Remesh { cap, gradation, insert };
        let (mesh, pool) = (&mut self.mesh, &self.pool);
        py.detach(|| pool.install(|| mesh.remesh(&options))).map_err(invalid)
    }

    /// Smooth the triangles with the steps of Taubin. Their vertices move, the other vertices stay.
    ///
    /// Parameters
    /// ----------
    /// steps : int
    ///     The number of steps.
    /// step : float
    ///     How far a step moves vertices towards the center of their neighbors on the triangles, as a part of the way.
    ///     The step back out that follows is 1.05 times as long.
    /// tags : sequence of int, optional
    ///     Only the vertices of triangles with these tags move. Those of all triangles by default.
    /// min_quality : float
    ///     A step leaves no tetrahedron with a lower quality, the volume over the cubed root mean square edge length,
    ///     1 for a regular tetrahedron: the vertices of such tetrahedra go back to where they were before the step.
    #[pyo3(signature = (steps, step=0.3, tags=None, min_quality=0.1))]
    fn smooth_surfaces(
        &mut self,
        py: Python<'_>,
        steps: usize,
        step: f64,
        tags: Option<Vec<i32>>,
        min_quality: f64,
    ) -> PyResult<()> {
        let options = Smoothing { steps, step, tags: tags.as_deref(), min_quality };
        let (mesh, pool) = (&mut self.mesh, &self.pool);
        py.detach(|| pool.install(|| mesh.smooth_surfaces(&options))).map_err(invalid)
    }

    /// The mesh as it is now.
    ///
    /// Returns
    /// -------
    /// points : (n, 3) array of float64
    /// tets : (m, 4) array of int32
    ///     With a positive volume. Vertices are numbered from 0.
    /// tags : (m,) array of int32
    /// triangles : (k, 3) array of int32
    ///     The triangles that the mesh was made with, in the same order and orientation.
    /// triangle_tags : (k,) array of int32
    fn arrays<'py>(&self, py: Python<'py>) -> Arrays<'py> {
        let (mesh, pool) = (&self.mesh, &self.pool);
        let now = py.detach(|| pool.install(|| mesh.arrays()));
        // No mesh has more vertices than a signed number counts
        let signed = |v: u32| v as i32;
        (
            Table::new(py, now.points),
            Table::new(py, now.tets.into_iter().map(|t| t.map(signed)).collect()),
            Column(now.tags.into_pyarray(py)),
            Table::new(py, now.triangles.into_iter().map(|t| t.map(signed)).collect()),
            Column(now.triangle_tags.into_pyarray(py)),
        )
    }
}

#[pymodule(name = "_tetmorph")]
mod bindings {
    #[pymodule_export]
    use super::Mesh;

    #[pymodule_export]
    #[allow(non_upper_case_globals)]
    const __version__: &str = env!("CARGO_PKG_VERSION");
}
