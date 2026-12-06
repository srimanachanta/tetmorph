from _typeshed import SupportsGetItem
from numpy import float64, int32
from numpy.typing import ArrayLike, NDArray
from typing import Final, SupportsFloat, SupportsIndex, final

__all__ = ["__version__", "Mesh"]

__version__: Final[str]

@final
class Mesh:
    """
    A tetrahedral mesh with a tag for each tetrahedron, and triangles that stay as they are.

    The faces between tetrahedra of different tags, the faces on the outside and the given triangles keep their
    vertices, and remeshing leaves those where they are. Results do not depend on the number of threads.

    Parameters
    ----------
    points : (n, 3) array of float
        The positions of the vertices.
    tets : (m, 4) array of int
        The vertices of the tetrahedra, numbered from 0, in either orientation.
    tags : (m,) array of int
        The tag of each tetrahedron.
    triangles : (k, 3) array of int
        Triangles that stay. Each has to be a face of a tetrahedron.
    triangle_tags : (k,) array of int
        The tag of each triangle.
    threads : int, optional
        The number of threads to work with. As many as there are cores by default.
    """
    def __new__(cls, /, points: ArrayLike, tets: ArrayLike, tags: ArrayLike, triangles: ArrayLike, triangle_tags: ArrayLike, threads: SupportsIndex | None = None) -> Mesh: ...
    def arrays(self, /) -> tuple[NDArray[float64], NDArray[int32], NDArray[int32], NDArray[int32], NDArray[int32]]:
        """
        The mesh as it is now.

        Returns
        -------
        points : (n, 3) array of float64
        tets : (m, 4) array of int32
            With a positive volume. Vertices are numbered from 0.
        tags : (m,) array of int32
        triangles : (k, 3) array of int32
            The triangles that the mesh was made with, in the same order and orientation.
        triangle_tags : (k,) array of int32
        """
    def remesh(self, /, cap: float | ArrayLike | None = None, affine: ArrayLike | None = None, *, gradation: SupportsFloat | SupportsIndex = 2.3, insert: bool = True) -> None:
        """
        Split, merge, swap and move tetrahedra until no single such change makes their edges fit the sizes better, or
        with the same fit gives them a better shape. Another call with the same arguments changes nothing.

        The size at a vertex of a triangle is the mean length of the edges of the triangles there, but at least 0.3 of
        the cap. Away from the triangles, sizes grow with the distance, up to the cap.

        Parameters
        ----------
        cap : float or 3D array of float, optional
            The largest length of edges, everywhere or at each voxel of a grid. Unlimited by default.
        affine : (4, 4) or (3, 4) array of float, optional
            The transformation from the indices of a voxel of the grid to the position of its center.
        gradation : float
            How much sizes grow per unit of length away from the triangles, as the hgradreq of mmg.
        insert : bool
            Whether vertices may be added and removed. If not, they only move, and tetrahedra only swap.
        """
    def smooth_surfaces(self, /, steps: SupportsIndex, step: SupportsFloat | SupportsIndex = 0.3, tags: SupportsGetItem[int, SupportsIndex] | None = None, min_quality: SupportsFloat | SupportsIndex = 0.1) -> None:
        """
        Smooth the triangles with the steps of Taubin. Their vertices move, the other vertices stay.

        Parameters
        ----------
        steps : int
            The number of steps.
        step : float
            How far a step moves vertices towards the center of their neighbors on the triangles, as a part of the way.
            The step back out that follows is 1.05 times as long.
        tags : sequence of int, optional
            Only the vertices of triangles with these tags move. Those of all triangles by default.
        min_quality : float
            A step leaves no tetrahedron with a lower quality, the volume over the cubed root mean square edge length,
            1 for a regular tetrahedron: the vertices of such tetrahedra go back to where they were before the step.
        """
