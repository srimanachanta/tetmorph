import ast
import inspect
import itertools
from importlib import metadata, resources

import numpy as np
import pytest
import tetmorph


def block(n=6, jitter=0.25, seed=1):
    """A block of n cubes along each axis, each split into six tets, with the tag 1 in one half and 2 in the other, and
    the triangles between the halves and on the outside."""
    side = n + 1
    index = np.arange(side**3).reshape(side, side, side)
    points = np.stack(np.meshgrid(*[np.arange(side, dtype=float)] * 3, indexing="ij"), axis=-1)
    inner = np.zeros((side, side, side), dtype=bool)
    inner[1:-1, 1:-1, 1:-1] = True
    points[inner] += np.random.default_rng(seed).uniform(-jitter, jitter, (inner.sum(), 3))
    tets = []
    for path in itertools.permutations(range(3)):
        corner = [slice(0, n)] * 3
        corners = [index[tuple(corner)]]
        for axis in path:
            corner[axis] = slice(1, side)
            corners.append(index[tuple(corner)])
        tets.append(np.stack(corners, axis=-1).reshape(-1, 4))
    tets = np.concatenate(tets)
    tags = np.where(points.reshape(-1, 3)[tets].mean(axis=1)[:, 0] < n / 2, 1, 2)
    faces = np.sort(np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 2, 3]], tets[:, [0, 1, 3]], tets[:, [0, 1, 2]]]), axis=1)
    sides = np.tile(tags, 4)
    order = np.lexsort(faces.T[::-1])
    faces, sides = faces[order], sides[order]
    same = (faces[1:] == faces[:-1]).all(axis=1)
    first = np.r_[True, ~same]
    paired = np.r_[same, False]
    between = paired & (sides != np.r_[sides[1:], 0])
    keep = first & (~paired | between)
    triangle_tags = np.where(between[keep], 1001, 1005)
    return points.reshape(-1, 3), tets, tags, faces[keep], triangle_tags


def volumes(points, tets, tags):
    p = points[tets]
    signed = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6
    return signed, {int(tag): np.abs(signed[tags == tag]).sum() for tag in np.unique(tags)}


def same(a, b):
    return all(x.dtype == y.dtype and np.array_equal(x, y) for x, y in zip(a, b, strict=True))


@pytest.fixture
def given():
    return block()


def test_a_mesh_gives_its_arrays_back(given):
    points, tets, tags, triangles, triangle_tags = given
    now = tetmorph.Mesh(*given).arrays()
    assert [a.dtype for a in now] == [np.float64, np.int32, np.int32, np.int32, np.int32]
    assert [a.shape for a in now] == [points.shape, tets.shape, tags.shape, triangles.shape, triangle_tags.shape]
    assert all(a.flags.c_contiguous and a.flags.writeable for a in now)
    signed, by_tag = volumes(*now[:3])
    assert (signed > 0).all()
    assert by_tag == pytest.approx(volumes(points, tets, tags)[1], rel=1e-12)
    assert np.array_equal(now[0][now[3]], points[triangles])
    assert np.array_equal(now[4], triangle_tags)


def test_remeshing_keeps_the_triangles_and_the_volume_of_each_tag(given):
    points, tets, tags, triangles, triangle_tags = given
    mesh = tetmorph.Mesh(*given)
    mesh.remesh(0.5)
    now = mesh.arrays()
    assert len(now[1]) > 2 * len(tets)
    signed, by_tag = volumes(*now[:3])
    assert (signed > 0).all()
    assert by_tag == pytest.approx(volumes(points, tets, tags)[1], rel=1e-12)
    assert np.array_equal(now[0][now[3]], points[triangles])
    assert np.array_equal(now[4], triangle_tags)
    mesh.remesh(0.5)
    assert same(mesh.arrays(), now), "another call changes nothing"


def test_without_insertion_no_point_comes_or_goes(given):
    mesh = tetmorph.Mesh(*given)
    mesh.remesh(0.5, insert=False)
    now = mesh.arrays()
    assert len(now[0]) == len(given[0])
    assert (volumes(*now[:3])[0] > 0).all()


def test_a_cap_is_a_number_or_a_grid_in_any_layout(given):
    def remeshed(*cap):
        mesh = tetmorph.Mesh(*given)
        mesh.remesh(*cap)
        return mesh.arrays()

    grid = np.full((4, 3, 2), 0.75, dtype=np.float32)
    affine = np.diag([3.0, 4.0, 8.0, 1.0])
    uniform = remeshed(0.75)
    assert len(uniform[1]) > len(remeshed()[1]), "no cap leaves sizes to the triangles"
    assert same(remeshed(np.float32(0.75)), uniform)
    for values in (grid, np.asfortranarray(grid), grid.astype(np.float64), grid.tolist(), np.repeat(grid, 2, axis=2)[:, :, ::2]):
        assert same(remeshed(values, affine), uniform)
    assert same(remeshed(grid, affine[:3]), uniform)


def test_a_grid_is_read_by_its_affine(given):
    points = given[0]
    # Small sizes where the first coordinate is low, on voxels of 2 by 3 by 6
    grid = np.empty((4, 3, 2), dtype=np.float32)
    grid[:2], grid[2:] = 0.4, 3.0
    affine = np.diag([2.0, 3.0, 6.0, 1.0])
    for values in (grid, np.asfortranarray(grid)):
        mesh = tetmorph.Mesh(*given)
        mesh.remesh(values, affine)
        now, tets = mesh.arrays()[:2]
        low = now[tets].mean(axis=1)[:, 0] < points[:, 0].max() / 2
        assert low.sum() > 4 * (~low).sum()
    # The same field with its axes swapped and an affine that swaps them back
    swapped = np.ascontiguousarray(grid.transpose(2, 1, 0))
    turned = tetmorph.Mesh(*given)
    turned.remesh(swapped, np.array([[0, 0, 2.0, 0], [0, 3.0, 0, 0], [6.0, 0, 0, 0], [0, 0, 0, 1]]))
    plain = tetmorph.Mesh(*given)
    plain.remesh(grid, affine)
    assert same(turned.arrays(), plain.arrays())


def test_smoothing_moves_only_the_vertices_of_the_triangles(given):
    mesh = tetmorph.Mesh(*given)
    mesh.remesh(1.0)
    before = mesh.arrays()
    mesh.smooth_surfaces(5, step=0.3, tags=[77])
    assert same(mesh.arrays(), before), "no triangle has this tag"
    mesh.smooth_surfaces(5, tags=[1001])
    now = mesh.arrays()
    assert [a.shape for a in now] == [a.shape for a in before]
    assert (volumes(*now[:3])[0] > 0).all()

    def split(arrays):
        on = np.zeros(len(arrays[0]), dtype=bool)
        on[arrays[3]] = True
        between = np.zeros(len(arrays[0]), dtype=bool)
        between[arrays[3][arrays[4] == 1001]] = True
        rows = lambda mask: {tuple(p) for p in arrays[0][mask]}
        return rows(~on), rows(on & ~between), rows(between)

    (inner, outside, between), (inner_now, outside_now, between_now) = split(before), split(now)
    assert inner_now == inner and outside_now == outside
    assert between_now != between
    mesh.remesh(1.0)
    assert (volumes(*mesh.arrays()[:3])[0] > 0).all()


def test_the_number_of_threads_does_not_change_the_result(given):
    def run(threads):
        mesh = tetmorph.Mesh(*given, threads=threads)
        mesh.remesh(0.6)
        mesh.smooth_surfaces(3)
        mesh.remesh(0.6)
        return mesh.arrays()

    assert same(run(1), run(3))


def test_arrays_of_other_types_and_layouts_are_taken(given):
    points, tets, tags, triangles, triangle_tags = given

    def remeshed(*arrays):
        mesh = tetmorph.Mesh(*arrays)
        mesh.remesh(0.8)
        return mesh.arrays()

    expected = remeshed(*given)
    assert same(remeshed(points.tolist(), tets.tolist(), tags.tolist(), triangles.tolist(), triangle_tags.tolist()), expected)
    assert same(
        remeshed(
            np.asfortranarray(points),
            np.asfortranarray(tets.astype(np.uint32)),
            tags.astype(np.uint8),
            np.repeat(triangles.astype(np.int16), 2, axis=0)[::2],
            triangle_tags.astype(np.int64),
        ),
        expected,
    )
    assert len(tetmorph.Mesh(points, tets, tags, np.zeros((0, 3), dtype=int), []).arrays()[3]) == 0


def test_unsuitable_arguments_are_errors(given):
    points, tets, tags, triangles, triangle_tags = given
    cases = [
        ((points[:, :2], tets, tags, triangles, triangle_tags), "points has 2 columns"),
        ((points, tets[:, :3], tags, triangles, triangle_tags), "tets has 3 columns"),
        ((points, tets, tags, triangles[:, :2], triangle_tags), "triangles has 2 columns"),
        ((points, tets, tags[:-1], triangles, triangle_tags), "tags"),
        ((points, tets, tags, triangles, triangle_tags[:-1]), "tags"),
        ((points, tets - 1, tags, triangles, triangle_tags), "vertex that does not exist"),
        ((points, tets + len(points), tags, triangles, triangle_tags), "vertex that does not exist"),
        ((points, tets, tags, triangles[:, [0, 0, 1]], triangle_tags), "not a face"),
        ((np.where(np.arange(len(points))[:, None] == 3, np.nan, points), tets, tags, triangles, triangle_tags), "not finite"),
    ]
    for arguments, message in cases:
        with pytest.raises(ValueError, match=message):
            tetmorph.Mesh(*arguments)
    with pytest.raises(TypeError):
        tetmorph.Mesh(points, tets.ravel(), tags, triangles, triangle_tags)
    mesh = tetmorph.Mesh(*given)
    grid = np.ones((2, 2, 2), dtype=np.float32)
    for arguments, options, message in [
        ((0.0,), {}, "cap"),
        ((-1.0,), {}, "cap"),
        ((float("nan"),), {"insert": False}, "cap"),
        ((grid,), {}, "needs its affine"),
        ((grid, np.eye(3)), {}, "affine is not"),
        ((grid, np.zeros((4, 4))), {}, "cap"),
        ((0 * grid, np.eye(4)), {}, "cap"),
        ((1.0,), {"gradation": 0.5}, "gradation"),
    ]:
        with pytest.raises(ValueError, match=message):
            mesh.remesh(*arguments, **options)
    with pytest.raises(TypeError):
        mesh.remesh(np.ones((2, 2)), np.eye(4))
    for options in ({"min_quality": 0.0}, {"min_quality": 1.5}, {"step": float("inf")}):
        with pytest.raises(ValueError):
            mesh.smooth_surfaces(1, **options)
    assert same(mesh.arrays(), tetmorph.Mesh(*given).arrays()), "a refused call changes nothing"


def test_the_package_tells_its_version_and_how_to_use_it():
    assert tetmorph.__version__ == metadata.version("tetmorph")
    assert sorted(tetmorph.__all__) == ["Mesh", "__version__"]
    for documented in (tetmorph, tetmorph.Mesh, tetmorph.Mesh.remesh, tetmorph.Mesh.smooth_surfaces, tetmorph.Mesh.arrays):
        assert documented.__doc__.strip()
    assert "Parameters" in tetmorph.Mesh.remesh.__doc__


def test_the_type_stub_is_that_of_the_module():
    package = resources.files("tetmorph")
    assert package.joinpath("py.typed").is_file()
    stub = ast.parse(package.joinpath("_tetmorph.pyi").read_text())
    (exported,) = [node.value for node in stub.body if isinstance(node, ast.Assign) and node.targets[0].id == "__all__"]
    assert sorted(ast.literal_eval(exported)) == sorted(tetmorph.__all__)
    (mesh,) = [node for node in stub.body if isinstance(node, ast.ClassDef)]
    assert mesh.name == "Mesh"
    methods = {node.name: node for node in mesh.body if isinstance(node, ast.FunctionDef)}
    assert set(methods) == {"__new__", "remesh", "smooth_surfaces", "arrays"}

    def described(function):
        a = function.args
        positional = [(p.arg, d is not None) for p, d in zip(a.args, [None] * (len(a.args) - len(a.defaults)) + a.defaults)]
        # The class or the mesh itself comes first and cannot be given by name
        assert len(a.posonlyargs) == 1
        return positional, [(p.arg, d is not None) for p, d in zip(a.kwonlyargs, a.kw_defaults)]

    def at_run_time(function):
        parameters = [p for p in inspect.signature(function).parameters.values() if p.name != "self"]
        has_default = lambda p: p.default is not p.empty
        positional = [(p.name, has_default(p)) for p in parameters if p.kind is p.POSITIONAL_OR_KEYWORD]
        return positional, [(p.name, has_default(p)) for p in parameters if p.kind is p.KEYWORD_ONLY]

    for name, function in methods.items():
        assert described(function) == at_run_time(tetmorph.Mesh if name == "__new__" else getattr(tetmorph.Mesh, name)), name
    assert at_run_time(tetmorph.Mesh.remesh)[1] == [("gradation", True), ("insert", True)]
