mod common;

use common::{
    Shape, TetMesh, block, check_valid, corners, det, faces, interface, n_below, on_threads, remeshed, worst,
};
use tetmorph::{Cap, Error, Mesh, Remesh, SizeGrid, Smoothing};

fn capped(size: f64) -> Remesh<'static> {
    Remesh { cap: Cap::Uniform(size), ..Remesh::default() }
}

fn keep_vertices() -> Remesh<'static> {
    Remesh { insert: false, ..capped(2.0) }
}

const SHAPES: [Shape; 4] = [Shape::Spheres, Shape::Folds, Shape::Layers(1), Shape::Layers(2)];

#[test]
fn faces_between_tags_and_volumes_stay() {
    for shape in SHAPES {
        let mesh = block(16, shape, 0.3, 7);
        for options in [Remesh::default(), capped(0.7), keep_vertices()] {
            remeshed(&mesh, &interface(&mesh), &options);
        }
    }
}

#[test]
fn the_worst_tets_get_better() {
    for shape in SHAPES {
        let mesh = block(16, shape, 0.3, 7);
        let after = TetMesh::of(&remeshed(&mesh, &interface(&mesh), &capped(2.0)));
        assert!(worst(&after) > worst(&mesh), "{shape:?}");
        assert!(n_below(&after, 0.2) < n_below(&mesh, 0.2), "{shape:?}");
    }
}

#[test]
fn the_number_of_threads_does_not_matter() {
    for shape in SHAPES {
        let mesh = block(20, shape, 0.3, 3);
        let triangles = interface(&mesh);
        for options in [capped(1.0), keep_vertices()] {
            let run = |n| {
                on_threads(n, || {
                    let mut m = mesh.with(&triangles).unwrap();
                    m.remesh(&options).unwrap();
                    m.smooth_surfaces(&Smoothing { steps: 3, ..Smoothing::default() }).unwrap();
                    m.remesh(&options).unwrap();
                    m.arrays()
                })
            };
            let one = run(1);
            for n in [2, 3, 8, 17] {
                assert!(run(n) == one, "{shape:?} on {n} threads");
            }
        }
    }
}

#[test]
fn another_call_changes_nothing() {
    for shape in SHAPES {
        let mesh = block(16, shape, 0.3, 5);
        for options in [capped(0.8), keep_vertices()] {
            let mut m = mesh.with(&interface(&mesh)).unwrap();
            m.remesh(&options).unwrap();
            let once = m.arrays();
            m.remesh(&options).unwrap();
            assert!(m.arrays() == once, "{shape:?}");
        }
    }
}

#[test]
fn no_vertex_comes_or_goes_when_vertices_only_move() {
    let mesh = block(16, Shape::Spheres, 0.3, 7);
    assert_eq!(remeshed(&mesh, &interface(&mesh), &keep_vertices()).points.len(), mesh.points.len());
}

#[test]
fn the_orientation_of_the_input_is_irrelevant() {
    let mesh = block(10, Shape::Spheres, 0.3, 1);
    let mut flipped = mesh.clone();
    flipped.tets.iter_mut().step_by(3).for_each(|t| t.swap(0, 1));
    remeshed(&flipped, &interface(&flipped), &capped(2.0));
}

#[test]
fn any_tag_survives() {
    let mut mesh = block(8, Shape::Layers(2), 0.2, 1);
    mesh.tags.iter_mut().for_each(|t| *t = [0, -3, 999, 1005, i32::MAX][*t as usize]);
    remeshed(&mesh, &interface(&mesh), &capped(2.0));
}

#[test]
fn unused_vertices_are_dropped() {
    let mut mesh = block(6, Shape::Spheres, 0.2, 1);
    mesh.points.insert(0, [50.0; 3]);
    mesh.tets.iter_mut().flatten().for_each(|v| *v += 1);
    assert_eq!(remeshed(&mesh, &interface(&mesh), &keep_vertices()).points.len(), mesh.points.len() - 1);
}

#[test]
fn parts_that_only_touch_in_a_vertex_or_edge_stay_connected() {
    let mesh = block(12, Shape::Spheres, 0.25, 5);
    // Every other cell of a checkerboard, so that all of them meet only in edges and vertices
    let keep: Vec<bool> = (0..mesh.tets.len())
        .map(|t| {
            let c = t / 6;
            let (x, y, z) = (c / 144 / 3, c / 12 % 12 / 3, c % 12 / 3);
            (x + y + z) % 2 == 0
        })
        .collect();
    let pick = |t: &usize| keep[*t];
    let part = TetMesh {
        points: mesh.points.clone(),
        tets: (0..mesh.tets.len()).filter(pick).map(|t| mesh.tets[t]).collect(),
        tags: (0..mesh.tets.len()).filter(pick).map(|t| mesh.tags[t]).collect(),
    };
    remeshed(&part, &interface(&part), &capped(2.0));
}

#[test]
fn nearly_flat_tets_between_flat_faces_go_away() {
    let mut mesh = block(8, Shape::Spheres, 0.0, 1);
    mesh.tags.fill(1);
    // Squeezes one layer of inner vertices almost onto the next
    let side = 9;
    for y in 1..8 {
        for z in 1..8 {
            mesh.points[(4 * side + y) * side + z][0] = 3.0 + 1e-7;
        }
    }
    assert!(worst(&mesh) < 1e-6);
    let now = remeshed(&mesh, &interface(&mesh), &capped(2.0));
    assert!(worst(&TetMesh::of(&now)) > 0.2);
}

#[test]
fn a_single_tet_and_an_empty_mesh_come_back() {
    let tet = TetMesh {
        points: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        tets: vec![[0, 1, 2, 3]],
        tags: vec![7],
    };
    for options in [Remesh::default(), capped(10.0), keep_vertices()] {
        assert_eq!(remeshed(&tet, &interface(&tet), &options).tets.len(), 1);
        let empty = remeshed(&TetMesh::default(), &[], &options);
        assert!(empty.points.is_empty() && empty.tets.is_empty() && empty.triangles.is_empty());
    }
    let mut m = TetMesh::default().with(&[]).unwrap();
    m.smooth_surfaces(&Smoothing::default()).unwrap();
}

#[test]
fn given_faces_inside_a_tag_stay() {
    let mut mesh = block(12, Shape::Spheres, 0.3, 2);
    mesh.tags.fill(1);
    // The faces of the tets around the middle, inside the one tag
    let middle = [6.0; 3];
    let near = |t: usize| corners(&mesh, t).iter().all(|p| p.iter().zip(middle).all(|(a, b)| (a - b).abs() < 2.5));
    let triangles: Vec<[u32; 3]> = (0..mesh.tets.len())
        .filter(|&t| near(t))
        .map(|t| [mesh.tets[t][0], mesh.tets[t][1], mesh.tets[t][2]])
        .collect();
    assert!(!triangles.is_empty());
    remeshed(&mesh, &triangles, &capped(2.0));
}

/// The lengths of all edges between vertices that are not on a face between tags or on the outside.
fn inner_edges(mesh: &TetMesh) -> Vec<f64> {
    let mut is_on = vec![false; mesh.points.len()];
    faces(mesh).iter().flat_map(|f| f.0).for_each(|v| is_on[v as usize] = true);
    let mut edges: Vec<[u32; 2]> = mesh
        .tets
        .iter()
        .flat_map(|t| (0..4).flat_map(move |i| (0..i).map(move |j| [t[i].min(t[j]), t[i].max(t[j])])))
        .filter(|e| e.iter().all(|&v| !is_on[v as usize]))
        .collect();
    edges.sort_unstable();
    edges.dedup();
    let length = |[a, b]: [u32; 2]| {
        let (p, q) = (mesh.points[a as usize], mesh.points[b as usize]);
        (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>().sqrt()
    };
    edges.into_iter().map(length).collect()
}

#[test]
fn a_smaller_cap_gives_more_tets_with_edges_that_fit_it() {
    // One tag, and a cap below the lengths of the edges on the outside, so the size is the cap everywhere
    let mut mesh = block(16, Shape::Spheres, 0.3, 4);
    mesh.tags.fill(1);
    let triangles = interface(&mesh);
    let run = |cap| TetMesh::of(&remeshed(&mesh, &triangles, &capped(cap)));
    let (fine, coarse) = (run(0.5), run(1.0));
    assert!(fine.tets.len() > 4 * coarse.tets.len());
    for (cap, result) in [(0.5, &fine), (1.0, &coarse)] {
        let edges = inner_edges(result);
        // A size is the mean length of the edges, and the few edges out of the band are those that no change gets
        // closer to it without a bad tet
        let mean = edges.iter().sum::<f64>() / edges.len() as f64;
        assert!((0.95..1.1).contains(&(mean / cap)), "{mean} for {cap}");
        let out = edges.iter().filter(|&&l| l > 1.56 * cap || l < 0.59 * cap).count();
        assert!(out * 50 < edges.len(), "{out} of {} edges for {cap}", edges.len());
    }
}

#[test]
fn sizes_follow_a_grid() {
    let mut mesh = block(16, Shape::Spheres, 0.3, 4);
    mesh.tags.fill(1);
    // Small sizes on one side and large ones on the other, on voxels of 4 along each axis
    let values: Vec<f32> = (0..125).map(|i| if i % 5 < 2 { 0.5 } else { 3.0 }).collect();
    let affine = [[4.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], [0.0, 0.0, 4.0, 0.0]];
    let grid = Remesh { cap: Cap::Grid(SizeGrid { values: &values, shape: [5; 3], affine }), ..Remesh::default() };
    let result = TetMesh::of(&remeshed(&mesh, &interface(&mesh), &grid));
    let count = |left: bool| (0..result.tets.len()).filter(|&t| (corners(&result, t)[0][0] < 6.0) == left).count();
    assert!(count(true) > 4 * count(false), "{} and {}", count(true), count(false));
}

#[test]
fn smoothing_moves_the_triangles_and_keeps_tets_from_getting_bad() {
    for shape in SHAPES {
        let mesh = block(12, shape, 0.3, 9);
        let triangles = interface(&mesh);
        let mut m = mesh.with(&triangles).unwrap();
        m.remesh(&capped(1.0)).unwrap();
        let before = m.arrays();
        m.smooth_surfaces(&Smoothing { steps: 5, step: 0.3, tags: None, min_quality: 0.1 }).unwrap();
        let now = m.arrays();
        common::check_smoothed(&triangles, &before, &now, 0.1);
        let places =
            |a: &tetmorph::Arrays| a.triangles.iter().map(|f| f.map(|v| a.points[v as usize])).collect::<Vec<_>>();
        assert!(places(&now) != places(&before), "{shape:?}");
        // With tags of no triangle nothing moves
        m.smooth_surfaces(&Smoothing { tags: Some(&[77]), ..Smoothing::default() }).unwrap();
        assert!(m.arrays() == now);
        // The mesh is as good a start for remeshing as any
        m.remesh(&capped(1.0)).unwrap();
        check_valid(&triangles, &m.arrays());
    }
}

#[test]
fn unsuitable_input_is_an_error() {
    let mesh = block(4, Shape::Spheres, 0.3, 1);
    let triangles = interface(&mesh);
    let n = mesh.points.len() as u32;
    for (i, triangle) in [[0, 1, 30], [0, 1, n], [0, 0, 1]].into_iter().enumerate() {
        let mut given = triangles.clone();
        given.insert(i, triangle);
        assert_eq!(mesh.with(&given).unwrap_err(), Error::TriangleNotInMesh { triangle: i });
    }
    let error = Mesh::new(&mesh.points, &mesh.tets, &mesh.tags, &triangles, &[1, 2]).unwrap_err();
    assert_eq!(error, Error::TriangleTagCount { triangles: triangles.len(), tags: 2 });
    let mut repeated = mesh.clone();
    repeated.tets.push(repeated.tets[0]);
    repeated.tags.push(1);
    assert!(matches!(repeated.with(&triangles), Err(Error::NonManifoldFace { .. })));
    let mut no_volume = mesh.clone();
    no_volume.points[no_volume.tets[3][0] as usize] = no_volume.points[no_volume.tets[3][1] as usize];
    assert!(matches!(no_volume.with(&triangles), Err(Error::Degenerate { .. })));
}

#[test]
fn options_out_of_their_range_are_errors() {
    let mesh = block(4, Shape::Spheres, 0.3, 1);
    let mut m = mesh.with(&interface(&mesh)).unwrap();
    let invalid = |name| Err(Error::InvalidOption { name });
    let nan = f64::NAN;
    for size in [0.0, -1.0, nan, f64::INFINITY] {
        assert_eq!(m.remesh(&capped(size)), invalid("cap"), "{size}");
        // Options that do not matter without insertion are still checked
        assert_eq!(m.remesh(&Remesh { insert: false, ..capped(size) }), invalid("cap"), "{size}");
    }
    let affine = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    let grid =
        |values, shape, affine| Remesh { cap: Cap::Grid(SizeGrid { values, shape, affine }), ..Remesh::default() };
    assert_eq!(m.remesh(&grid(&[1.0; 7], [2, 2, 2], affine)), invalid("cap"));
    assert_eq!(m.remesh(&grid(&[1.0, 1.0, 0.0, 1.0], [2, 2, 1], affine)), invalid("cap"));
    assert_eq!(m.remesh(&grid(&[1.0; 8], [2, 2, 2], [affine[0], affine[0], affine[2]])), invalid("cap"));
    assert_eq!(m.remesh(&grid(&[], [0, 2, 2], affine)), invalid("cap"));
    for gradation in [0.9, nan, f64::INFINITY] {
        assert_eq!(m.remesh(&Remesh { gradation, ..Remesh::default() }), invalid("gradation"), "{gradation}");
    }
    assert!(m.remesh(&Remesh { gradation: 1.0, ..capped(1.0) }).is_ok());
    assert!(m.remesh(&grid(&[1.0; 8], [2, 2, 2], affine)).is_ok());
    for min_quality in [0.0, -0.1, 1.1, nan] {
        let options = Smoothing { min_quality, ..Smoothing::default() };
        assert_eq!(m.smooth_surfaces(&options), invalid("min_quality"), "{min_quality}");
    }
    assert_eq!(m.smooth_surfaces(&Smoothing { step: nan, ..Smoothing::default() }), invalid("step"));
}

#[test]
fn generators_give_what_they_promise() {
    for shape in SHAPES {
        let mesh = block(8, shape, 0.3, 1);
        assert_eq!(mesh, block(8, shape, 0.3, 1));
        assert_ne!(mesh.points, block(8, shape, 0.3, 2).points);
        assert!((0..mesh.tets.len()).all(|t| det(corners(&mesh, t)) != 0.0));
        assert!(faces(&mesh).iter().any(|f| f.2.is_some()), "{shape:?}");
    }
}
