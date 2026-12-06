mod common;

use std::collections::BTreeSet;

use common::{Random, Shape, TetMesh, block, check_remeshed, check_smoothed, faces, on_threads};
use tetmorph::{Arrays, Cap, Remesh, SizeGrid, Smoothing};

fn case(seed: u64) -> (TetMesh, Vec<[u32; 3]>, Random) {
    let mut random = Random(seed);
    let shapes = [Shape::Spheres, Shape::Folds, Shape::Layers(1), Shape::Layers(3)];
    let shape = shapes[random.below(shapes.len())];
    let mut mesh = block(4 + random.below(9), shape, random.between(0.0, 0.3), seed);
    let changed = random.between(0.0, 0.2);
    for tag in &mut mesh.tags {
        if random.between(0.0, 1.0) < changed {
            *tag = 1 + random.below(6) as i32;
        }
    }
    let mut triangles: Vec<[u32; 3]> = faces(&mesh).into_iter().map(|f| f.0).collect();
    let inner = random.between(0.0, 0.1);
    let all: BTreeSet<[u32; 3]> = mesh
        .tets
        .iter()
        .flat_map(|&[a, b, c, d]| [[a, b, c], [a, b, d], [a, c, d], [b, c, d]])
        .map(|mut f| {
            f.sort_unstable();
            f
        })
        .collect();
    triangles.extend(all.into_iter().filter(|_| random.between(0.0, 1.0) < inner));
    for f in &mut triangles {
        if random.next() < 0.0 {
            f.swap(0, 1);
        }
    }
    (mesh, triangles, random)
}

fn options<'a>(random: &mut Random, values: &'a [f32]) -> Remesh<'a> {
    let affine = [[8.0, 0.0, 0.0, -1.0], [0.0, 8.0, 0.0, -1.0], [0.0, 0.0, 8.0, -1.0]];
    let cap = match random.below(3) {
        0 => Cap::None,
        1 => Cap::Uniform(random.between(0.4, 3.0)),
        _ => Cap::Grid(SizeGrid { values, shape: [3; 3], affine }),
    };
    Remesh { cap, gradation: random.between(1.0, 3.0), insert: random.between(0.0, 1.0) < 0.8 }
}

#[test]
fn remeshing_keeps_its_promises_for_any_mesh() {
    for seed in 0..48 {
        let (mesh, triangles, mut random) = case(seed);
        let values: Vec<f32> = (0..27).map(|_| random.between(0.4, 3.0) as f32).collect();
        let options = options(&mut random, &values);
        let run = |threads| -> [Arrays; 2] {
            on_threads(threads, || {
                let mut m = mesh.with(&triangles).unwrap();
                m.remesh(&options).unwrap();
                let once = m.arrays();
                m.remesh(&options).unwrap();
                [once, m.arrays()]
            })
        };
        let [once, twice] = run(1);
        check_remeshed(&mesh, &triangles, &once);
        if !options.insert {
            assert_eq!(once.points.len(), mesh.points.len(), "seed {seed}");
        }
        assert!(twice == once, "seed {seed}: another call changes nothing");
        assert!(run(5)[0] == once, "seed {seed}");
    }
}

#[test]
fn smoothing_keeps_its_promises_for_any_mesh() {
    for seed in 0..48 {
        let (mesh, triangles, mut random) = case(seed);
        let tags = [1000 + random.below(7) as i32, 1000 + random.below(7) as i32];
        let options = Smoothing {
            steps: 1 + random.below(5),
            step: random.between(0.1, 1.0),
            tags: (random.next() < 0.0).then_some(&tags[..]),
            min_quality: random.between(0.05, 0.5),
        };
        let run = |threads| {
            on_threads(threads, || {
                let mut m = mesh.with(&triangles).unwrap();
                let before = m.arrays();
                m.smooth_surfaces(&options).unwrap();
                (before, m.arrays())
            })
        };
        let (before, now) = run(1);
        check_smoothed(&triangles, &before, &now, options.min_quality);
        assert!(run(5).1 == now, "seed {seed}");
    }
}
