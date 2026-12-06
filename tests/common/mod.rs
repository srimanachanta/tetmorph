// Each test file uses only some of these
#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};

use tetmorph::{Arrays, Error, Mesh, Remesh};

pub type Point = [f64; 3];

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TetMesh {
    pub points: Vec<Point>,
    pub tets: Vec<[u32; 4]>,
    pub tags: Vec<i32>,
}

impl TetMesh {
    pub fn of(arrays: &Arrays) -> Self {
        Self { points: arrays.points.clone(), tets: arrays.tets.clone(), tags: arrays.tags.clone() }
    }

    pub fn with(&self, triangles: &[[u32; 3]]) -> Result<Mesh, Error> {
        Mesh::new(&self.points, &self.tets, &self.tags, triangles, &triangle_tags(triangles.len()))
    }
}

pub fn triangle_tags(n: usize) -> Vec<i32> {
    (0..n as i32).map(|i| 1000 + i % 7).collect()
}

/// A face with the tags on its sides
pub type Face = ([u32; 3], i32, Option<i32>);

pub fn corners(mesh: &TetMesh, tet: usize) -> [Point; 4] {
    mesh.tets[tet].map(|v| mesh.points[v as usize])
}

/// Six times the signed volume.
pub fn det([a, b, c, d]: [Point; 4]) -> f64 {
    let [u, v, w] = [b, c, d].map(|p| [p[0] - a[0], p[1] - a[1], p[2] - a[2]]);
    (0..3).map(|i| u[i] * (v[(i + 1) % 3] * w[(i + 2) % 3] - v[(i + 2) % 3] * w[(i + 1) % 3])).sum()
}

/// The faces between tags and on the outside, with their vertices in order.
pub fn faces(mesh: &TetMesh) -> Vec<Face> {
    let all = mesh.tets.iter().zip(&mesh.tags).flat_map(|(&[a, b, c, d], &tag)| {
        [[a, b, c], [a, b, d], [a, c, d], [b, c, d]].map(|mut f| {
            f.sort_unstable();
            (f, tag)
        })
    });
    let mut all: Vec<([u32; 3], i32)> = all.collect();
    all.sort_unstable();
    all.chunk_by(|a, b| a.0 == b.0)
        .filter_map(|same| match *same {
            [(f, tag)] => Some((f, tag, None)),
            [(f, a), (_, b)] => (a != b).then_some((f, a, Some(b))),
            _ => panic!("a face is in {} tets", same.len()),
        })
        .collect()
}

/// The volume over the cubed root mean square edge length, 1 for a regular tet.
pub fn quality(mesh: &TetMesh, tet: usize) -> f64 {
    let p = corners(mesh, tet);
    let edges: f64 = (0..4)
        .flat_map(|i| (0..i).map(move |j| (i, j)))
        .map(|(i, j)| p[i].iter().zip(p[j]).map(|(a, b)| (a - b).powi(2)).sum::<f64>())
        .sum();
    432f64.sqrt() * det(p) / edges.powf(1.5)
}

pub fn worst(mesh: &TetMesh) -> f64 {
    (0..mesh.tets.len()).map(|t| quality(mesh, t).abs()).fold(f64::INFINITY, f64::min)
}

pub fn n_below(mesh: &TetMesh, limit: f64) -> usize {
    (0..mesh.tets.len()).filter(|&t| quality(mesh, t).abs() < limit).count()
}

pub fn volumes(mesh: &TetMesh) -> BTreeMap<i32, f64> {
    let mut volumes = BTreeMap::new();
    for (t, &tag) in mesh.tags.iter().enumerate() {
        *volumes.entry(tag).or_insert(0.0) += det(corners(mesh, t)).abs() / 6.0;
    }
    volumes
}

/// The faces between tags and on the outside, by the positions of their corners, with the tags on both sides.
pub fn boundary(mesh: &TetMesh) -> BTreeSet<([[u64; 3]; 3], i32, Option<i32>)> {
    faces(mesh)
        .into_iter()
        .map(|(f, a, b)| {
            let mut corners = f.map(|v| mesh.points[v as usize].map(f64::to_bits));
            corners.sort_unstable();
            (corners, b.map_or(a, |b| a.min(b)), b.map(|b| a.max(b)))
        })
        .collect()
}

pub fn all_faces(mesh: &TetMesh) -> BTreeSet<[u32; 3]> {
    let faces = mesh.tets.iter().flat_map(|&[a, b, c, d]| [[a, b, c], [a, b, d], [a, c, d], [b, c, d]]);
    faces
        .map(|mut f| {
            f.sort_unstable();
            f
        })
        .collect()
}

pub fn on_threads<T: Send>(n: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(f)
}

/// Checks what every mesh of tetmorph has: tets with a positive volume, and the given triangles in their order, with
/// their tags, as faces.
pub fn check_valid(triangles: &[[u32; 3]], now: &Arrays) {
    let after = TetMesh::of(now);
    assert!((0..after.tets.len()).all(|t| det(corners(&after, t)) > 0.0));
    assert_eq!(now.triangle_tags, triangle_tags(triangles.len()));
    let faces = all_faces(&after);
    for f in &now.triangles {
        let mut f = *f;
        f.sort_unstable();
        assert!(faces.contains(&f), "a triangle is still a face");
    }
}

/// Checks everything that remeshing keeps: the faces between tags and on the outside and the given triangles are where
/// they were, and each tag has the volume it had.
pub fn check_remeshed(mesh: &TetMesh, triangles: &[[u32; 3]], now: &Arrays) {
    check_valid(triangles, now);
    let after = TetMesh::of(now);
    assert_eq!(now.triangles.len(), triangles.len());
    for (before, now) in triangles.iter().zip(&now.triangles) {
        assert_eq!(before.map(|v| mesh.points[v as usize]), now.map(|v| after.points[v as usize]));
    }
    assert!(boundary(&after) == boundary(mesh));
    let (before, after) = (volumes(mesh), volumes(&after));
    assert!(before.keys().eq(after.keys()));
    assert!(before.iter().all(|(tag, v)| (after[tag] / v - 1.0).abs() < 1e-12));
}

/// Checks what smoothing keeps and what it does not make worse. The numbers of vertices and tets follow their
/// positions, so they are not the same before and after.
pub fn check_smoothed(triangles: &[[u32; 3]], before: &Arrays, now: &Arrays, min_quality: f64) {
    check_valid(triangles, now);
    assert_eq!((now.points.len(), now.tets.len()), (before.points.len(), before.tets.len()));
    let mut tags = [before.tags.clone(), now.tags.clone()];
    tags.iter_mut().for_each(|t| t.sort_unstable());
    assert!(tags[0] == tags[1]);
    // Vertices that are on no triangle are where they were
    let inner = |a: &Arrays| -> Vec<[u64; 3]> {
        let mut is_on = vec![false; a.points.len()];
        a.triangles.iter().flatten().for_each(|&v| is_on[v as usize] = true);
        let mut inner: Vec<[u64; 3]> =
            (0..a.points.len()).filter(|&v| !is_on[v]).map(|v| a.points[v].map(f64::to_bits)).collect();
        inner.sort_unstable();
        inner
    };
    assert!(inner(before) == inner(now));
    // A tet that is worse than allowed has all vertices where they were, so it was there before, as bad as it is
    let bad = |a: &Arrays| -> Vec<u64> {
        let mesh = TetMesh::of(a);
        let mut bad: Vec<u64> = (0..mesh.tets.len())
            .map(|t| quality(&mesh, t))
            .filter(|q| q.is_nan() || *q < min_quality)
            .map(f64::to_bits)
            .collect();
        bad.sort_unstable();
        bad
    };
    let (mut was, is) = (bad(before), bad(now));
    for q in is {
        let at = was.binary_search(&q).expect("a tet got worse than allowed");
        was.remove(at);
    }
}

/// Remeshes with the given triangles, and checks everything that has to stay the same.
pub fn remeshed(mesh: &TetMesh, triangles: &[[u32; 3]], options: &Remesh) -> Arrays {
    let mut m = mesh.with(triangles).unwrap();
    m.remesh(options).unwrap();
    let now = m.arrays();
    check_remeshed(mesh, triangles, &now);
    now
}

pub fn interface(mesh: &TetMesh) -> Vec<[u32; 3]> {
    faces(mesh).into_iter().map(|f| f.0).collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Spheres,
    /// Sheets that are folded over and over, in the shape of a gyroid.
    Folds,
    /// Flat layers of the given thickness in cells.
    Layers(usize),
}

pub struct Random(pub u64);

impl Random {
    /// In [-1, 1).
    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }

    /// In [low, high).
    pub fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * (self.next() + 1.0) / 2.0
    }

    /// In 0..n.
    pub fn below(&mut self, n: usize) -> usize {
        (self.between(0.0, n as f64) as usize).min(n - 1)
    }
}

/// A block of `n` cubes along each axis, each split into 6 tets, with every vertex moved by up to `jitter` cube sides in
/// each direction. About 0.25 still leaves most tets with a positive volume, and those without are reverted.
pub fn block(n: usize, shape: Shape, jitter: f64, seed: u64) -> TetMesh {
    let side = n + 1;
    let index = |x: usize, y: usize, z: usize| ((x * side + y) * side + z) as u32;
    let mut random = Random(seed);
    let mut points: Vec<Point> = Vec::with_capacity(side * side * side);
    for x in 0..side {
        for y in 0..side {
            for z in 0..side {
                points.push([x, y, z].map(|c| {
                    let shift = jitter * random.next();
                    if c == 0 || c == n { c as f64 } else { c as f64 + shift }
                }));
            }
        }
    }

    const PATHS: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    let mut tets = Vec::with_capacity(6 * n * n * n);
    for x in 0..n {
        for y in 0..n {
            for z in 0..n {
                for path in PATHS {
                    let mut c = [x, y, z];
                    let mut tet = [index(x, y, z); 4];
                    for (v, axis) in tet[1..].iter_mut().zip(path) {
                        c[axis] += 1;
                        *v = index(c[0], c[1], c[2]);
                    }
                    tets.push(tet);
                }
            }
        }
    }
    let plain = |v: u32| {
        let v = v as usize;
        [(v / side / side) as f64, (v / side % side) as f64, (v % side) as f64]
    };
    loop {
        let mut reverted = false;
        for tet in &tets {
            let now = det(tet.map(|v| points[v as usize]));
            let was = det(tet.map(plain));
            if now * was <= 0.02 * was * was {
                for &v in tet {
                    reverted |= points[v as usize] != plain(v);
                    points[v as usize] = plain(v);
                }
            }
        }
        if !reverted {
            break;
        }
    }

    let label = |p: Point| -> i32 {
        let r = p.map(|c| c / n as f64 - 0.5);
        match shape {
            Shape::Spheres => {
                let d = r.iter().map(|c| c * c).sum::<f64>().sqrt();
                [0.18, 0.24, 0.3, 0.38, 0.46].iter().filter(|limit| d > **limit).count() as i32 + 1
            }
            Shape::Folds => {
                // Four cells to a sheet at any size, as the cortex of a finer mesh has more of them too.
                let w = p.map(|c| c * std::f64::consts::PI / 8.0);
                let g = w[0].sin() * w[1].cos() + w[1].sin() * w[2].cos() + w[2].sin() * w[0].cos();
                if g < -0.4 {
                    1
                } else if g < 0.4 {
                    2
                } else {
                    3
                }
            }
            Shape::Layers(thickness) => (p[0] as usize / thickness % 4) as i32 + 1,
        }
    };
    let tags = tets
        .iter()
        .map(|t| {
            let p = t.map(plain);
            label([0, 1, 2].map(|i| 0.25 * (p[0][i] + p[1][i] + p[2][i] + p[3][i])))
        })
        .collect();
    TetMesh { points, tets, tags }
}
