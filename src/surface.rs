use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use rayon::prelude::*;

use crate::geom::{CERTAIN, Point, quality};
use crate::mesh::Smoothing;
use crate::order::NONE;
use crate::store::Store;

/// Smooths triangles of a store as CHARM's `smooth_surfaces` does: each step moves every vertex towards the mean of
/// its neighbors on the triangles and then away from the mean of where they are then, all vertices at once.
///
/// CHARM lets the vertices of tets that got too bad go back at most four times, and only while there are more such tets
/// than before, which can leave an inverted tet. Here they go back until every tet that is too bad has all of its
/// vertices where they were before the step, so a step leaves no tet too bad that was not so before it.
pub(crate) fn smooth(s: &Store, triangles: &[[u32; 3]], tags: &[i32], options: &Smoothing) {
    let mut edges: Vec<(u32, u32)> =
        triangles.par_iter().flat_map_iter(|&[a, b, c]| [(a, b), (b, a), (a, c), (c, a), (b, c), (c, b)]).collect();
    edges.par_sort_unstable();
    edges.dedup();
    let around = |v: u32| {
        let start = edges.partition_point(|e| e.0 < v);
        &edges[start..start + edges[start..].partition_point(|e| e.0 == v)]
    };
    let mut moving: Vec<u32> = triangles
        .par_iter()
        .zip(tags)
        .filter(|(_, tag)| options.tags.is_none_or(|tags| tags.contains(tag)))
        .flat_map_iter(|(f, _)| *f)
        .collect();
    moving.par_sort_unstable();
    moving.dedup();
    let mut slot = vec![NONE; s.n_vertices() as usize];
    moving.iter().zip(0..).for_each(|(&v, i)| slot[v as usize] = i);
    let tets: Vec<u32> = s.tets().filter(|&t| s.vertices_of(t).iter().any(|&v| slot[v as usize] != NONE)).collect();
    let floor = options.min_quality.max(CERTAIN);
    // A tet without edges has no quality
    let is_bad = |t: u32| quality(s.corners(t)).partial_cmp(&floor).is_none_or(|order| order.is_lt());
    let is_away: Vec<AtomicBool> = moving.par_iter().map(|_| AtomicBool::new(false)).collect();

    for _ in 0..options.steps {
        let first: Vec<Point> = moving.par_iter().map(|&v| s.position(v)).collect();
        for factor in [options.step, -1.05 * options.step] {
            let moved: Vec<Point> = moving
                .par_iter()
                .map(|&v| {
                    let around = around(v);
                    let mut mean = [0.0; 3];
                    for &(_, u) in around {
                        let p = s.position(u);
                        (0..3).for_each(|k| mean[k] += p[k]);
                    }
                    let count = around.len() as f64;
                    let x = s.position(v);
                    std::array::from_fn(|k| x[k] + factor * (mean[k] / count - x[k]))
                })
                .collect();
            moving.par_iter().zip(moved).for_each(|(&v, p)| s.set_position(v, p));
        }
        is_away.par_iter().for_each(|away| away.store(true, Relaxed));
        loop {
            let back: Vec<u32> = tets
                .par_iter()
                .filter(|&&t| is_bad(t))
                .flat_map_iter(|&t| s.vertices_of(t))
                .map(|v| slot[v as usize])
                .filter(|&i| i != NONE && is_away[i as usize].swap(false, Relaxed))
                .collect();
            if back.is_empty() {
                break;
            }
            back.par_iter().for_each(|&i| s.set_position(moving[i as usize], first[i as usize]));
        }
    }
    tets.par_iter().for_each(|&t| s.update_quality(t));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::tests::TetMesh;

    /// An octahedron of 8 tets around a center, flattened at one corner, and the triangles on its outside.
    fn flattened() -> (Store, Vec<[u32; 3]>) {
        let mut points = vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
        points.extend([[0.0, 0.0, -0.4], [0.0; 3]]);
        let mut tets = Vec::new();
        for (a, b) in [(0, 2), (2, 1), (1, 3), (3, 0)] {
            tets.extend([[6, a, b, 4], [6, b, a, 5]]);
        }
        let outside: Vec<[u32; 3]> = tets.iter().map(|t| [t[1], t[2], t[3]]).collect();
        let mesh = TetMesh { points, tets, tags: vec![1; 8] };
        let (store, index) = Store::build(&mesh.points, &mesh.tets, &mesh.tags, &outside).unwrap();
        (store, outside.iter().map(|f| f.map(|v| index[v as usize])).collect())
    }

    fn positions(s: &Store) -> Vec<Point> {
        (0..s.n_vertices()).map(|v| s.position(v)).collect()
    }

    fn worst(s: &Store) -> f64 {
        (0..8).map(|t| quality(s.corners(t))).fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn smoothing_rounds_off_corners() {
        let (s, triangles) = flattened();
        let before = positions(&s);
        let spread =
            |p: &[Point]| p[..6].iter().map(|p| p.iter().map(|c| c * c).sum::<f64>().sqrt()).fold(0.0, f64::max);
        smooth(&s, &triangles, &[5; 8], &Smoothing { steps: 3, step: 0.3, tags: None, min_quality: 0.1 });
        let after = positions(&s);
        assert!(spread(&after) < spread(&before));
        assert_eq!(after[6], [0.0; 3], "inner vertices stay");
        assert!((0..8).all(|t| s.quality(t) == f64::from(quality(s.corners(t)) as f32)));
        smooth(&s, &triangles, &[5; 8], &Smoothing { steps: 3, step: 0.3, tags: Some(&[1]), min_quality: 0.1 });
        assert_eq!(positions(&s), after, "only vertices of triangles with the tags move");
    }

    #[test]
    fn vertices_go_back_where_a_tet_would_get_too_bad() {
        let (s, triangles) = flattened();
        let before = positions(&s);
        let min_quality = worst(&s) * 0.9999;
        smooth(&s, &triangles, &[5; 8], &Smoothing { steps: 4, step: 0.3, tags: None, min_quality });
        assert!(worst(&s) >= min_quality);
        assert_ne!(positions(&s), before);
        // Nothing can move if every tet is too bad already
        let (s, triangles) = flattened();
        smooth(&s, &triangles, &[5; 8], &Smoothing { steps: 4, step: 0.3, tags: None, min_quality: 1.0 });
        assert_eq!(positions(&s), before);
    }
}
