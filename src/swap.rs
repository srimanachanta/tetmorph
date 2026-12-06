use arrayvec::ArrayVec;

use crate::engine::{Footprint, Operator, Proposal, Queue};
use crate::geom::{EDGE, FACE, Point, quality};
use crate::improve::FLOOR;
use crate::size::{Sizes, compare};
use crate::store::{MAX_RING, Ring, Store};

const MAX_TRIANGLES: usize = MAX_RING - 2;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Swap<'a> {
    pub(crate) sizes: &'a Sizes<'a>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Plan {
    /// Removes an edge. Triangles of the polygon around it take its place, each with a tet on both sides.
    Edge { tet: u32, edge: u8, triangles: [[u8; 3]; MAX_TRIANGLES] },
    /// Removes a face. An edge through it takes its place.
    Face { tet: u32, face: u8 },
}

/// An improvement has to be worth to look at everything around it again.
pub(crate) fn required(quality: f64) -> f64 {
    quality * 1.01 + 1e-6
}

/// The triangulation of the polygon around an edge with the best worst tet, by the dynamic program of Klincsek. None
/// unless that is above `limit`.
fn best_triangulation(s: &Store, ring: &Ring, limit: f64) -> Option<(f64, [[u8; 3]; MAX_TRIANGLES])> {
    let n = ring.vertices.len();
    let (a, b) = (s.position(ring.a), s.position(ring.b));
    let p: ArrayVec<Point, MAX_RING> = ring.vertices.iter().map(|&v| s.position(v)).collect();
    let mut best = [[f64::INFINITY; MAX_RING]; MAX_RING];
    let mut split = [[0; MAX_RING]; MAX_RING];
    for span in 2..n {
        for i in 0..n - span {
            let j = i + span;
            let mut top = limit;
            for k in i + 1..j {
                let parts = best[i][k].min(best[k][j]);
                if parts <= top {
                    continue;
                }
                let upper = quality([p[i], p[k], p[j], b]);
                if upper <= top {
                    continue;
                }
                let all = parts.min(upper).min(quality([p[i], p[j], p[k], a]));
                if all > top {
                    top = all;
                    split[i][j] = k;
                }
            }
            best[i][j] = if top > limit { top } else { f64::NEG_INFINITY };
        }
    }
    let top = best[0][n - 1];
    if top <= limit {
        return None;
    }
    let mut triangles = [[0; 3]; MAX_TRIANGLES];
    let mut free = triangles.iter_mut();
    let mut spans = ArrayVec::<_, MAX_RING>::from_iter([(0, n - 1)]);
    while let Some((i, j)) = spans.pop() {
        if j - i > 1 {
            let k = split[i][j];
            *free.next().expect("a polygon has two triangles less than sides") = [i, k, j].map(|x| x as u8);
            spans.extend([(i, k), (k, j)]);
        }
    }
    Some((top, triangles))
}

impl Swap<'_> {
    /// Whether the edges that take the place of the edge of a ring leave the edges as close to the band as they were:
    /// first the long ones across layers, then all of them.
    fn keeps_edges(&self, s: &Store, ring: &Ring, triangles: &[[u8; 3]; MAX_TRIANGLES]) -> bool {
        let n = ring.vertices.len();
        let mut made: ArrayVec<(usize, usize), { 3 * MAX_TRIANGLES }> = triangles[..n - 2]
            .iter()
            .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[0], t[2])])
            .map(|(i, j)| (usize::from(i.min(j)), usize::from(i.max(j))))
            .filter(|&(i, j)| !(j - i == 1 || (i == 0 && j == n - 1)))
            .collect();
        made.sort_unstable();
        let mut made: Vec<(u32, u32)> = made.into_iter().map(|(i, j)| (ring.vertices[i], ring.vertices[j])).collect();
        made.dedup();
        let (mut old, mut new) = (vec![self.sizes.span_level(s, ring.a, ring.b)], Vec::with_capacity(made.len()));
        new.extend(made.iter().map(|&(a, b)| self.sizes.span_level(s, a, b)));
        let spans = compare(&mut old, &mut new);
        if spans.is_ne() {
            return spans.is_lt();
        }
        old.clear();
        new.clear();
        old.push(self.sizes.level(s, ring.a, ring.b));
        new.extend(made.iter().map(|&(a, b)| self.sizes.level(s, a, b)));
        compare(&mut old, &mut new).is_le()
    }
}

impl Operator for Swap<'_> {
    type Plan = Plan;
    type Scratch = ();

    const QUEUE: Queue = Queue::SwapTets;

    fn warm(&self, s: &Store, items: &[u32]) {
        s.warm(items.iter().copied());
    }

    fn propose(&self, s: &Store, tet: u32, _: &mut (), foot: &mut Footprint) -> Option<Proposal<Plan>> {
        if !s.is_tet(tet) {
            return None;
        }
        let quality_before = s.quality(tet);
        // Below the floor a better tet is worth edges out of the band, above it is not
        let edges_matter = quality_before >= FLOOR;
        let mut limit = required(quality_before);
        let mut found = None;
        let around = s.neighbors(tet);
        // Both faces at an edge lead to tets around it. Most edges have a frozen face, or are up to a worse tet.
        let is_blocked = around.map(|n| n.is_frozen() || s.is_worse(n.tet(), tet));
        for (edge, [_, _, c, d]) in EDGE.into_iter().enumerate() {
            if !(is_blocked[c] | is_blocked[d])
                && let Some(ring) = s.owned_ring(tet, edge)
                && let Some((better, triangles)) = best_triangulation(s, &ring, limit)
                && (!edges_matter || self.keeps_edges(s, &ring, &triangles))
            {
                limit = better;
                found = Some((Plan::Edge { tet, edge: edge as u8, triangles }, ring.tets));
            }
        }
        let v = s.vertices_of(tet);
        for face in (0..4).filter(|&f| !is_blocked[f]) {
            let other = around[face].tet();
            let p = FACE[face].map(|i| s.position(v[i]));
            let below_vertex = s.vertices_of(other)[around[face].face()];
            let (above, below) = (s.position(v[face]), s.position(below_vertex));
            let mut worst = f64::INFINITY;
            for i in 0..3 {
                worst = worst.min(quality([above, p[i], p[(i + 1) % 3], below]));
                if worst <= limit {
                    break;
                }
            }
            if worst > limit && (!edges_matter || self.sizes.level(s, v[face], below_vertex) == 0) {
                limit = worst;
                found = Some((Plan::Face { tet, face: face as u8 }, ArrayVec::from_iter([tet, other])));
            }
        }

        let (plan, tets) = found?;
        foot.claim_to_replace(s, &tets);
        let n_new = match plan {
            Plan::Edge { .. } => 2 * (tets.len() - 2),
            Plan::Face { .. } => 3,
        };
        Some(Proposal { quality: quality_before, plan, n_new: Some(n_new), adds_vertex: false, removes_vertex: false })
    }

    fn commit(&self, s: &Store, plan: &Plan, claimed: &[u32], slots: &[u32], _: u32) {
        let new: ArrayVec<[u32; 4], { 2 * MAX_TRIANGLES }> = match *plan {
            Plan::Edge { tet, edge, triangles } => {
                let ring = s.ring(tet, edge.into());
                let sides = |t: [u8; 3]| {
                    let [i, k, j] = t.map(|x| ring.vertices[usize::from(x)]);
                    [[i, k, j, ring.b], [i, j, k, ring.a]]
                };
                triangles.into_iter().take(ring.vertices.len() - 2).flat_map(sides).collect()
            }
            Plan::Face { tet, face } => {
                let face = usize::from(face);
                let (v, n) = (s.vertices_of(tet), s.neighbor(tet, face));
                let below = s.vertices_of(n.tet())[n.face()];
                let corners = FACE[face].map(|i| v[i]);
                (0..3).map(|i| [v[face], corners[i], corners[(i + 1) % 3], below]).collect()
            }
        };
        s.replace(claimed, &new, slots);
    }
}

#[cfg(test)]
mod tests {
    use rayon::prelude::*;

    use super::*;
    use crate::engine::Engine;
    use crate::size::Largest;
    use crate::store::tests::bipyramid;

    fn worst(s: &Store) -> f64 {
        s.tets().map(|t| s.quality(t)).reduce(|| f64::INFINITY, f64::min)
    }

    fn swapped(mesh: &crate::store::tests::TetMesh) -> (Store, usize) {
        let mut s = Store::new(mesh).unwrap();
        // With this cap the edge between the tips of the low bipyramid is in the band
        let sizes = Sizes::new(&s, Largest::Everywhere(0.8), 2.3);
        let mut engine = Engine::new(&s, &sizes, false);
        engine.queue_all(&s);
        let swaps = engine.converge(&mut s, &Swap { sizes: &sizes });
        (s, swaps)
    }

    #[test]
    fn the_better_of_two_ways_to_fill_a_bipyramid_wins() {
        for (height, n_tets) in [(0.3, 3), (3.0, 2)] {
            let ways = [true, false].map(|has_edge| {
                let mesh = bipyramid(height, has_edge);
                let before = worst(&Store::new(&mesh).unwrap());
                let (s, _) = swapped(&mesh);
                assert_eq!(s.tets().count(), n_tets, "height {height}");
                (before, worst(&s))
            });
            let best = ways[0].0.max(ways[1].0);
            assert!(ways.iter().all(|way| (way.1 - best).abs() < 1e-12));
        }
    }

    #[test]
    fn tets_of_different_tags_stay_apart() {
        let mut mesh = bipyramid(3.0, true);
        mesh.tags = vec![1, 1, 2];
        assert_eq!(swapped(&mesh).1, 0);
    }
}
