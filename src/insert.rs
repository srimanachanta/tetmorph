use arrayvec::ArrayVec;

use crate::adjacency::Link;
use crate::engine::{Footprint, Operator, Proposal, Queue};
use crate::geom::{CERTAIN, EDGE, FACE, Point, center, distance, midpoint};
use crate::improve::{FLOOR, MEND};
use crate::shift::Star;
use crate::size::{Sizes, excess, relative_length};
use crate::store::Store;

/// Edges with more tets than this are left for other operators to thin out first.
const MAX_AROUND: usize = 24;
const MAX_FACES: usize = 2 * MAX_AROUND;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Split<'a> {
    pub(crate) sizes: &'a Sizes<'a>,
}

/// Puts vertices among the tets that are bad enough for it, where that makes the worst of them better.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mend<'a> {
    pub(crate) sizes: &'a Sizes<'a>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    at: Point,
    size: f64,
}

struct Cavity {
    corners: ArrayVec<[u32; 3], MAX_FACES>,
    faces: ArrayVec<[Point; 3], MAX_FACES>,
}

impl Cavity {
    fn new(s: &Store, tets: &[u32]) -> Option<Self> {
        let mut corners = ArrayVec::new();
        for &t in tets {
            let v = s.vertices_of(t);
            for (f, n) in s.neighbors(t).into_iter().enumerate() {
                if n.is_frozen() || !tets.contains(&n.tet()) {
                    corners.try_push(FACE[f].map(|i| v[i])).ok()?;
                }
            }
        }
        let faces = corners.iter().map(|f: &[u32; 3]| f.map(|v| s.position(v))).collect();
        Some(Self { corners, faces })
    }

    fn star(&self) -> Star<'_> {
        Star { faces: &self.faces }
    }

    /// The vertices that a vertex at `x` gets an edge to, once for each face they are on, and how far they are.
    fn distances(&self, x: Point) -> impl Iterator<Item = (u32, f64)> {
        let vertices = self.corners.iter().flatten().zip(self.faces.iter().flatten());
        vertices.map(move |(&v, &p)| (v, distance(x, p)))
    }

    fn propose(&self, s: &Store, tets: &[u32], quality: f64, plan: Plan, foot: &mut Footprint) -> Proposal<Plan> {
        foot.claim_to_replace(s, tets);
        Proposal { quality, plan, n_new: Some(self.corners.len()), adds_vertex: true, removes_vertex: false }
    }
}

fn fill(s: &Store, plan: &Plan, claimed: &[u32], slots: &[u32], vertex: u32) {
    let cavity = Cavity::new(s, claimed).expect("the space should still fit");
    s.place(vertex, plan.at, plan.size);
    let new: ArrayVec<[u32; 4], MAX_FACES> = cavity.corners.iter().map(|&[a, b, c]| [vertex, a, b, c]).collect();
    s.replace(claimed, &new, slots);
}

impl Split<'_> {
    fn split(&self, s: &Store, tet: u32, edge: usize) -> Option<(Cavity, ArrayVec<u32, MAX_AROUND>, Plan)> {
        let tets = s.tets_around::<MAX_AROUND>(tet, edge)?;
        // All of the tets come here with this edge.
        if tets.iter().any(|&t| t < tet) {
            return None;
        }
        let cavity = Cavity::new(s, &tets)?;
        let v = s.vertices_of(tet);
        let [a, b, ..] = EDGE[edge].map(|i| v[i]);
        let before = tets.iter().map(|&t| s.quality(t)).fold(f64::INFINITY, f64::min);
        // Whatever was there, what takes its place has a positive volume for certain
        let limit = before.clamp(CERTAIN, FLOOR);
        let place = cavity.star().place(midpoint(s.position(a), s.position(b)), 0.0)?;
        let place = if place.worst > limit { place } else { cavity.star().climb(place, 2) };
        if place.worst <= limit {
            return None;
        }
        let size = self.sizes.at(place.at);
        // An edge across a layer goes whatever its parts are like, as the new vertex is not on a kept face. Any other
        // one only if every new edge is closer to the band than it is.
        let old = self.sizes.level(s, a, b);
        let is_closer = |(w, d): (u32, f64)| self.sizes.level_of(d, size, s.size(w)) < old;
        if self.sizes.span_level(s, a, b) == 0 && !cavity.distances(place.at).all(is_closer) {
            return None;
        }
        Some((cavity, tets, Plan { at: place.at, size }))
    }
}

impl Operator for Split<'_> {
    type Plan = Plan;
    type Scratch = ();

    const QUEUE: Queue = Queue::SplitTets;

    fn warm(&self, s: &Store, items: &[u32]) {
        s.warm(items.iter().copied());
    }

    fn propose(&self, s: &Store, tet: u32, _: &mut (), foot: &mut Footprint) -> Option<Proposal<Plan>> {
        if !s.is_tet(tet) {
            return None;
        }
        let v = s.vertices_of(tet);
        let mut edges: ArrayVec<(f64, usize), 6> = EDGE
            .iter()
            .map(|&[i, j, _, _]| {
                let (a, b) = (v[i], v[j]);
                excess(relative_length(distance(s.position(a), s.position(b)), s.size(a), s.size(b)))
            })
            .zip(0..)
            .filter(|(excess, _)| *excess > 1.0)
            .collect();
        edges.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        edges.into_iter().find_map(|(excess, edge)| {
            let (cavity, tets, plan) = self.split(s, tet, edge)?;
            // The longest first
            Some(cavity.propose(s, &tets, 1.0 - 0.1 * excess, plan, foot))
        })
    }

    fn commit(&self, s: &Store, plan: &Plan, claimed: &[u32], slots: &[u32], vertex: u32) {
        fill(s, plan, claimed, slots, vertex);
    }
}

impl Operator for Mend<'_> {
    type Plan = Plan;
    type Scratch = ();

    const QUEUE: Queue = Queue::MendTets;

    fn warm(&self, s: &Store, items: &[u32]) {
        s.warm(items.iter().copied());
    }

    fn propose(&self, s: &Store, tet: u32, _: &mut (), foot: &mut Footprint) -> Option<Proposal<Plan>> {
        if !s.is_tet(tet) || s.quality(tet) >= MEND {
            return None;
        }
        let v = s.vertices_of(tet);
        // Below the floor a better tet is worth edges out of the band, above it is not
        let edges_matter = s.quality(tet) >= FLOOR;
        let mut limit = s.quality(tet) * 1.1 + 1e-3;
        let mut found = None;
        let mut attempt = |tets: ArrayVec<u32, MAX_AROUND>, x: Point| {
            let Some(cavity) = Cavity::new(s, &tets) else {
                return;
            };
            let Some(start) = cavity.star().place(x, 0.0) else { return };
            let place = cavity.star().climb(start, 6);
            if place.worst > limit {
                let size = self.sizes.at(place.at);
                if edges_matter && cavity.distances(place.at).any(|(w, d)| self.sizes.level_of(d, size, s.size(w)) > 0)
                {
                    return;
                }
                limit = place.worst;
                found = Some((cavity, tets, Plan { at: place.at, size }));
            }
        };
        for (edge, [i, j, _, _]) in EDGE.into_iter().enumerate() {
            if let Some(ring) = s.owned_ring(tet, edge) {
                let middle = midpoint(s.position(v[i]), s.position(v[j]));
                attempt(ring.tets.into_iter().collect(), middle);
            }
        }
        let open = s.neighbors(tet).into_iter().filter(|n| !n.is_frozen()).map(Link::tet);
        let tets: ArrayVec<u32, MAX_AROUND> = std::iter::once(tet).chain(open).collect();
        if tets.len() > 2 {
            attempt(tets, center(s.corners(tet)));
        }

        let (cavity, tets, plan) = found?;
        Some(cavity.propose(s, &tets, s.quality(tet), plan, foot))
    }

    fn commit(&self, s: &Store, plan: &Plan, claimed: &[u32], slots: &[u32], vertex: u32) {
        fill(s, plan, claimed, slots, vertex);
    }
}

#[cfg(test)]
mod tests {
    use rayon::prelude::*;

    use super::*;
    use crate::engine::Engine;
    use crate::size::Largest;
    use crate::store::tests::{TetMesh, bipyramid};

    fn split(cap: f64) -> Store {
        let mut s = Store::new(&bipyramid(1.0, true)).unwrap();
        let sizes = Sizes::new(&s, Largest::Everywhere(cap), 2.3);
        let mut engine = Engine::new(&s, &sizes, true);
        engine.queue_all(&s);
        engine.converge(&mut s, &Split { sizes: &sizes });
        s
    }

    #[test]
    fn a_long_edge_gets_a_vertex_in_the_middle() {
        // The edge between the tips is 2 long
        let s = split(1.0);
        assert_eq!((s.n_vertices(), s.tets().count()), (6, 6));
        assert!(distance(s.position(5), [0.0; 3]) < 0.2);
        assert_eq!(s.size(5), 1.0);
        assert!(s.tets().all(|t| s.quality(t) > 0.0));
    }

    #[test]
    fn an_edge_that_fits_stays() {
        assert_eq!(split(1.5).tets().count(), 3);
    }

    #[test]
    fn a_flat_tet_among_others_gets_a_vertex() {
        let points = vec![
            [1.0, 0.0, 0.05],
            [0.0, 1.0, -0.05],
            [-1.0, 0.0, 0.05],
            [0.0, -1.0, -0.05],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let tets = vec![[0, 1, 2, 3], [0, 1, 2, 4], [0, 2, 3, 4], [1, 2, 3, 5], [0, 1, 3, 5]];
        let mut s = Store::new(&TetMesh { points, tets, tags: vec![1; 5] }).unwrap();
        let sizes = Sizes::new(&s, Largest::Unbounded, 2.3);
        let mut engine = Engine::new(&s, &sizes, true);
        engine.queue_all(&s);
        assert_eq!(engine.round(&mut s, &Mend { sizes: &sizes }), Some(1));
        assert_eq!((s.n_vertices(), s.tets().count()), (7, 8));
        assert!(s.tets().all(|t| s.quality(t) > 0.7));
    }
}
