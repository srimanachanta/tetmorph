use crate::engine::{Footprint, Operator, Proposal, Queue};
use crate::geom::{CERTAIN, Point, distance};
use crate::improve::FLOOR;
use crate::shift::Star;
use crate::size::{Sizes, compare, relative_length};
use crate::store::{Ball, Store};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Collapse<'a> {
    pub(crate) sizes: &'a Sizes<'a>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    from: u32,
    to: u32,
}

fn kept_faces(s: &Store, ball: &[u32], from: u32, to: u32) -> impl Iterator<Item = [u32; 3]> {
    s.faces_opposite(ball, from).filter(move |f| !f.contains(&to))
}

#[derive(Debug, Default)]
pub(crate) struct Scratch {
    ball: Ball,
    near: Vec<(f64, u32)>,
    faces: Vec<[Point; 3]>,
    edges: Edges,
}

#[derive(Debug, Default)]
struct Edges {
    link: Vec<u32>,
    joined: Vec<u32>,
    old: Vec<u32>,
    new: Vec<u32>,
}

impl Collapse<'_> {
    /// Whether the edges that the merge makes are closer to the band than the edges at the vertex that goes, and none
    /// of them is a long one across a layer. The vertex that goes is not on a kept face, so no edge that goes is one.
    fn shrinks(&self, s: &Store, ball: &[u32], from: u32, to: u32, edges: &mut Edges) -> bool {
        let Edges { link, joined, old, new } = edges;
        link.clear();
        link.extend(s.faces_opposite(ball, from).flatten());
        link.sort_unstable();
        link.dedup();
        // The vertices that `to` has an edge to already
        joined.clear();
        joined.extend(s.faces_opposite(ball, from).filter(|f| f.contains(&to)).flatten());
        joined.sort_unstable();
        joined.dedup();
        let made = || link.iter().copied().filter(|w| joined.binary_search(w).is_err());
        if made().any(|w| self.sizes.span_level(s, to, w) > 0) {
            return false;
        }
        old.clear();
        old.extend(link.iter().map(|&w| self.sizes.level(s, from, w)));
        new.clear();
        new.extend(made().map(|w| self.sizes.level(s, to, w)));
        compare(old, new).is_lt()
    }
}

impl Operator for Collapse<'_> {
    type Plan = Plan;
    type Scratch = Scratch;

    const QUEUE: Queue = Queue::CollapseVertices;

    fn warm(&self, s: &Store, items: &[u32]) {
        s.warm_around_vertices(items);
    }

    fn propose(&self, s: &Store, from: u32, scratch: &mut Scratch, foot: &mut Footprint) -> Option<Proposal<Plan>> {
        let Scratch { ball, near, faces, edges } = scratch;
        if !s.ball(s.tet_of(from)?, from, ball) {
            return None;
        }
        let ball = &ball.tets;
        let (x, size) = (s.position(from), s.size(from));
        near.clear();
        near.extend(
            s.faces_opposite(ball, from)
                .flatten()
                .map(|v| (relative_length(distance(x, s.position(v)), size, s.size(v)), v))
                .filter(|(length, _)| *length < self.sizes.short),
        );
        near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        near.dedup();

        let before = ball.iter().map(|&t| s.quality(t)).fold(f64::INFINITY, f64::min);
        // Whatever was there, what takes its place has a positive volume for certain
        let limit = before.clamp(CERTAIN, FLOOR);
        let mut n_new = 0;
        let &(length, to) = near.iter().find(|&&(_, to)| {
            faces.clear();
            faces.extend(kept_faces(s, ball, from, to).map(|f| f.map(|v| s.position(v))));
            n_new = faces.len();
            Star { faces }.place(s.position(to), limit).is_some() && self.shrinks(s, ball, from, to, edges)
        })?;
        foot.claim_to_replace(s, ball);
        Some(Proposal {
            // The shortest first
            quality: length,
            plan: Plan { from, to },
            n_new: Some(n_new),
            adds_vertex: false,
            removes_vertex: true,
        })
    }

    fn commit(&self, s: &Store, &Plan { from, to }: &Plan, claimed: &[u32], slots: &[u32], _: u32) {
        let new: Vec<[u32; 4]> = kept_faces(s, claimed, from, to).map(|[a, b, c]| [to, a, b, c]).collect();
        s.replace(claimed, &new, slots);
    }
}

#[cfg(test)]
mod tests {
    use rayon::prelude::*;

    use super::*;
    use crate::engine::Engine;
    use crate::size::Largest;
    use crate::store::tests::octahedron;

    fn collapse(cap: Largest) -> Store {
        let mut s = Store::new(&octahedron([0.1, 0.05, 0.02])).unwrap();
        let sizes = Sizes::new(&s, cap, 2.3);
        let mut engine = Engine::new(&s, &sizes, true);
        engine.queue_all(&s);
        engine.converge(&mut s, &Collapse { sizes: &sizes });
        s
    }

    #[test]
    fn a_vertex_in_the_way_goes() {
        // Sizes grow towards the center, so its edges are short there
        let s = collapse(Largest::Unbounded);
        assert_eq!(s.tets().count(), 4);
        assert!(s.tets().all(|t| s.quality(t) > 0.0));
        assert_eq!(s.tet_of(6), None);
    }

    #[test]
    fn a_vertex_that_fits_stays() {
        assert_eq!(collapse(Largest::Everywhere(1.2)).tets().count(), 8);
    }
}
