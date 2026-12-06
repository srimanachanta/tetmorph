use crate::engine::{Footprint, Operator, Proposal, Queue};
use crate::geom::{Point, add_scaled, cross, det, distance, dot, quality, sub};
use crate::improve::{FLOOR, TARGET};
use crate::size::{Sizes, compare};
use crate::store::{Ball, Store};
use crate::swap::required;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Shift<'a> {
    pub(crate) sizes: &'a Sizes<'a>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    vertex: u32,
    to: Point,
    size: f64,
}

pub(crate) struct Star<'a> {
    pub(crate) faces: &'a [[Point; 3]],
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Place {
    pub(crate) at: Point,
    pub(crate) worst: f64,
    /// The face with the worst quality.
    face: usize,
}

impl Star<'_> {
    /// The place, if all qualities there are above `limit`.
    #[inline(always)]
    pub(crate) fn place(&self, at: Point, limit: f64) -> Option<Place> {
        let mut place = Place { at, worst: f64::INFINITY, face: 0 };
        for (face, &[a, b, c]) in self.faces.iter().enumerate() {
            let q = quality([at, a, b, c]);
            if q < place.worst {
                if q <= limit {
                    return None;
                }
                (place.worst, place.face) = (q, face);
            }
        }
        Some(place)
    }

    /// The direction in which the quality at a face grows the most, and how far a step may reach.
    fn uphill(&self, place: &Place) -> Option<(Point, f64)> {
        let [a, b, c] = self.faces[place.face];
        let (xa, xb, xc) = (sub(a, place.at), sub(b, place.at), sub(c, place.at));
        let (ab, bc, ca) = (sub(b, a), sub(c, b), sub(a, c));
        let volume = dot(xa, cross(xb, xc));
        let edges = dot(xa, xa) + dot(xb, xb) + dot(xc, xc) + dot(bc, bc) + dot(ca, ca) + dot(ab, ab);
        // The gradient of the logarithm of the quality, which is volume / edges^1.5
        let normal = cross(ab, bc);
        let uphill: Point = std::array::from_fn(|i| -normal[i] / volume + 3.0 * (xa[i] + xb[i] + xc[i]) / edges);
        let reach = (edges / 6.0).sqrt() / dot(uphill, uphill).sqrt();
        (volume > 0.0 && reach.is_finite()).then_some((uphill, reach))
    }

    pub(crate) fn climb(&self, from: Place, iterations: usize) -> Place {
        let better = |place: &Place| {
            let (uphill, reach) = self.uphill(place)?;
            let steps = [0.3, 0.1, 0.03].into_iter();
            steps.map(|step| add_scaled(place.at, step * reach, uphill)).find_map(|to| self.place(to, place.worst))
        };
        std::iter::successors(Some(from), better).take(iterations + 1).last().unwrap_or(from)
    }
}

#[derive(Debug, Default)]
pub(crate) struct Scratch {
    ball: Ball,
    faces: Vec<[Point; 3]>,
    link: Vec<u32>,
    old: Vec<u32>,
    new: Vec<u32>,
}

impl Operator for Shift<'_> {
    type Plan = Plan;
    type Scratch = Scratch;

    const QUEUE: Queue = Queue::ShiftVertices;

    fn warm(&self, s: &Store, items: &[u32]) {
        s.warm_around_vertices(items);
    }

    fn propose(&self, s: &Store, vertex: u32, scratch: &mut Scratch, foot: &mut Footprint) -> Option<Proposal<Plan>> {
        if !s.ball(s.tet_of(vertex)?, vertex, &mut scratch.ball) {
            return None;
        }
        let qualities = scratch.ball.tets.iter().map(|&t| s.quality(t)).enumerate();
        let (at, worst) = qualities.min_by(|a, b| a.1.total_cmp(&b.1))?;
        if worst < TARGET { self.better_place(s, vertex, at, worst, scratch, foot) } else { None }
    }

    fn commit(&self, s: &Store, plan: &Plan, claimed: &[u32], _: &[u32], _: u32) {
        s.place(plan.vertex, plan.to, plan.size);
        claimed.iter().for_each(|&t| s.update_quality(t));
    }
}

impl Shift<'_> {
    /// A move of a vertex with a ball whose worst tet has the index `at` in it.
    fn better_place(
        &self,
        s: &Store,
        vertex: u32,
        at: usize,
        worst: f64,
        scratch: &mut Scratch,
        foot: &mut Footprint,
    ) -> Option<Proposal<Plan>> {
        let Scratch { ball, faces, link, old, new } = scratch;
        let ball = &mut ball.tets;
        // Most attempts fail, and most of those on the tet that is the worst already.
        ball.swap(0, at);

        let x = s.position(vertex);
        faces.clear();
        faces.extend(s.faces_opposite(ball, vertex).map(|f| f.map(|v| s.position(v))));
        let star = Star { faces };
        let (mut pull, mut weight) = ([0.0; 3], 0.0);
        for &[a, b, c] in star.faces {
            let volume = det([x, a, b, c]);
            weight += volume;
            for i in 0..3 {
                pull[i] += 0.25 * volume * (a[i] + b[i] + c[i] - 3.0 * x[i]);
            }
        }
        let limit = required(worst);
        let centered =
            [1.0, 0.5, 0.25].into_iter().find_map(|scale| star.place(add_scaled(x, scale / weight, pull), limit));
        let start = centered.unwrap_or(Place { at: x, worst, face: 0 });
        let Place { at: best, worst: reached, .. } = star.climb(start, 3);
        if reached <= limit {
            return None;
        }
        // Below the floor a better tet is worth edges out of the band. Above it, the vertex takes the whole step or a
        // part of it that makes the worst tet better and leaves its edges as close to the band as they are.
        let (to, size) = if worst < FLOOR {
            (best, self.sizes.at(best))
        } else {
            link.clear();
            link.extend(s.faces_opposite(ball, vertex).flatten());
            link.sort_unstable();
            link.dedup();
            let levels = |at: Point, size: f64, levels: &mut Vec<u32>| {
                levels.clear();
                levels.extend(link.iter().map(|&w| self.sizes.level_of(distance(at, s.position(w)), size, s.size(w))));
            };
            [1.0, 0.5, 0.25].into_iter().find_map(|part| {
                let at = add_scaled(x, part, sub(best, x));
                if part < 1.0 && star.place(at, limit).is_none() {
                    return None;
                }
                let size = self.sizes.at(at);
                levels(x, s.size(vertex), old);
                levels(at, size, new);
                compare(old, new).is_le().then_some((at, size))
            })?
        };
        foot.claim(ball);
        Some(Proposal {
            quality: worst,
            plan: Plan { vertex, to, size },
            n_new: None,
            adds_vertex: false,
            removes_vertex: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use rayon::prelude::*;

    use super::*;
    use crate::engine::Engine;
    use crate::size::Largest;
    use crate::store::tests::octahedron;

    fn shifted(x: Point) -> (Store, usize) {
        let mut s = Store::new(&octahedron(x)).unwrap();
        // With this cap the edges at the center are in the band wherever it is
        let sizes = Sizes::new(&s, Largest::Everywhere(1.5), 2.3);
        let mut engine = Engine::new(&s, &sizes, false);
        engine.queue_all(&s);
        let moves = engine.converge(&mut s, &Shift { sizes: &sizes });
        assert_eq!(s.size(6), sizes.at(s.position(6)), "the size is that of the position");
        (s, moves)
    }

    #[test]
    fn a_vertex_moves_until_the_tets_around_it_are_good() {
        let x = [0.6, 0.2, -0.1];
        let worst = |s: &Store| s.tets().map(|t| s.quality(t)).reduce(|| f64::INFINITY, f64::min);
        assert!(worst(&Store::new(&octahedron(x)).unwrap()) < TARGET);
        let (s, moves) = shifted(x);
        assert!(moves > 0 && worst(&s) >= TARGET, "{}", worst(&s));
        assert!(s.tets().all(|t| s.quality(t) == f64::from(quality(s.corners(t)) as f32)));
    }

    #[test]
    fn good_enough_is_left_alone() {
        let x = [0.1, 0.0, 0.0];
        let (s, moves) = shifted(x);
        assert_eq!((moves, s.position(6)), (0, x));
    }
}
