use std::array::from_fn;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicI32, AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};

use arrayvec::ArrayVec;
use rayon::prelude::*;

use crate::adjacency::{self, Link};
use crate::geom::{EDGE, FACE, Point, center, det, face_key, quality};
use crate::mesh::{Error, validate};
use crate::order::{Curve, NONE, positions, sorted_by_key};

pub(crate) const MAX_RING: usize = 7;

/// A set beside the list of tets, as to look through the list takes 4% longer for a whole head.
#[derive(Debug, Default)]
pub(crate) struct Ball {
    pub(crate) tets: Vec<u32>,
    /// Open addressing with at least twice as many slots as tets, a power of 2.
    table: Vec<u32>,
}

impl Ball {
    const MIN_BITS: u32 = 8;

    fn clear(&mut self) {
        self.tets.clear();
        self.table.clear();
        self.table.resize(1 << Self::MIN_BITS, NONE);
    }

    #[inline(always)]
    fn insert(&mut self, t: u32) -> bool {
        if 2 * (self.tets.len() + 1) > self.table.len() {
            let mut table = vec![NONE; 2 * self.table.len()];
            self.tets.iter().for_each(|&u| _ = Self::place(&mut table, u));
            self.table = table;
        }
        let is_new = Self::place(&mut self.table, t);
        if is_new {
            self.tets.push(t);
        }
        is_new
    }

    #[inline(always)]
    fn place(table: &mut [u32], t: u32) -> bool {
        let mask = table.len() - 1;
        let mut slot = (t.wrapping_mul(0x9e37_79b1) >> (u32::BITS - table.len().trailing_zeros())) as usize;
        while table[slot] != NONE && table[slot] != t {
            slot = (slot + 1) & mask;
        }
        std::mem::replace(&mut table[slot], t) == NONE
    }
}

/// Together and aligned, as a walk through the mesh reads both of every tet it comes to.
#[repr(align(32))]
#[derive(Debug)]
struct Tet {
    vertices: [AtomicU32; 4],
    neighbors: [AtomicU32; 4],
}

impl Tet {
    fn new(vertices: [u32; 4], neighbors: [Link; 4]) -> Self {
        Self { vertices: vertices.map(AtomicU32::new), neighbors: neighbors.map(|n| AtomicU32::new(n.to_bits())) }
    }
}

impl Default for Tet {
    fn default() -> Self {
        Self::new([NONE; 4], [Link::OUTSIDE; 4])
    }
}

#[repr(align(32))]
#[derive(Debug, Default)]
struct Vertex {
    position: [AtomicU64; 3],
    size: AtomicU64,
}

/// Relaxed atomics take as long as plain memory. Every round first decides who writes what, so that nothing is read while
/// another thread writes it.
#[derive(Debug)]
pub(crate) struct Store {
    cells: Vec<Tet>,
    qualities: Vec<AtomicU32>,
    tags: Vec<AtomicI32>,
    vertices: Vec<Vertex>,
    /// A tet of each vertex, in the lower half. The upper half makes later ones win.
    hints: Vec<AtomicU64>,
    n_frozen: u32,
    /// Counts the rounds of changes, over all calls, so that the latest hint of a vertex wins.
    epoch: u32,
    free_cells: Vec<u32>,
    free_vertices: Vec<u32>,
}

#[derive(Debug)]
pub(crate) struct Compact {
    pub(crate) points: Vec<Point>,
    pub(crate) tets: Vec<[u32; 4]>,
    pub(crate) tags: Vec<i32>,
    /// Where each vertex of the store went, or NONE.
    pub(crate) index: Vec<u32>,
}

pub(crate) struct Ring {
    pub(crate) a: u32,
    pub(crate) b: u32,
    pub(crate) tets: ArrayVec<u32, MAX_RING>,
    pub(crate) vertices: ArrayVec<u32, MAX_RING>,
}

fn store_quality(corners: [Point; 4]) -> u32 {
    (quality(corners) as f32).to_bits()
}

impl Store {
    #[cfg(test)]
    pub(crate) fn new(mesh: &tests::TetMesh) -> Result<Self, Error> {
        Self::with_kept(mesh, &[])
    }

    #[cfg(test)]
    pub(crate) fn with_kept(mesh: &tests::TetMesh, kept: &[[u32; 3]]) -> Result<Self, Error> {
        Self::build(&mesh.points, &mesh.tets, &mesh.tags, kept).map(|(store, _)| store)
    }

    /// A store in which the faces between tets of different tags, the faces on the outside, and the given faces stay,
    /// and so do their vertices. Tets may have either orientation. Also returns where each vertex went, or NONE.
    pub(crate) fn build(
        points: &[Point],
        tets: &[[u32; 4]],
        tags: &[i32],
        kept: &[[u32; 3]],
    ) -> Result<(Self, Vec<u32>), Error> {
        validate(points, tets, tags)?;
        let corners = |t: usize| tets[t].map(|v| points[v as usize]);
        let curve = Curve::new(points);
        let order = sorted_by_key(tets.len(), |t| curve.key(center(corners(t))));
        let tags: Vec<i32> = order.par_iter().map(|&t| tags[t as usize]).collect();
        let tets: Vec<[u32; 4]> = order
            .par_iter()
            .map(|&t| {
                let [a, b, c, d] = tets[t as usize];
                if det(corners(t as usize)) > 0.0 { [a, b, c, d] } else { [b, a, c, d] }
            })
            .collect();
        let mut adjacent = adjacency::build(&tets, points.len(), kept).map_err(|e| match e {
            Error::NonManifoldFace { tet } => Error::NonManifoldFace { tet: order[tet] as usize },
            e => e,
        })?;
        let folded = tets.par_iter().zip(&adjacent).position_first(|(v, around)| {
            // From opposite sides, the vertices of a face are seen in opposite order.
            (0..4).filter(|&f| !around[f].is_outside()).any(|f| {
                let here = FACE[f].map(|i| v[i]);
                let mut there = FACE[around[f].face()].map(|i| tets[around[f].tet() as usize][i]);
                (0..3).any(|_| {
                    there.rotate_left(1);
                    here == there
                })
            })
        });
        if let Some(t) = folded {
            return Err(Error::Folded { tet: order[t] as usize });
        }
        adjacent.par_iter_mut().zip(&tags).for_each(|(links, tag)| {
            for n in links.iter_mut().filter(|n| !n.is_frozen() && tags[n.tet() as usize] != *tag) {
                *n = n.frozen();
            }
        });

        const FROZEN: u8 = 0;
        const INNER: u8 = 1;
        const UNUSED: u8 = 2;
        let kind: Vec<AtomicU8> = rayon::iter::repeat_n(UNUSED, points.len()).map(AtomicU8::new).collect();
        tets.par_iter().zip(&adjacent).for_each(|(v, around)| {
            for v in v {
                kind[*v as usize].fetch_min(INNER, Relaxed);
            }
            for f in (0..4).filter(|&f| around[f].is_frozen()) {
                for i in FACE[f] {
                    kind[v[i] as usize].store(FROZEN, Relaxed);
                }
            }
        });
        let kind: Vec<u8> = kind.into_iter().map(AtomicU8::into_inner).collect();
        // Frozen vertices come first, so that the index tells whether a vertex may move.
        let mut source = sorted_by_key(points.len(), |v| (kind[v], curve.key(points[v])));
        source.truncate(kind.par_iter().filter(|&&k| k != UNUSED).count());
        let index = positions(&source, points.len());

        let store = Self {
            cells: tets.par_iter().zip(adjacent).map(|(v, n)| Tet::new(v.map(|v| index[v as usize]), n)).collect(),
            qualities: tets
                .par_iter()
                .map(|v| store_quality(v.map(|v| points[v as usize])))
                .map(AtomicU32::new)
                .collect(),
            tags: tags.into_par_iter().map(AtomicI32::new).collect(),
            vertices: source
                .par_iter()
                .map(|&v| Vertex {
                    position: points[v as usize].map(|c| AtomicU64::new(c.to_bits())),
                    size: AtomicU64::default(),
                })
                .collect(),
            hints: rayon::iter::repeat_n(u64::MAX, source.len()).map(AtomicU64::new).collect(),
            n_frozen: kind.par_iter().filter(|&&k| k == FROZEN).count() as u32,
            epoch: 0,
            free_cells: Vec::new(),
            free_vertices: Vec::new(),
        };
        store.tets().for_each(|t| store.hint(t));
        Ok((store, index))
    }

    pub(crate) fn compact(&self) -> Compact {
        let tets: Vec<u32> = self.tets().collect();
        let is_used: Vec<AtomicU8> = rayon::iter::repeat_n(0, self.vertices.len()).map(AtomicU8::new).collect();
        tets.par_iter().flat_map_iter(|&t| self.vertices_of(t)).for_each(|v| is_used[v as usize].store(1, Relaxed));
        let points: Vec<Point> = (0..self.n_vertices()).into_par_iter().map(|v| self.position(v)).collect();
        let curve = Curve::new(&points);
        let mut order = sorted_by_key(points.len(), |v| (is_used[v].load(Relaxed) == 0, curve.key(points[v])));
        order.truncate(is_used.into_par_iter().filter(|u| u.load(Relaxed) == 1).count());
        let index = positions(&order, points.len());
        let sorted = sorted_by_key(tets.len(), |i| curve.key(center(self.corners(tets[i]))));
        let sorted = sorted.par_iter().map(|&i| tets[i as usize]);
        Compact {
            points: order.par_iter().map(|&v| points[v as usize]).collect(),
            tets: sorted.clone().map(|t| self.vertices_of(t).map(|v| index[v as usize])).collect(),
            tags: sorted.map(|t| self.tags[t as usize].load(Relaxed)).collect(),
            index,
        }
    }

    pub(crate) fn n_cells(&self) -> u32 {
        self.cells.len() as u32
    }

    pub(crate) fn n_vertices(&self) -> u32 {
        self.vertices.len() as u32
    }

    /// All tets. Not every cell is one.
    pub(crate) fn tets(&self) -> impl ParallelIterator<Item = u32> {
        (0..self.n_cells()).into_par_iter().with_min_len(4096).filter(|&t| self.is_tet(t))
    }

    #[inline(always)]
    pub(crate) fn is_tet(&self, t: u32) -> bool {
        self.cells[t as usize].vertices[0].load(Relaxed) != NONE
    }

    #[inline(always)]
    pub(crate) fn is_frozen(&self, v: u32) -> bool {
        v < self.n_frozen
    }

    #[inline(always)]
    pub(crate) fn vertices_of(&self, t: u32) -> [u32; 4] {
        self.cells[t as usize].vertices.each_ref().map(|v| v.load(Relaxed))
    }

    #[inline(always)]
    pub(crate) fn neighbors(&self, t: u32) -> [Link; 4] {
        self.cells[t as usize].neighbors.each_ref().map(|n| Link::from_bits(n.load(Relaxed)))
    }

    #[inline(always)]
    pub(crate) fn neighbor(&self, t: u32, face: usize) -> Link {
        Link::from_bits(self.cells[t as usize].neighbors[face].load(Relaxed))
    }

    #[inline(always)]
    pub(crate) fn quality(&self, t: u32) -> f64 {
        f32::from_bits(self.qualities[t as usize].load(Relaxed)).into()
    }

    #[inline(always)]
    pub(crate) fn position(&self, v: u32) -> Point {
        self.vertices[v as usize].position.each_ref().map(|c| f64::from_bits(c.load(Relaxed)))
    }

    #[inline(always)]
    pub(crate) fn corners(&self, t: u32) -> [Point; 4] {
        self.vertices_of(t).map(|v| self.position(v))
    }

    #[inline(always)]
    pub(crate) fn size(&self, v: u32) -> f64 {
        f64::from_bits(self.vertices[v as usize].size.load(Relaxed))
    }

    pub(crate) fn set_size(&self, v: u32, size: f64) {
        self.vertices[v as usize].size.store(size.to_bits(), Relaxed);
    }

    pub(crate) fn set_position(&self, v: u32, p: Point) {
        for (to, c) in self.vertices[v as usize].position.iter().zip(p) {
            to.store(c.to_bits(), Relaxed);
        }
    }

    pub(crate) fn update_quality(&self, t: u32) {
        self.qualities[t as usize].store(store_quality(self.corners(t)), Relaxed);
    }

    /// Whether `a` is the worse of the two. Of equals, one of them always is.
    #[inline(always)]
    pub(crate) fn is_worse(&self, a: u32, b: u32) -> bool {
        (self.quality(a), a) < (self.quality(b), b)
    }

    #[inline(always)]
    pub(crate) fn local(vertices: [u32; 4], v: u32) -> usize {
        // Each place is as likely as any other, which makes branches slow.
        (vertices[1] == v) as usize + 2 * (vertices[2] == v) as usize + 3 * (vertices[3] == v) as usize
    }

    /// Visits the other tets of the tag of `t` around one of its edges, with the vertex that each adds. Whether they go
    /// all the way around.
    #[inline(always)]
    fn walk_around(&self, t: u32, edge: usize, mut visit: impl FnMut(u32, u32) -> ControlFlow<()>) -> bool {
        let [_, _, first, last] = EDGE[edge];
        let mut pivot = self.vertices_of(t)[last];
        let mut next = self.neighbor(t, first);
        loop {
            if next.is_frozen() {
                return false;
            }
            let u = next.tet();
            if u == t {
                return true;
            }
            let v = self.vertices_of(u);
            let apex = v[next.face()];
            if visit(u, apex).is_break() {
                return false;
            }
            next = self.neighbor(u, Self::local(v, pivot));
            pivot = apex;
        }
    }

    #[inline(always)]
    fn ring_if(&self, t: u32, edge: usize, fits: impl Fn(u32) -> bool) -> Option<Ring> {
        let v = self.vertices_of(t);
        let [a, b, first, last] = EDGE[edge].map(|i| v[i]);
        let mut ring = Ring { a, b, tets: ArrayVec::new(), vertices: ArrayVec::new() };
        ring.tets.push(t);
        ring.vertices.extend([first, last]);
        let closed = self.walk_around(t, edge, |u, apex| {
            if !fits(u) || ring.tets.try_push(u).is_err() {
                return ControlFlow::Break(());
            }
            // The last one is the first again.
            let _ = ring.vertices.try_push(apex);
            ControlFlow::Continue(())
        });
        ring.vertices.truncate(ring.tets.len());
        (closed && ring.tets.len() >= 3).then_some(ring)
    }

    /// The tets around an edge, starting with `t`, if none of them is worse and there are not too many.
    #[inline]
    pub(crate) fn owned_ring(&self, t: u32, edge: usize) -> Option<Ring> {
        self.ring_if(t, edge, |u| !self.is_worse(u, t))
    }

    /// The tets around an edge that is known to have a ring.
    pub(crate) fn ring(&self, t: u32, edge: usize) -> Ring {
        self.ring_if(t, edge, |_| true).expect("the edge should still have a ring")
    }

    /// None if the edge is on a frozen face or has more than `N` tets.
    pub(crate) fn tets_around<const N: usize>(&self, t: u32, edge: usize) -> Option<ArrayVec<u32, N>> {
        let mut tets = ArrayVec::new();
        tets.push(t);
        let closed = self.walk_around(t, edge, |u, _| match tets.try_push(u) {
            Ok(()) => ControlFlow::Continue(()),
            Err(_) => ControlFlow::Break(()),
        });
        closed.then_some(tets)
    }

    /// `v` is a vertex of `t`. False if it is on a frozen face.
    #[inline]
    pub(crate) fn ball(&self, t: u32, v: u32, ball: &mut Ball) -> bool {
        ball.clear();
        ball.insert(t);
        let mut i = 0;
        while let Some(&u) = ball.tets.get(i) {
            for (w, n) in self.vertices_of(u).into_iter().zip(self.neighbors(u)) {
                if w == v {
                    continue;
                }
                if n.is_frozen() {
                    return false;
                }
                ball.insert(n.tet());
            }
            i += 1;
        }
        true
    }

    pub(crate) fn advance(&mut self) {
        self.epoch += 1;
    }

    /// Makes `t` the tet to find its vertices by, unless another one of the same round has a lower index.
    fn hint(&self, t: u32) {
        for v in self.vertices_of(t) {
            self.hints[v as usize].fetch_min(u64::from(!self.epoch) << 32 | u64::from(t), Relaxed);
        }
    }

    pub(crate) fn tet_of(&self, v: u32) -> Option<u32> {
        let t = self.hints[v as usize].load(Relaxed) as u32;
        (t != NONE && self.vertices_of(t).contains(&v)).then_some(t)
    }

    /// Loads what is around some tets, so that the cache misses for all of them overlap. A whole head takes 5% longer
    /// on one thread without it, and 2% longer on 32.
    pub(crate) fn warm(&self, tets: impl Iterator<Item = u32> + Clone) {
        let mut sum = tets.clone().fold(0, |sum, t| sum ^ self.neighbor(t, 0).to_bits());
        for n in tets.clone().flat_map(|t| self.neighbors(t)).filter(|n| !n.is_frozen()) {
            sum ^= self.neighbor(n.tet(), 0).to_bits() ^ self.qualities[n.tet() as usize].load(Relaxed);
        }
        for v in tets.flat_map(|t| self.vertices_of(t)).filter(|&v| v != NONE) {
            sum ^= self.vertices[v as usize].size.load(Relaxed) as u32;
        }
        std::hint::black_box(sum);
    }

    /// The cell may be past the end until `grow`.
    pub(crate) fn take_cell(&mut self, n_cells: &mut u32) -> u32 {
        self.free_cells.pop().unwrap_or_else(|| {
            *n_cells += 1;
            *n_cells - 1
        })
    }

    pub(crate) fn take_vertex(&mut self, n_vertices: &mut u32) -> u32 {
        self.free_vertices.pop().unwrap_or_else(|| {
            *n_vertices += 1;
            *n_vertices - 1
        })
    }

    pub(crate) fn release(&mut self, cells: &[u32], vertices: &[u32]) {
        self.free_cells.extend_from_slice(cells);
        self.free_vertices.extend_from_slice(vertices);
    }

    pub(crate) fn grow(&mut self, n_cells: u32, n_vertices: u32) {
        // Past this a link would read as one to another tet, or as the outside
        assert!(n_cells < Link::MAX_TETS, "the mesh has grown to {n_cells} tets, more than links can tell apart");
        self.cells.resize_with(n_cells as usize, Tet::default);
        self.qualities.resize_with(n_cells as usize, AtomicU32::default);
        self.tags.resize_with(n_cells as usize, AtomicI32::default);
        self.vertices.resize_with(n_vertices as usize, Vertex::default);
        self.hints.resize_with(n_vertices as usize, || AtomicU64::new(u64::MAX));
    }

    /// Puts `new` into `slots` in the place of the tets `old`, which have to fill the same space.
    pub(crate) fn replace(&self, old: &[u32], new: &[[u32; 4]], slots: &[u32]) {
        let tag = self.tags[old[0] as usize].load(Relaxed);
        // Faces with one side only, and what is there
        let mut open: Vec<([u32; 3], Link)> = Vec::with_capacity(4 * old.len());
        for &t in old {
            let v = self.vertices_of(t);
            for (f, n) in self.neighbors(t).into_iter().enumerate() {
                if n.is_frozen() || !old.contains(&n.tet()) {
                    open.push((face_key(v, f), n));
                }
            }
        }
        let set = |of: Link, to: Link| self.cells[of.tet() as usize].neighbors[of.face()].store(to.to_bits(), Relaxed);
        for (&t, v) in slots.iter().zip(new) {
            for (to, v) in self.cells[t as usize].vertices.iter().zip(v) {
                to.store(*v, Relaxed);
            }
            self.tags[t as usize].store(tag, Relaxed);
            self.update_quality(t);
            self.hint(t);
            for f in 0..4 {
                let (corners, this) = (face_key(*v, f), Link::new(t, f));
                match open.iter().position(|o| o.0 == corners) {
                    Some(i) => {
                        let (_, other) = open.swap_remove(i);
                        set(this, other);
                        if !other.is_outside() {
                            set(other, if other.is_frozen() { this.frozen() } else { this });
                        }
                    }
                    None => open.push((corners, this)),
                }
            }
        }
        debug_assert!(open.is_empty(), "the new tets should have all faces of the old ones");
        for &t in old.iter().filter(|t| !slots.contains(t)) {
            self.cells[t as usize].vertices.iter().for_each(|v| v.store(NONE, Relaxed));
        }
    }

    pub(crate) fn place(&self, v: u32, p: Point, size: f64) {
        self.set_position(v, p);
        self.set_size(v, size);
    }

    pub(crate) fn faces_opposite(&self, tets: &[u32], v: u32) -> impl Iterator<Item = [u32; 3]> {
        tets.iter().map(move |&t| {
            let w = self.vertices_of(t);
            from_fn(|i| w[FACE[Self::local(w, v)][i]])
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[derive(Clone, Debug, Default, PartialEq)]
    pub(crate) struct TetMesh {
        pub(crate) points: Vec<Point>,
        pub(crate) tets: Vec<[u32; 4]>,
        pub(crate) tags: Vec<i32>,
    }

    /// 8 tets around the last vertex, which is at `x`.
    pub(crate) fn octahedron(x: Point) -> TetMesh {
        let mut points: Vec<Point> =
            (0..6).map(|i| from_fn(|axis| if axis == i / 2 { 1.0 - 2.0 * (i % 2) as f64 } else { 0.0 })).collect();
        points.push(x);
        let tets = (0..8).map(|i| [6, i & 1, 2 + (i >> 1 & 1), 4 + (i >> 2)]).collect();
        TetMesh { points, tets, tags: vec![1; 8] }
    }

    /// 3 tets around an edge along the third axis, or the 2 tets with the same outside.
    pub(crate) fn bipyramid(height: f64, has_edge: bool) -> TetMesh {
        let corner = |i: f64| [(i * 2.0).cos(), (i * 2.0).sin(), 0.0];
        let points = vec![corner(0.0), corner(1.0), corner(2.0), [0.0, 0.0, height], [0.0, 0.0, -height]];
        let tets =
            if has_edge { vec![[3, 4, 0, 1], [3, 4, 1, 2], [3, 4, 2, 0]] } else { vec![[0, 1, 2, 3], [0, 1, 2, 4]] };
        let tags = vec![1; tets.len()];
        TetMesh { points, tets, tags }
    }

    fn neighbors_agree(s: &Store) -> bool {
        s.tets().all(|t| {
            s.neighbors(t).into_iter().enumerate().filter(|(_, n)| !n.is_outside()).all(|(f, n)| {
                let (mut here, mut there) =
                    (FACE[f].map(|i| s.vertices_of(t)[i]), FACE[n.face()].map(|i| s.vertices_of(n.tet())[i]));
                here.sort_unstable();
                there.sort_unstable();
                let back = s.neighbor(n.tet(), n.face());
                (back.tet(), back.face(), back.is_frozen()) == (t, f, n.is_frozen()) && here == there
            })
        })
    }

    #[test]
    fn vertices_on_the_outside_are_frozen() {
        let s = Store::new(&octahedron([0.1; 3])).unwrap();
        assert!((0..6).all(|v| s.is_frozen(v)));
        assert!(!s.is_frozen(6));
        assert!(neighbors_agree(&s));
    }

    #[test]
    fn given_faces_stay_inside_a_tag() {
        // An octahedron of one tag around a center: no face inside it stays unless it is given
        let mesh = octahedron([0.1; 3]);
        let inner = (0..mesh.tets.len()).find_map(|t| {
            let face = [mesh.tets[t][0], mesh.tets[t][1], mesh.tets[t][2]];
            face.contains(&6).then_some(face)
        });
        let face = inner.unwrap();
        assert!(!Store::new(&mesh).unwrap().is_frozen(6));
        assert!(Store::with_kept(&mesh, &[face]).unwrap().is_frozen(6));
    }

    #[test]
    fn vertices_between_tags_are_frozen() {
        let mut mesh = octahedron([0.1; 3]);
        mesh.tags[..4].fill(2);
        assert!(Store::new(&mesh).unwrap().is_frozen(6));
    }

    #[test]
    fn walks_find_all_tets() {
        let s = Store::new(&octahedron([0.1; 3])).unwrap();
        let mut ball = Ball::default();
        assert!(s.ball(s.tet_of(6).unwrap(), 6, &mut ball));
        ball.tets.sort_unstable();
        assert!(ball.tets.iter().copied().eq(0..8));
        assert!(!s.ball(0, s.vertices_of(0).into_iter().find(|&v| v != 6).unwrap(), &mut ball));
        for (edge, ends) in EDGE.map(|e| [e[0], e[1]]).into_iter().enumerate() {
            let has_inner = ends.iter().any(|&i| s.vertices_of(0)[i] == 6);
            assert_eq!(s.tets_around::<8>(0, edge).map(|tets| tets.len()), has_inner.then_some(4));
            assert_eq!(s.tets_around::<3>(0, edge), None);
        }
    }

    #[test]
    fn balls_grow_past_the_first_table() {
        let mut ball = Ball::default();
        ball.clear();
        let tets: Vec<u32> = (0..1000).map(|i| i * 7919 % 4093).collect();
        assert!(tets.iter().chain(&tets).filter(|&&t| ball.insert(t)).count() == 1000);
        assert_eq!(ball.tets, tets);
        assert!(ball.table.len() >= 2000 && ball.table.len().is_power_of_two());
    }

    #[test]
    fn replaced_tets_are_connected() {
        let mesh = octahedron([0.1; 3]);
        let s = Store::new(&mesh).unwrap();
        let mut ball = Ball::default();
        assert!(s.ball(0, 6, &mut ball));
        let ball = ball.tets;
        let to = s.vertices_of(0).into_iter().find(|&v| v != 6).unwrap();
        let kept = s.faces_opposite(&ball, 6).filter(|f| !f.contains(&to));
        let new: Vec<[u32; 4]> = kept.map(|[a, b, c]| [to, a, b, c]).collect();
        s.replace(&ball, &new, &ball[..new.len()]);
        assert_eq!(s.tets().count(), 4);
        assert!(neighbors_agree(&s));
        assert_eq!(s.tet_of(6), None);
    }

    #[test]
    fn a_mesh_comes_back_unchanged() {
        let mesh = octahedron([0.1, 0.2, 0.3]);
        let (store, index) = Store::build(&mesh.points, &mesh.tets, &mesh.tags, &[]).unwrap();
        let Compact { points, tets, tags, index: now } = store.compact();
        assert_eq!((points.len(), tets.len(), tags), (7, 8, vec![1; 8]));
        assert!(mesh.points.iter().zip(index).all(|(p, v)| points[now[v as usize] as usize] == *p));
        assert!(tets.iter().all(|t| det(t.map(|v| points[v as usize])) > 0.0));
    }

    #[test]
    fn unsuitable_meshes_are_errors() {
        let mut mesh = octahedron([0.1; 3]);
        mesh.points[6] = [3.0, 0.1, 0.1];
        assert!(matches!(Store::new(&mesh), Err(Error::Folded { .. })));
        let mut mesh = octahedron([0.1; 3]);
        mesh.tets.extend([mesh.tets[2]; 2]);
        mesh.tags.extend([1; 2]);
        assert!(matches!(Store::new(&mesh), Err(Error::NonManifoldFace { .. })));
    }
}
