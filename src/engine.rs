use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use rayon::prelude::*;

use crate::adjacency::Link;
use crate::geom::{EDGE, distance};
use crate::improve::{MEND, TARGET};
use crate::order::NONE;
use crate::size::{Sizes, is_long, relative_length};
use crate::store::Store;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Queue {
    SwapTets,
    ShiftVertices,
    MendTets,
    SplitTets,
    CollapseVertices,
}

impl Queue {
    const ALL: [Self; 5] =
        [Self::SwapTets, Self::ShiftVertices, Self::MendTets, Self::SplitTets, Self::CollapseVertices];

    fn holds_vertices(self) -> bool {
        matches!(self, Self::ShiftVertices | Self::CollapseVertices)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Proposal<P> {
    /// The lower the quality at stake, the earlier its turn.
    pub(crate) quality: f64,
    pub(crate) plan: P,
    /// How many tets take the place of the claimed ones, unless those only change their shape.
    pub(crate) n_new: Option<usize>,
    pub(crate) adds_vertex: bool,
    pub(crate) removes_vertex: bool,
}

/// What a change writes to, and the tets next to that, which it only tells about their new neighbors.
#[derive(Debug, Default)]
pub(crate) struct Footprint {
    tets: Vec<u32>,
    n_claimed: usize,
}

impl Footprint {
    /// Claims tets that keep their neighbors.
    pub(crate) fn claim(&mut self, tets: &[u32]) {
        self.n_claimed = tets.len();
        self.tets.extend_from_slice(tets);
    }

    /// Claims tets that others will take the place of.
    pub(crate) fn claim_to_replace(&mut self, s: &Store, tets: &[u32]) {
        self.claim(tets);
        let around = tets.iter().flat_map(|&t| s.neighbors(t)).filter(|n| !n.is_outside()).map(Link::tet);
        self.tets.extend(around.filter(|n| !tets.contains(n)));
    }
}

pub(crate) trait Operator: Sync {
    type Plan: Copy + Send + Sync;
    type Scratch: Default;

    const QUEUE: Queue;

    /// May only depend on the shape of the tets that it claims, as other changes of the round are made to the rest.
    fn propose(
        &self,
        s: &Store,
        item: u32,
        scratch: &mut Self::Scratch,
        foot: &mut Footprint,
    ) -> Option<Proposal<Self::Plan>>;

    fn commit(&self, s: &Store, plan: &Self::Plan, claimed: &[u32], slots: &[u32], vertex: u32);
}

#[derive(Debug, Default)]
struct Bits(Vec<AtomicU64>);

impl Bits {
    fn grow(&mut self, n: u32) {
        let words = n.div_ceil(64) as usize;
        if self.0.len() < words {
            self.0.resize_with(words, AtomicU64::default);
        }
    }

    #[inline(always)]
    fn insert(&self, i: u32) {
        let (word, bit) = (&self.0[i as usize / 64], 1 << (i % 64));
        if word.load(Relaxed) & bit == 0 {
            word.fetch_or(bit, Relaxed);
        }
    }

    fn is_empty(&self) -> bool {
        self.0.par_iter().with_min_len(1 << 13).all(|word| word.load(Relaxed) == 0)
    }

    fn drain(&self) -> Vec<u32> {
        self.0
            .par_iter()
            .enumerate()
            .with_min_len(1 << 13)
            .filter(|(_, word)| word.load(Relaxed) != 0)
            .flat_map_iter(|(i, word)| {
                let rest = |bits: &u64| Some(bits & (bits - 1)).filter(|b| *b != 0);
                std::iter::successors(Some(word.swap(0, Relaxed)), rest)
                    .map(move |b| 64 * i as u32 + b.trailing_zeros())
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Open,
    Accepted,
    Rejected,
}

#[derive(Debug)]
struct Entry<P> {
    item: u32,
    key: u64,
    state: State,
    first: usize,
    n_claimed: usize,
    n_border: usize,
    proposal: Proposal<P>,
    extra: usize,
    vertex: u32,
}

impl<P> Entry<P> {
    fn claimed<'a>(&self, tets: &'a [u32]) -> &'a [u32] {
        &tets[self.first..][..self.n_claimed]
    }

    fn border<'a>(&self, tets: &'a [u32]) -> &'a [u32] {
        &tets[self.first + self.n_claimed..][..self.n_border]
    }
}

#[derive(Debug)]
struct Chunk<P> {
    entries: Vec<Entry<P>>,
    tets: Vec<u32>,
    changed: Vec<u32>,
}

impl<P> Chunk<P> {
    fn with(&self, state: State) -> impl Iterator<Item = &Entry<P>> {
        self.entries.iter().filter(move |e| e.state == state)
    }
}

/// Runs operators in rounds, with the same result for any number of threads.
///
/// A round evaluates all items of a queue on the same state of the mesh. Every proposal then writes its key into the tets
/// it would change, unless a higher one is there already. Those that keep all of their tets do not overlap and are made.
/// The highest of a set of unique keys does not depend on which thread is first.
#[derive(Debug)]
pub(crate) struct Engine {
    queues: [Bits; Queue::ALL.len()],
    locks: Vec<AtomicU64>,
    /// The upper bits of all keys of a round, so that those of earlier rounds do not matter.
    stamp: u64,
    /// Whether vertices come and go, so that tets may get a new vertex and edges are queued if they do not fit.
    insert: bool,
    short: f64,
}

/// Parts of the work that are scheduled as one. It has no influence on the result.
const CHUNK: usize = 256;
const WARM: usize = 16;
/// Proposals that only lost to others that lost too get another try, as to evaluate them again takes longer.
const PASSES: usize = 3;
const KEY_BITS: u32 = 48;

impl Engine {
    pub(crate) fn new(store: &Store, sizes: &Sizes, insert: bool) -> Self {
        let mut engine = Self { queues: Default::default(), locks: Vec::new(), stamp: 0, insert, short: sizes.short };
        engine.grow(store);
        engine
    }

    fn grow(&mut self, store: &Store) {
        let (tets, vertices) = (store.n_cells(), store.n_vertices());
        for (bits, queue) in self.queues.iter_mut().zip(Queue::ALL) {
            bits.grow(if queue.holds_vertices() { vertices } else { tets });
        }
        self.locks.resize_with(tets as usize, AtomicU64::default);
    }

    fn queue_tet(&self, store: &Store, t: u32) {
        let quality = store.quality(t);
        if quality < TARGET {
            self.queues[Queue::SwapTets as usize].insert(t);
        }
        if self.insert && quality < MEND {
            self.queues[Queue::MendTets as usize].insert(t);
        }
    }

    fn queue_vertices(&self, store: &Store, t: u32) {
        for v in store.vertices_of(t).into_iter().filter(|&v| !store.is_frozen(v)) {
            self.queues[Queue::ShiftVertices as usize].insert(v);
        }
    }

    fn queue_lengths(&self, store: &Store, t: u32) {
        let v = store.vertices_of(t);
        for (a, b) in EDGE.map(|[i, j, _, _]| (v[i], v[j])) {
            let length = distance(store.position(a), store.position(b));
            let length = relative_length(length, store.size(a), store.size(b));
            if is_long(length) {
                self.queues[Queue::SplitTets as usize].insert(t);
            } else if length < self.short {
                let free = [a, b].into_iter().filter(|&v| !store.is_frozen(v));
                free.for_each(|v| self.queues[Queue::CollapseVertices as usize].insert(v));
            }
        }
    }

    pub(crate) fn queue_all(&self, store: &Store) {
        store.tets().for_each(|t| {
            if store.quality(t) < TARGET {
                self.queue_tet(store, t);
                self.queue_vertices(store, t);
            }
            if self.insert {
                self.queue_lengths(store, t);
            }
        });
    }

    pub(crate) fn is_idle(&self) -> bool {
        self.queues.iter().all(Bits::is_empty)
    }

    pub(crate) fn converge<O: Operator>(&mut self, store: &mut Store, operator: &O) -> usize {
        std::iter::from_fn(|| self.round(store, operator)).sum()
    }

    /// The number of changes that one round of the operator made, or None if its queue was empty.
    pub(crate) fn round<O: Operator>(&mut self, store: &mut Store, operator: &O) -> Option<usize> {
        let queue = &self.queues[O::QUEUE as usize];
        let items = queue.drain();
        if items.is_empty() {
            return None;
        }
        store.advance();
        self.stamp += 1;
        if self.stamp >> (u64::BITS - KEY_BITS) != 0 {
            self.locks.par_iter_mut().for_each(|lock| *lock.get_mut() = 0);
            self.stamp = 1;
        }

        let mut chunks: Vec<Chunk<O::Plan>> =
            items.par_chunks(CHUNK).map(|items| self.evaluate(store, operator, items)).collect();
        self.reserve(&mut chunks);
        let made = self.commit(store, operator, &mut chunks);

        let queue = &self.queues[O::QUEUE as usize];
        chunks.par_iter().for_each(|chunk| {
            chunk.entries.iter().filter(|e| e.state != State::Accepted).for_each(|e| queue.insert(e.item));
            for &t in &chunk.changed {
                // Tets around the edges of `t` depend on it as well. To find them takes longer than it is worth, as
                // `queue_all` gets to them at the end.
                self.queue_tet(store, t);
                let open = store.neighbors(t).into_iter().filter(|n| !n.is_frozen());
                open.for_each(|n| self.queue_tet(store, n.tet()));
                self.queue_vertices(store, t);
                if self.insert {
                    self.queue_lengths(store, t);
                }
            }
        });
        Some(made)
    }

    fn evaluate<O: Operator>(&self, store: &Store, operator: &O, items: &[u32]) -> Chunk<O::Plan> {
        let mut entries = Vec::new();
        let mut foot = Footprint::default();
        let mut scratch = O::Scratch::default();
        for group in items.chunks(WARM) {
            if O::QUEUE.holds_vertices() {
                store.warm(group.iter().filter_map(|&v| store.tet_of(v)));
            } else {
                store.warm(group.iter().copied());
            }
            for &item in group {
                let first = foot.tets.len();
                let Some(proposal) = operator.propose(store, item, &mut scratch, &mut foot) else {
                    continue;
                };
                // The item as the last part makes keys unique, and mixed up, neighbors get different ranks.
                let rank = ((1.0 - proposal.quality.clamp(0.0, 1.0)) * 65000.0) as u64;
                entries.push(Entry {
                    item,
                    key: self.stamp << KEY_BITS | rank << 32 | u64::from(scramble(item)),
                    state: State::Open,
                    first,
                    n_claimed: foot.n_claimed,
                    n_border: foot.tets.len() - first - foot.n_claimed,
                    proposal,
                    extra: 0,
                    vertex: NONE,
                });
            }
        }
        Chunk { entries, tets: foot.tets, changed: Vec::new() }
    }

    fn reserve<P: Send + Sync>(&self, chunks: &mut [Chunk<P>]) {
        let lock = |t: u32| &self.locks[t as usize];
        let claimed = self.stamp << KEY_BITS | ((1 << KEY_BITS) - 1);
        let bordered = claimed - 1;
        for pass in 0..PASSES {
            if pass > 0 {
                chunks.par_iter_mut().for_each(|chunk| {
                    for e in chunk.entries.iter_mut().filter(|e| e.state == State::Open) {
                        let is_taken = e.claimed(&chunk.tets).iter().any(|&t| lock(t).load(Relaxed) >= bordered)
                            || e.border(&chunk.tets).iter().any(|&t| lock(t).load(Relaxed) == claimed);
                        if is_taken {
                            e.state = State::Rejected;
                        }
                        for &t in e.claimed(&chunk.tets) {
                            if lock(t).load(Relaxed) < bordered {
                                lock(t).store(0, Relaxed);
                            }
                        }
                    }
                });
            }
            chunks.par_iter().for_each(|chunk| {
                for e in chunk.with(State::Open) {
                    e.claimed(&chunk.tets).iter().for_each(|&t| {
                        lock(t).fetch_max(e.key, Relaxed);
                    });
                }
            });
            chunks.par_iter_mut().for_each(|chunk| {
                for e in chunk.entries.iter_mut().filter(|e| e.state == State::Open) {
                    let holds = |&t: &u32| lock(t).load(Relaxed) == e.key;
                    let is_free = |&t: &u32| matches!(lock(t).load(Relaxed), k if k < e.key || k == bordered);
                    if e.claimed(&chunk.tets).iter().all(holds) && e.border(&chunk.tets).iter().all(is_free) {
                        e.state = State::Accepted;
                    }
                }
            });
            chunks.par_iter().for_each(|chunk| {
                for e in chunk.with(State::Accepted) {
                    for (tets, mark) in [(e.claimed(&chunk.tets), claimed), (e.border(&chunk.tets), bordered)] {
                        tets.iter().for_each(|&t| {
                            lock(t).fetch_max(mark, Relaxed);
                        });
                    }
                }
            });
        }
    }

    fn commit<O: Operator>(&mut self, store: &mut Store, operator: &O, chunks: &mut [Chunk<O::Plan>]) -> usize {
        // What becomes free is for the next round, as this one may still read it.
        let (mut free_cells, mut free_vertices) = (Vec::new(), Vec::new());
        let mut extra = Vec::new();
        let (mut n_cells, mut n_vertices) = (store.n_cells(), store.n_vertices());
        for chunk in chunks.iter_mut() {
            for e in chunk.entries.iter_mut().filter(|e| e.state == State::Accepted) {
                let Some(n_new) = e.proposal.n_new else {
                    continue;
                };
                e.extra = extra.len();
                extra.extend((e.n_claimed..n_new).map(|_| store.take_cell(&mut n_cells)));
                free_cells.extend(e.claimed(&chunk.tets).iter().skip(n_new));
                if e.proposal.adds_vertex {
                    e.vertex = store.take_vertex(&mut n_vertices);
                }
                if e.proposal.removes_vertex {
                    free_vertices.push(e.item);
                }
            }
        }
        store.release(&free_cells, &free_vertices);
        store.grow(n_cells, n_vertices);
        self.grow(store);

        let store = &*store;
        chunks.par_iter_mut().for_each(|chunk| {
            let Chunk { entries, tets, changed } = chunk;
            for e in entries.iter().filter(|e| e.state == State::Accepted) {
                let claimed = e.claimed(tets);
                let first = changed.len();
                if let Some(n_new) = e.proposal.n_new {
                    changed.extend(claimed.iter().take(n_new));
                    changed.extend(&extra[e.extra..][..n_new.saturating_sub(claimed.len())]);
                } else {
                    changed.extend(claimed);
                }
                operator.commit(store, &e.proposal.plan, claimed, &changed[first..], e.vertex);
            }
        });
        chunks.par_iter().map(|chunk| chunk.with(State::Accepted).count()).sum()
    }
}

/// A bijection without any pattern.
pub(crate) fn scramble(mut x: u32) -> u32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x85eb_ca6b);
    x = (x ^ (x >> 13)).wrapping_mul(0xc2b2_ae35);
    x ^ (x >> 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_come_out_in_order_and_once() {
        let mut bits = Bits::default();
        bits.grow(300);
        let numbers = [0, 5, 63, 64, 128, 299];
        numbers.iter().rev().chain(&numbers).for_each(|&i| bits.insert(i));
        assert_eq!(bits.drain(), numbers);
        assert!(bits.drain().is_empty());
    }
}
