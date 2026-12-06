use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use rayon::prelude::*;

/// The items of one bucket are in no particular order, as threads put them there.
pub(crate) struct Buckets {
    start: Vec<u32>,
    items: Vec<u32>,
}

impl Buckets {
    pub(crate) fn new(n_buckets: usize, n_items: u32, bucket: impl Fn(u32) -> u32 + Sync) -> Self {
        let cursor: Vec<AtomicU32> = rayon::iter::repeat_n(0, n_buckets + 1).map(AtomicU32::new).collect();
        let each = || (0..n_items).into_par_iter().with_min_len(4096);
        each().for_each(|i| {
            cursor[bucket(i) as usize].fetch_add(1, Relaxed);
        });
        let start: Vec<u32> = cursor
            .iter()
            .scan(0, |next, c| {
                let first = *next;
                *next += c.swap(first, Relaxed);
                Some(first)
            })
            .collect();
        let items: Vec<AtomicU32> = rayon::iter::repeat_n(0, n_items as usize).map(AtomicU32::new).collect();
        each().for_each(|i| {
            let slot = cursor[bucket(i) as usize].fetch_add(1, Relaxed);
            items[slot as usize].store(i, Relaxed);
        });
        Self { start, items: items.into_par_iter().map(AtomicU32::into_inner).collect() }
    }

    pub(crate) fn get(&self, bucket: usize) -> &[u32] {
        &self.items[self.start[bucket] as usize..self.start[bucket + 1] as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_item_is_in_its_bucket() {
        let buckets = Buckets::new(7, 100, |i| i * i % 7);
        let mut seen = 0;
        for b in 0..7 {
            assert!(buckets.get(b).iter().all(|i| i * i % 7 == b as u32));
            seen += buckets.get(b).len();
        }
        assert_eq!(seen, 100);
    }
}
