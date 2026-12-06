use rayon::prelude::*;

use crate::geom::Point;

const BITS: u32 = 20;

/// Position along a Hilbert curve through a grid of 2^20 cells along each axis, after Skilling (2004).
fn hilbert(mut x: [u32; 3]) -> u64 {
    for bit in (1..BITS).rev() {
        let (q, p) = (1 << bit, (1 << bit) - 1);
        for i in 0..3 {
            if x[i] & q != 0 {
                x[0] ^= p;
            } else {
                let t = (x[0] ^ x[i]) & p;
                x[0] ^= t;
                x[i] ^= t;
            }
        }
    }
    x[1] ^= x[0];
    x[2] ^= x[1];
    let turn = (1..BITS).filter(|bit| x[2] >> bit & 1 != 0).fold(0, |t, bit| t ^ ((1 << bit) - 1));
    (0..BITS).rev().flat_map(|bit| x.map(|c| (c ^ turn) >> bit & 1)).fold(0, |key, b| key << 1 | b as u64)
}

pub(crate) struct Curve {
    low: Point,
    scale: f64,
}

impl Curve {
    pub(crate) fn new(points: &[Point]) -> Self {
        let bound = |pick: fn(f64, f64) -> f64, start: f64| {
            let pick = move |a: Point, b: Point| std::array::from_fn(|i| pick(a[i], b[i]));
            points.par_iter().copied().reduce(|| [start; 3], pick)
        };
        let (low, high) = rayon::join(|| bound(f64::min, f64::INFINITY), || bound(f64::max, f64::NEG_INFINITY));
        let extent = (0..3).map(|i| high[i] - low[i]).fold(0.0, f64::max);
        Self { low, scale: if extent > 0.0 { ((1u32 << BITS) - 1) as f64 / extent } else { 0.0 } }
    }

    pub(crate) fn key(&self, p: Point) -> u64 {
        hilbert(std::array::from_fn(|i| ((p[i] - self.low[i]) * self.scale) as u32))
    }
}

pub(crate) fn sorted_by_key<K: Ord + Send + Sync>(n: usize, key: impl Fn(usize) -> K + Sync) -> Vec<u32> {
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.par_sort_by_cached_key(|&i| key(i as usize));
    order
}

pub(crate) const NONE: u32 = u32::MAX;

pub(crate) fn positions(order: &[u32], n: usize) -> Vec<u32> {
    let mut positions = vec![NONE; n];
    for (position, &i) in (0..).zip(order) {
        positions[i as usize] = position;
    }
    positions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consecutive_cells_on_the_curve_are_neighbors() {
        let mut cells: Vec<[u32; 3]> = (0..512).map(|i| [i / 64, i / 8 % 8, i % 8]).collect();
        cells.sort_by_key(|c| hilbert(c.map(|v| v << (BITS - 3))));
        for pair in cells.windows(2) {
            let steps: u32 = (0..3).map(|i| pair[0][i].abs_diff(pair[1][i])).sum();
            assert_eq!(steps, 1);
        }
    }
}
