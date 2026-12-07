use std::cmp::{Ordering, Reverse};

use rayon::prelude::*;

use crate::geom::{FACE, Point, distance, dot, ln, sub};
use crate::mesh::{Cap, SizeGrid};
use crate::store::Store;

/// Edges longer than this, relative to the sizes at their ends, are split. With it, the mean relative length of the
/// edges away from the kept faces comes out at 1, so that a size is the mean length of the edges there.
const LONG: f64 = 1.55;
/// No size is smaller than this part of the largest size at the same place. Kept faces can be much finer than the tets
/// are asked to be, and the tets do not follow them below this.
const SMALLEST: f64 = 0.3;
/// The steps per unit by which an edge can be out of the band. A change has to gain at least one.
const STEPS: f64 = 50.0;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Field<'a> {
    values: &'a [f32],
    shape: [usize; 3],
    to_voxels: [[f64; 4]; 3],
}

impl<'a> Field<'a> {
    /// None if the affine transformation cannot be inverted.
    fn new(grid: SizeGrid<'a>) -> Option<Self> {
        let a = grid.affine;
        let m = |r: usize, c: usize| a[r][c];
        let cofactor = |r: usize, c: usize| {
            let (r0, r1, c0, c1) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
            m(r0, c0) * m(r1, c1) - m(r0, c1) * m(r1, c0)
        };
        let det: f64 = (0..3).map(|c| m(0, c) * cofactor(0, c)).sum();
        if !(det.is_finite() && det != 0.0) {
            return None;
        }
        // The inverse is the transposed matrix of cofactors over the determinant
        let inverse: [[f64; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| cofactor(c, r) / det));
        let to_voxels = std::array::from_fn(|r| {
            let shift = -(0..3).map(|c| inverse[r][c] * a[c][3]).sum::<f64>();
            [inverse[r][0], inverse[r][1], inverse[r][2], shift]
        });
        Some(Self { values: grid.values, shape: grid.shape, to_voxels })
    }

    fn at(&self, p: Point) -> f64 {
        let mut base = [0; 3];
        let mut weight = [0.0; 3];
        for axis in 0..3 {
            let row = self.to_voxels[axis];
            let v = row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3];
            let last = (self.shape[axis] - 1) as f64;
            let v = v.clamp(0.0, last);
            let i = (v as usize).min(self.shape[axis].saturating_sub(2));
            (base[axis], weight[axis]) = (i, v - i as f64);
        }
        let mut sum = 0.0;
        for corner in 0..8 {
            let mut index = 0;
            let mut w = 1.0;
            for axis in (0..3).rev() {
                let up = corner >> axis & 1 == 1 && self.shape[axis] > 1;
                index = index * self.shape[axis] + base[axis] + usize::from(up);
                w *= if corner >> axis & 1 == 1 { weight[axis] } else { 1.0 - weight[axis] };
            }
            sum += w * f64::from(self.values[index]);
        }
        sum
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Largest<'a> {
    Unbounded,
    Everywhere(f64),
    Field(Field<'a>),
}

impl<'a> Largest<'a> {
    /// None if the cap cannot be used.
    pub(crate) fn new(cap: &Cap<'a>) -> Option<Self> {
        match *cap {
            Cap::None => Some(Self::Unbounded),
            Cap::Uniform(size) => (size > 0.0 && size.is_finite()).then_some(Self::Everywhere(size)),
            Cap::Grid(grid) => {
                let fits = grid.shape.iter().all(|&n| n > 0)
                    && grid.shape.iter().try_fold(1usize, |all, &n| all.checked_mul(n)) == Some(grid.values.len())
                    && grid.values.par_iter().all(|&h| h > 0.0 && h.is_finite());
                Field::new(grid).filter(|_| fits).map(Self::Field)
            }
        }
    }

    fn at(&self, x: Point) -> f64 {
        match self {
            Self::Unbounded => f64::INFINITY,
            Self::Everywhere(size) => *size,
            Self::Field(field) => field.at(x),
        }
    }
}

fn limited(size: f64, cap: f64) -> f64 {
    if cap.is_finite() { size.clamp(SMALLEST * cap, cap) } else { size }
}

/// The vertices of the kept faces with their sizes, in the cells of a grid.
#[derive(Debug)]
struct Sources {
    low: Point,
    cell: f64,
    n: [usize; 3],
    start: Vec<u32>,
    points: Vec<(Point, f64)>,
    /// The smallest size in each cell, which bounds what its points can give
    lowest_in: Vec<f64>,
    /// The smallest size of all, which bounds what points that are far away can give
    lowest: f64,
}

/// What a distance is held to be longer by when a point is left out for being too far, so that rounding leaves out none
/// that would have given the smallest size.
const SLACK: f64 = 1.0 + 1e-9;

impl Sources {
    fn new(mut points: Vec<(Point, f64)>) -> Self {
        let bound =
            |pick: fn(f64, f64) -> f64, start: f64| [0, 1, 2].map(|a| points.iter().map(|p| p.0[a]).fold(start, pick));
        let (low, high) = (bound(f64::min, f64::INFINITY), bound(f64::max, f64::NEG_INFINITY));
        let extent = (0..3).map(|a| high[a] - low[a]).fold(0.0, f64::max);
        // About one point to a cell if they were spread evenly, but no more cells than a few times the points
        let cell = (extent / (points.len() as f64).cbrt().clamp(1.0, 512.0)).max(f64::MIN_POSITIVE);
        let n = [0, 1, 2].map(|a| if points.is_empty() { 1 } else { ((high[a] - low[a]) / cell) as usize + 1 });
        let key = |p: &Point| {
            let c = [0, 1, 2].map(|a| (((p[a] - low[a]) / cell) as usize).min(n[a] - 1));
            c[0] + n[0] * (c[1] + n[1] * c[2])
        };
        points.par_sort_by_key(|p| key(&p.0));
        let mut start = vec![0u32; n[0] * n[1] * n[2] + 1];
        let mut lowest_in = vec![f64::INFINITY; n[0] * n[1] * n[2]];
        for p in &points {
            start[key(&p.0) + 1] += 1;
            lowest_in[key(&p.0)] = lowest_in[key(&p.0)].min(p.1);
        }
        for c in 0..start.len() - 1 {
            start[c + 1] += start[c];
        }
        let lowest = lowest_in.iter().copied().fold(f64::INFINITY, f64::min);
        Self { low, cell, n, start, points, lowest_in, lowest }
    }

    /// The smallest of `best` and of the size plus `slope` times the distance, over all points.
    fn smallest(&self, x: Point, slope: f64, mut best: f64) -> f64 {
        let c = [0, 1, 2].map(|a| (((x[a] - self.low[a]) / self.cell).floor() as i64).clamp(0, self.n[a] as i64 - 1));
        let outside = (0..3).map(|a| (self.low[a] - x[a]).max(0.0)).fold(0.0, f64::max);
        let reach = *self.n.iter().max().unwrap() as i64;
        for k in 0..=reach {
            // Points in the cells of ring k are at least k - 1 cells away
            if k >= 1 && self.lowest + slope * ((k - 1) as f64 * self.cell).max(outside) >= best {
                break;
            }
            for dz in -k..=k {
                for dy in -k..=k {
                    let on_shell = dz.abs() == k || dy.abs() == k;
                    let mut dx = -k;
                    while dx <= k {
                        let (i, j, l) = (c[0] + dx, c[1] + dy, c[2] + dz);
                        // Inside the shell only its two ends along x belong to the ring
                        dx += if on_shell || k == 0 { 1 } else { 2 * k };
                        let n = self.n.map(|n| n as i64);
                        if i < 0 || j < 0 || l < 0 || i >= n[0] || j >= n[1] || l >= n[2] {
                            continue;
                        }
                        let id = i as usize + self.n[0] * (j as usize + self.n[1] * l as usize);
                        if self.lowest_in[id] >= best {
                            continue;
                        }
                        // Most points are too far to give less than what there is, which the squared distances to
                        // their cell and to them tell without a root
                        let near = (best - self.lowest_in[id]) / slope * SLACK;
                        let gap = |axis: usize, cell: i64| {
                            let from = self.low[axis] + cell as f64 * self.cell;
                            (from - x[axis]).max(x[axis] - from - self.cell).max(0.0)
                        };
                        let to_cell = [gap(0, i), gap(1, j), gap(2, l)];
                        if dot(to_cell, to_cell) >= near * near {
                            continue;
                        }
                        for &(p, h) in &self.points[self.start[id] as usize..self.start[id + 1] as usize] {
                            let d = sub(x, p);
                            let squared = dot(d, d);
                            if squared < near * near {
                                best = best.min(h + slope * squared.sqrt());
                            }
                        }
                    }
                }
            }
        }
        best
    }
}

/// How large tets should be at every position, for one call.
///
/// A vertex of a kept face has the mean length of the kept edges there. From there sizes grow with the distance, and
/// the size at a position is the smallest that any such vertex gives, as mmg grades sizes away from required edges. It
/// only depends on the position, so it is the same whenever and in whatever order it is asked for.
#[derive(Debug)]
pub(crate) struct Sizes<'a> {
    largest: Largest<'a>,
    sources: Sources,
    slope: f64,
    /// Edges that are relatively shorter than this are merged. Each half of an edge that is just long enough to be
    /// split is this long where sizes grow as fast as they can, so that a split never calls for a merge.
    pub(crate) short: f64,
}

impl<'a> Sizes<'a> {
    /// Also sets the size of every vertex of the store.
    pub(crate) fn new(s: &Store, largest: Largest<'a>, gradation: f64) -> Self {
        let n = s.n_vertices() as usize;
        let mut edges: Vec<(u32, u32)> = s
            .tets()
            .flat_map_iter(|t| {
                let v = s.vertices_of(t);
                s.neighbors(t).into_iter().enumerate().filter(|(_, n)| n.is_frozen()).flat_map(move |(f, _)| {
                    let [a, b, c] = FACE[f].map(|i| v[i]);
                    [(a, b), (b, c), (a, c)].map(|(a, b)| (a.min(b), a.max(b)))
                })
            })
            .collect();
        edges.par_sort_unstable();
        edges.dedup();
        let mut sums = vec![0.0; n];
        let mut counts = vec![0u32; n];
        for &(a, b) in &edges {
            let length = distance(s.position(a), s.position(b));
            for v in [a, b] {
                sums[v as usize] += length;
                counts[v as usize] += 1;
            }
        }
        let slope = ln(gradation);
        let half = slope * LONG / 2.0;
        let short = LONG / 2.0 * (1.0 + 8.0 / (2.0 + half) + 1.0 / (1.0 + half)) / 6.0;
        let on: Vec<(u32, f64)> = (0..n as u32)
            .into_par_iter()
            .filter(|&v| counts[v as usize] > 0)
            .map(|v| (v, limited(sums[v as usize] / f64::from(counts[v as usize]), largest.at(s.position(v)))))
            .collect();
        on.par_iter().for_each(|&(v, h)| s.set_size(v, h));
        let sources = Sources::new(on.iter().map(|&(v, h)| (s.position(v), h)).collect());
        let sizes = Self { largest, sources, slope, short };
        let inner = (0..n as u32).into_par_iter().filter(|&v| counts[v as usize] == 0);
        inner.for_each(|v| s.set_size(v, sizes.at(s.position(v))));
        sizes
    }

    pub(crate) fn at(&self, x: Point) -> f64 {
        let cap = self.largest.at(x);
        limited(self.sources.smallest(x, self.slope, cap), cap)
    }

    /// How far out of the band an edge of a length between vertices of two sizes is, in steps. 0 inside.
    #[inline(always)]
    pub(crate) fn level_of(&self, length: f64, a: f64, b: f64) -> u32 {
        let r = relative_length(length, a, b);
        let out = (r / LONG).max(self.short / r);
        if out <= 1.0 { 0 } else { ((out - 1.0) * STEPS).ceil() as u32 }
    }

    pub(crate) fn level(&self, s: &Store, a: u32, b: u32) -> u32 {
        self.level_of(distance(s.position(a), s.position(b)), s.size(a), s.size(b))
    }

    /// The level of an edge that is too long and joins two vertices of kept faces, else 0. One such edge is all there
    /// is across a layer between two faces, which is worse than any other edge out of the band.
    pub(crate) fn span_level(&self, s: &Store, a: u32, b: u32) -> u32 {
        if !(s.is_frozen(a) && s.is_frozen(b)) {
            return 0;
        }
        let length = distance(s.position(a), s.position(b));
        if is_long(relative_length(length, s.size(a), s.size(b))) {
            self.level_of(length, s.size(a), s.size(b))
        } else {
            0
        }
    }
}

#[inline(always)]
pub(crate) fn is_long(relative: f64) -> bool {
    relative > LONG
}

/// How much longer than the band allows a relative length is, 1 at its end.
#[inline(always)]
pub(crate) fn excess(relative: f64) -> f64 {
    relative / LONG
}

/// The length of an edge relative to a size that changes linearly along it, by the rule of Simpson.
#[inline(always)]
pub(crate) fn relative_length(length: f64, a: f64, b: f64) -> f64 {
    length * (1.0 / a + 8.0 / (a + b) + 1.0 / b) / 6.0
}

/// How the new levels of the edges of a change compare to the old ones. Each list is sorted worst first and ends before
/// its zeros, and one that another starts with is the smaller one, so a smaller list of a part of the mesh makes that of
/// the whole mesh smaller.
pub(crate) fn compare(old: &mut [u32], new: &mut [u32]) -> Ordering {
    fn out_of_band(levels: &mut [u32]) -> &[u32] {
        levels.sort_unstable_by_key(|&level| Reverse(level));
        &levels[..levels.partition_point(|&level| level > 0)]
    }
    out_of_band(new).cmp(out_of_band(old))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::tests::octahedron;

    #[test]
    fn a_grid_gives_linear_sizes_exactly_and_the_nearest_outside() {
        let shape = [4, 3, 5];
        let linear = |i: [f64; 3]| 1.0 + 0.5 * i[0] + 0.25 * i[1] + 0.125 * i[2];
        let values: Vec<f32> = (0..60).map(|n| linear([n % 4, n / 4 % 3, n / 12].map(|i| i as f64)) as f32).collect();
        // Voxels 2 apart, the first two axes swapped and the second one turned around, and shifted
        let affine = [[0.0, -2.0, 0.0, 10.0], [2.0, 0.0, 0.0, -3.0], [0.0, 0.0, 2.0, 1.0]];
        let field = Field::new(SizeGrid { values: &values, shape, affine }).unwrap();
        let position =
            |i: [f64; 3]| std::array::from_fn(|r| (0..3).map(|c| affine[r][c] * i[c]).sum::<f64>() + affine[r][3]);
        for i in [[0.0, 0.0, 0.0], [1.5, 0.25, 3.75], [3.0, 2.0, 4.0], [2.2, 1.9, 0.1]] {
            assert!((field.at(position(i)) - linear(i)).abs() < 1e-12, "{i:?}");
        }
        assert!((field.at(position([-5.0, 1.0, 9.0])) - linear([0.0, 1.0, 4.0])).abs() < 1e-12);
        let flat = [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        assert!(Largest::new(&Cap::Grid(SizeGrid { values: &values, shape, affine: flat })).is_none());
    }

    #[test]
    fn relative_length_counts_the_sizes_that_fit() {
        assert!((relative_length(3.0, 1.5, 1.5) - 2.0).abs() < 1e-15);
        // The exact integral of 1 / size
        assert!((relative_length(1.0, 1.0, 2.0) - 2.0f64.ln()).abs() < 2e-3);
    }

    #[test]
    fn halves_of_an_edge_that_is_split_are_not_short() {
        let s = Store::new(&octahedron([0.0; 3])).unwrap();
        let sizes = Sizes::new(&s, Largest::Unbounded, 2.3);
        assert!((sizes.short - 0.5982).abs() < 1e-4);
        // Both ends on kept faces with size 1, and the middle as far from them as it can be
        let middle = 1.0 + ln(2.3) * LONG / 2.0;
        assert_eq!(sizes.level_of(LONG / 2.0, 1.0, middle), 0);
        assert!(sizes.level_of(1.01 * LONG, 1.0, 1.0) > 0 && sizes.level_of(0.99 * sizes.short, 1.0, 1.0) > 0);
    }

    #[test]
    fn sizes_grow_from_the_kept_faces_up_to_the_cap() {
        let s = Store::new(&octahedron([0.0; 3])).unwrap();
        let sizes = Sizes::new(&s, Largest::Unbounded, 2.3);
        // Every corner has four edges of length sqrt 2 on the outside
        let corner = 2.0f64.sqrt();
        assert!((0..6).all(|v| (s.size(v) - corner).abs() < 1e-12));
        assert!((s.size(6) - (corner + ln(2.3))).abs() < 1e-12);
        assert!((sizes.at([0.5, 0.0, 0.0]) - (corner + 0.5 * ln(2.3))).abs() < 1e-12);
        assert!((sizes.at([30.0, 0.0, 0.0]) - (corner + 29.0 * ln(2.3))).abs() < 1e-9, "far outside the grid of cells");
        let capped = Sizes::new(&s, Largest::Everywhere(1.5), 2.3);
        assert_eq!((s.size(0), s.size(6), capped.at([0.5, 0.0, 0.0])), (corner, 1.5, 1.5));
        let fine = Sizes::new(&s, Largest::Everywhere(10.0), 2.3);
        assert_eq!((s.size(0), fine.at([1.0, 0.0, 0.0])), (3.0, 3.0), "no size is below 0.3 of the cap");
    }

    #[test]
    fn lists_of_levels_compare_worst_first() {
        let cmp = |old: &[u32], new: &[u32]| compare(&mut old.to_vec(), &mut new.to_vec());
        assert!(cmp(&[3], &[2, 2, 2]).is_lt());
        assert!(cmp(&[3], &[3, 1]).is_gt());
        assert!(cmp(&[2, 3], &[3, 2, 0]).is_eq());
        assert!(cmp(&[], &[0, 0]).is_eq() && cmp(&[1], &[]).is_lt());
    }
}
