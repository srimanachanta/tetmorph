use std::array::from_fn;

use rayon::prelude::*;

pub(crate) type Point = [f64; 3];

/// Scales the quality of a regular tetrahedron to 1.
const QUALITY_SCALE: f64 = 20.784_609_690_826_528;

/// The face opposite each vertex, ordered so that the vertex followed by the face has the orientation of the tet.
pub(crate) const FACE: [[usize; 3]; 4] = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]];

/// Each edge followed by the two other vertices, as an even permutation of the tet.
pub(crate) const EDGE: [[usize; 4]; 6] =
    [[0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2], [1, 2, 0, 3], [1, 3, 2, 0], [2, 3, 0, 1]];

#[inline(always)]
pub(crate) fn sorted(mut f: [u32; 3]) -> [u32; 3] {
    f.sort_unstable();
    f
}

#[inline(always)]
pub(crate) fn face_key(tet: [u32; 4], face: usize) -> [u32; 3] {
    sorted(FACE[face].map(|i| tet[i]))
}

#[inline(always)]
pub(crate) fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
pub(crate) fn add_scaled(a: Point, s: f64, b: Point) -> Point {
    [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]]
}

#[inline(always)]
pub(crate) fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
pub(crate) fn cross(a: Point, b: Point) -> Point {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline(always)]
pub(crate) fn distance(a: Point, b: Point) -> f64 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

#[inline(always)]
pub(crate) fn midpoint(a: Point, b: Point) -> Point {
    from_fn(|i| f64::midpoint(a[i], b[i]))
}

#[inline(always)]
pub(crate) fn center([a, b, c, d]: [Point; 4]) -> Point {
    from_fn(|i| 0.25 * (a[i] + b[i] + c[i] + d[i]))
}

/// The lowest and the highest coordinate along each axis.
pub(crate) fn bounds(points: impl ParallelIterator<Item = Point>) -> (Point, Point) {
    let widen = |(low, high): (Point, Point), (p, q): (Point, Point)| {
        (from_fn(|i| low[i].min(p[i])), from_fn(|i| high[i].max(q[i])))
    };
    points.map(|p| (p, p)).reduce(|| ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), widen)
}

/// Six times the signed volume.
#[inline(always)]
pub(crate) fn det([a, b, c, d]: [Point; 4]) -> f64 {
    dot(sub(b, a), cross(sub(c, a), sub(d, a)))
}

/// A tet with a higher quality has a positive volume for certain. Differences of coordinates are rounded by at most half
/// a unit in the last place of their own size, wherever the tet is, so the error of the volume as it is computed is
/// below 8e-16 times the sum of the sizes of its six products (Shewchuk 1997), each of which is at most the sum of the
/// squared edge lengths to the power 1.5. That makes the error of the quality less than 1e-13.
pub(crate) const CERTAIN: f64 = 1e-12;

/// The volume over the cubed root mean square edge length. 1 for a regular tetrahedron, negative if inverted.
#[inline(always)]
pub(crate) fn quality([a, b, c, d]: [Point; 4]) -> f64 {
    let (ab, ac, ad) = (sub(b, a), sub(c, a), sub(d, a));
    let (bc, bd, cd) = (sub(c, b), sub(d, b), sub(d, c));
    let volume = dot(ab, cross(ac, ad));
    let edges = dot(ab, ab) + dot(ac, ac) + dot(ad, ad) + dot(bc, bc) + dot(bd, bd) + dot(cd, cd);
    QUALITY_SCALE * volume / (edges * edges.sqrt())
}

/// The natural logarithm from only the arithmetic that IEEE 754 fixes, so that it gives the same bits on every platform,
/// which the math library does not promise.
pub(crate) fn ln(x: f64) -> f64 {
    assert!(x > 0.0 && x.is_finite(), "the logarithm of {x}");
    let bits = x.to_bits();
    let mut exponent = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > std::f64::consts::SQRT_2 {
        m /= 2.0;
        exponent += 1;
    }
    let z = (m - 1.0) / (m + 1.0);
    let (z2, mut term, mut sum) = (z * z, z, 0.0);
    for k in 0..16 {
        sum += term / f64::from(2 * k + 1);
        term *= z2;
    }
    exponent as f64 * std::f64::consts::LN_2 + 2.0 * sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_series_agrees_with_the_math_library() {
        for x in [0.3, 0.9, 1.0, 1.3, 2.3, 7.0, 1e-3, 1e5] {
            assert!((ln(x) - x.ln()).abs() <= 2.0 * f64::EPSILON * x.ln().abs().max(1.0), "{x}");
        }
    }

    #[test]
    fn regular_tetrahedron_has_quality_one() {
        let [a, b, c, d] = [[1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, 1.0]];
        assert!((quality([a, b, c, d]) - 1.0).abs() < 1e-14);
        assert!((quality([b, a, c, d]) + 1.0).abs() < 1e-14);
    }

    #[test]
    fn tables_keep_the_orientation() {
        let p = [[0.0, 0.0, 0.0], [1.0, 0.1, 0.2], [0.1, 1.0, 0.0], [0.0, 0.2, 1.0]];
        assert!(det(p) > 0.0);
        for (v, [a, b, c]) in FACE.into_iter().enumerate() {
            assert!(det([v, a, b, c].map(|i| p[i])) > 0.0);
        }
        for e in EDGE {
            assert!(det(e.map(|i| p[i])) > 0.0);
        }
    }
}
