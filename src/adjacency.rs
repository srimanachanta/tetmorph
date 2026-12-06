use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use rayon::prelude::*;

use crate::buckets::Buckets;
use crate::geom::{face_key, sorted};
use crate::mesh::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Link(u32);

impl Link {
    pub(crate) const OUTSIDE: Self = Self(u32::MAX);
    /// More tets than this cannot be told apart.
    pub(crate) const MAX_TETS: u32 = Self::FROZEN >> 2;
    const FROZEN: u32 = 1 << 31;

    pub(crate) fn new(tet: u32, face: usize) -> Self {
        Self(tet << 2 | face as u32)
    }

    pub(crate) fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    pub(crate) fn to_bits(self) -> u32 {
        self.0
    }

    pub(crate) fn frozen(self) -> Self {
        Self(self.0 | Self::FROZEN)
    }

    /// Whether the face has to stay, as all on the outside do.
    #[inline(always)]
    pub(crate) fn is_frozen(self) -> bool {
        self.0 >= Self::FROZEN
    }

    pub(crate) fn is_outside(self) -> bool {
        self == Self::OUTSIDE
    }

    #[inline(always)]
    pub(crate) fn tet(self) -> u32 {
        (self.0 & !Self::FROZEN) >> 2
    }

    /// The face as the other tet numbers it, which is also its vertex that is not on the face.
    #[inline(always)]
    pub(crate) fn face(self) -> usize {
        (self.0 & 3) as usize
    }
}

pub(crate) fn build(tets: &[[u32; 4]], n_points: usize, kept: &[[u32; 3]]) -> Result<Vec<[Link; 4]>, Error> {
    if kept.len() > Link::MAX_TETS as usize {
        return Err(Error::TooLarge);
    }
    if let Some(triangle) = kept.par_iter().position_first(|f| f.iter().any(|&v| v as usize >= n_points)) {
        return Err(Error::TriangleNotInMesh { triangle });
    }
    // Faces of tets come first, then the kept triangles.
    let n_faces = 4 * tets.len() as u32;
    let corners = |id: u32| match id.checked_sub(n_faces) {
        None => face_key(tets[id as usize / 4], id as usize % 4),
        Some(triangle) => sorted(kept[triangle as usize]),
    };
    // Matching the few faces with the same lowest vertex takes less than to sort all of them.
    let faces = Buckets::new(n_points, n_faces + kept.len() as u32, |id| corners(id)[0]);
    let links: Vec<[AtomicU32; 4]> =
        rayon::iter::repeat_n([Link::OUTSIDE.0; 4], tets.len()).map(|n| n.map(AtomicU32::new)).collect();
    let set = |id: u32, to: Link| links[id as usize / 4][id as usize % 4].store(to.0, Relaxed);
    // The lowest of each, so that the error does not depend on the threads
    let (overfull, missing) = (0..n_points)
        .into_par_iter()
        .with_min_len(1024)
        .map(|p| {
            let mut faces: Vec<([u32; 3], u32)> = faces.get(p).iter().map(|&id| (corners(id), id)).collect();
            faces.sort_unstable();
            let (mut overfull, mut missing) = (u32::MAX, u32::MAX);
            for same in faces.chunk_by(|a, b| a.0 == b.0) {
                let (sides, triangles) = same.split_at(same.partition_point(|&(_, id)| id < n_faces));
                let link = |id: u32| if triangles.is_empty() { Link(id) } else { Link(id).frozen() };
                match *sides {
                    [] => missing = missing.min(triangles[0].1 - n_faces),
                    [_] => {}
                    [(_, a), (_, b)] => {
                        set(a, link(b));
                        set(b, link(a));
                    }
                    [(_, first), ..] => overfull = overfull.min(first / 4),
                }
            }
            (overfull, missing)
        })
        .reduce(|| (u32::MAX, u32::MAX), |a, b| (a.0.min(b.0), a.1.min(b.1)));
    if overfull != u32::MAX {
        Err(Error::NonManifoldFace { tet: overfull as usize })
    } else if missing != u32::MAX {
        Err(Error::TriangleNotInMesh { triangle: missing as usize })
    } else {
        Ok(links.into_par_iter().map(|n| n.map(|n| Link(n.into_inner()))).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_faces_point_at_each_other() {
        let tets = [[0, 1, 2, 3], [1, 0, 2, 4]];
        let adjacent = build(&tets, 5, &[]).unwrap();
        assert!(adjacent.iter().all(|links| links[..3] == [Link::OUTSIDE; 3]));
        assert_eq!([adjacent[0][3], adjacent[1][3]], [Link::new(1, 3), Link::new(0, 3)]);
        let kept = build(&tets, 5, &[[3, 1, 0], [2, 1, 0]]).unwrap();
        assert_eq!([kept[0][3], kept[1][3]], [Link::new(1, 3).frozen(), Link::new(0, 3).frozen()]);
        assert_eq!(kept[0][..3], adjacent[0][..3], "a kept face on the outside stays the outside");
    }

    #[test]
    fn faces_of_three_tets_and_triangles_that_are_no_faces_are_errors() {
        let tets = [[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5]];
        assert_eq!(build(&tets, 6, &[]), Err(Error::NonManifoldFace { tet: 0 }));
        let tets = &tets[..2];
        assert_eq!(build(tets, 6, &[[0, 1, 2], [1, 2, 5], [3, 4, 5]]), Err(Error::TriangleNotInMesh { triangle: 1 }));
        assert_eq!(build(tets, 6, &[[0, 1, 2], [0, 1, 6]]), Err(Error::TriangleNotInMesh { triangle: 1 }));
        assert_eq!(build(tets, 6, &[[0, 0, 1]]), Err(Error::TriangleNotInMesh { triangle: 0 }));
    }

    #[test]
    fn links_keep_what_they_are_made_of() {
        let link = Link::new(Link::MAX_TETS - 2, 3);
        assert_eq!((link.tet(), link.face()), (Link::MAX_TETS - 2, 3));
        assert!(!link.is_frozen());
        assert!(link.frozen().is_frozen() && !link.frozen().is_outside());
        assert_eq!((link.frozen().tet(), link.frozen().face()), (link.tet(), link.face()));
        assert!(Link::OUTSIDE.is_frozen() && Link::OUTSIDE.is_outside());
    }
}
