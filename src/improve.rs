use crate::collapse::Collapse;
use crate::engine::Engine;
use crate::insert::{Mend, Split};
use crate::shift::Shift;
use crate::size::Sizes;
use crate::store::Store;
use crate::swap::Swap;

/// Tets of a lower quality are worked on. A regular tet has a quality of 1.
pub(crate) const TARGET: f64 = 0.5;
/// Tets of a lower quality may get a new vertex among them.
pub(crate) const MEND: f64 = 0.3;
/// No change leaves a tet of a lower quality, unless a worse one was there, and to make such a tet better comes before
/// the lengths of edges.
pub(crate) const FLOOR: f64 = 0.2;

/// Changes the tets of a store until no single change makes them fit their sizes better, or with the same fit gives
/// them a better shape. Without `insert`, vertices only move and tets only swap.
///
/// What is compared is, in this order and each sorted worst first: the tets below the floor, the long edges across
/// layers, all edges out of the band, and the tets below the target. A change that makes this smaller for the tets and
/// edges it touches makes it smaller for the mesh, so the work ends, and it ends where no change is left.
pub(crate) fn adapt(store: &mut Store, sizes: &Sizes, insert: bool) {
    let mut engine = Engine::new(store, sizes, insert);
    let (shift, swap) = (Shift { sizes }, Swap { sizes });
    let relax = |engine: &mut Engine, store: &mut Store| -> usize {
        let mut made = engine.converge(store, &swap);
        while let Some(moved) = engine.round(store, &shift) {
            made += moved + engine.converge(store, &swap);
        }
        made
    };
    loop {
        // One look at everything. A change queues what it may have opened up around it, so after the first look
        // another one finds little, and when it leads to no change, none is left.
        engine.queue_all(store);
        let mut made = 0;
        while !engine.is_idle() {
            if insert {
                made += engine.converge(store, &Collapse { sizes });
                made += engine.converge(store, &Split { sizes });
            }
            made += relax(&mut engine, store);
            if insert {
                while let Some(mended) = engine.round(store, &Mend { sizes }) {
                    made += mended + relax(&mut engine, store);
                }
            }
        }
        if made == 0 {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use rayon::prelude::*;

    use super::*;
    use crate::size::Largest;
    use crate::store::tests::octahedron;

    #[test]
    fn a_second_run_changes_nothing_and_every_vertex_is_found() {
        let mut s = Store::new(&octahedron([0.4, 0.3, -0.2])).unwrap();
        let state = |s: &Store| -> Vec<([u32; 4], [u64; 12])> {
            let mut tets: Vec<_> =
                s.tets().map(|t| (s.vertices_of(t), s.corners(t).map(|p| p.map(f64::to_bits)))).collect();
            tets.sort_unstable();
            tets.into_iter().map(|(v, p)| (v, std::array::from_fn(|i| p[i / 3][i % 3]))).collect()
        };
        for (cap, grows) in [(Largest::Everywhere(0.5), true), (Largest::Everywhere(2.0), false)] {
            let before = state(&s);
            let sizes = Sizes::new(&s, cap, 2.3);
            adapt(&mut s, &sizes, true);
            let after = state(&s);
            assert!(after != before);
            assert!(!grows || s.tets().count() > 8);
            // Engines of later runs have to find vertices by the tets of earlier ones
            assert!(s.tets().all(|t| s.vertices_of(t).into_iter().all(|v| s.tet_of(v).is_some())));
            let sizes = Sizes::new(&s, cap, 2.3);
            adapt(&mut s, &sizes, true);
            assert!(state(&s) == after);
        }
    }
}
