//! Placing scratch tensors in the arena. **`bump` is finished; `best_fit` is yours.**
//!
//! Acceptance tests: `tests/pack.rs`.

use crate::liveness::Interval;

/// Offsets relative to the start of the scratch region, and the region's size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Packing {
    /// One per tensor; 0 for tensors without an interval.
    pub offsets: Vec<usize>,
    pub bytes: usize,
}

pub fn align_up(n: usize, align: usize) -> usize {
    n.div_ceil(align) * align
}

/// The baseline: every scratch tensor gets its own bytes, nothing is reused.
pub fn bump(sizes: &[usize], intervals: &[Option<Interval>], align: usize) -> Packing {
    let mut offsets = vec![0; sizes.len()];
    let mut end = 0;
    for (i, interval) in intervals.iter().enumerate() {
        if interval.is_some() {
            offsets[i] = end;
            end = align_up(end + sizes[i], align);
        }
    }
    Packing {
        offsets,
        bytes: end,
    }
}

/// Reuse bytes across tensors whose lifetimes do not overlap.
///
/// Contract: two tensors whose intervals overlap occupy disjoint byte ranges;
/// every offset is a multiple of `align`; `bytes` is the end of the highest
/// range (aligned); never larger than [`bump`]'s result; deterministic.
///
/// Hints: this is the dynamic storage allocation problem (NP-hard in general).
/// A classic heuristic places tensors in decreasing size order, each at the
/// lowest offset where it fits among the already-placed tensors it overlaps in
/// time. Why decreasing size? And what lower bound tells you how far from
/// optimal a result is (the most bytes live at any single step)?
// TODO(you): delete this attribute once `best_fit` is implemented.
#[allow(unused_variables)]
pub fn best_fit(sizes: &[usize], intervals: &[Option<Interval>], align: usize) -> Packing {
    todo!("pack::best_fit")
}

/// The most bytes live at any one step: no packing can use less.
// TODO(you): this lower bound is yours too; tests/pack.rs uses it to grade best_fit.
#[allow(unused_variables)]
pub fn peak_live_bytes(sizes: &[usize], intervals: &[Option<Interval>]) -> usize {
    todo!("pack::peak_live_bytes")
}
