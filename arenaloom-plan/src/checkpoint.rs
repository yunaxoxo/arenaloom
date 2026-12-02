//! Fitting under a byte budget by recomputing activations. **Both functions are yours.**
//!
//! Acceptance tests: `tests/checkpoint.rs`.

// TODO(you): delete once every stub here is implemented.
#![allow(unused_variables, dead_code)]

use arenaloom::Op;

use crate::graph::Graph;

/// What one layer costs to keep, and to recompute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerCost {
    /// Bytes of the activations the layer's backward needs.
    pub activation_bytes: usize,
    /// Arbitrary units: the work to run the layer's forward ops again.
    pub recompute_cost: u64,
}

/// Choose which layers keep their activations (`true`) and which recompute
/// them during backward (`false`), so the estimated activation memory fits in
/// `budget_bytes` with the least total recompute cost.
///
/// The estimate: kept layers' bytes, plus the largest run of consecutive
/// dropped layers' bytes (a dropped run is recomputed all at once). `None` if
/// even dropping everything droppable does not fit. The last layer is always
/// kept (its backward runs first, right after forward).
///
/// Hints: define the cost of the best solution for the first `i` layers ending
/// in a kept layer, in terms of shorter prefixes. What extra state does the
/// "largest dropped run" term force into the recurrence, and how do you bound it?
pub fn choose(layers: &[LayerCost], budget_bytes: usize) -> Option<Vec<bool>> {
    todo!("checkpoint::choose")
}

/// The full program, forward then backward, with each dropped layer's forward
/// ops repeated just before the backward ops that need them, writing new
/// tensors (kind `Recomputed`, added to `graph`) that those backward ops read
/// instead.
///
/// Contract: every scratch tensor is still written exactly once; the
/// program computes the same gradients, bit for bit, as without checkpointing.
pub fn rematerialize(graph: &mut Graph, backward: &[Op], keep: &[bool]) -> Vec<Op> {
    todo!("checkpoint::rematerialize")
}
