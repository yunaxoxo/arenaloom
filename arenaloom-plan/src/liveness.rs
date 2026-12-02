//! When each scratch tensor must exist. **Yours to implement.**
//!
//! Acceptance tests: `tests/liveness.rs`.

// TODO(you): delete once the stub is implemented.
#![allow(unused_variables, dead_code)]

use arenaloom::Op;
use serde::Serialize;

/// Inclusive program steps: the tensor holds a value needed by some op from
/// `birth` (the op that writes it) to `death` (the last op that reads it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Interval {
    pub birth: usize,
    pub death: usize,
}

impl Interval {
    /// True if the two intervals share at least one step.
    pub fn overlaps(&self, other: &Interval) -> bool {
        self.birth <= other.death && other.birth <= self.death
    }
}

/// One entry per tensor: `None` for persistent tensors (`persistent[i]`) and for
/// tensors the program never touches; otherwise the tensor's interval.
///
/// Contract: a scratch tensor is written exactly once (the planner keeps the
/// program in that form); its birth is that op's index. A scratch tensor that is
/// written but never read dies at its birth. A read of a scratch tensor before
/// its write is a planner bug: panic naming the tensor and the step.
pub fn intervals(tensors: usize, program: &[Op], persistent: &[bool]) -> Vec<Option<Interval>> {
    todo!("liveness::intervals")
}
