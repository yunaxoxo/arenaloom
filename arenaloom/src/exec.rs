//! The interpreter. **Yours to implement.**
//!
//! Acceptance tests: `arenaloom-plan/tests/train.rs`.

// TODO(you): delete once the stub is implemented.
#![allow(unused_variables, dead_code)]

use crate::arena::Arena;
use crate::{Error, Plan};

/// Run one training step: every op of `plan.program`, in order. Returns the loss.
///
/// Contract: the caller has written the batch into `plan.input` and
/// `plan.target` and initialised the parameters; `train_step` allocates
/// nothing, reads and writes only inside the arena, and leaves the updated
/// parameters in place for the next step. It checks the plan against the
/// arena first (`Arena::check`) and each op's operand shapes as it goes.
///
/// Hint: the loop is a `match` per op. The interesting part is that every op
/// needs several views of one `&mut [u8]` at once, which is what
/// `Arena::split3` exists for. What does `Sgd`, which reads and writes `param`,
/// need instead?
pub fn train_step(plan: &Plan<'_>, arena: &mut Arena<'_>) -> Result<f32, Error> {
    todo!("exec::train_step")
}
