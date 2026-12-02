//! Reverse-mode automatic differentiation over the op list. **Yours to implement.**
//!
//! Acceptance tests: `tests/tape.rs`.

// TODO(you): delete once the stub is implemented.
#![allow(unused_variables, dead_code)]

use arenaloom::{Op, TensorId};

use crate::graph::Graph;

/// The backward pass, and which gradient tensor belongs to which parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Backward {
    pub ops: Vec<Op>,
    /// `(parameter, its gradient)` for every entry of `graph.params`, in that order.
    pub grads: Vec<(TensorId, TensorId)>,
}

/// Append gradient tensors to `graph` (kind `Grad`, named `d<name>`) and return
/// the ops that compute them, from the loss back to the parameters.
///
/// Contract: every op of the result reads only tensors written earlier in
/// `forward ++ backward` (or inputs, targets and parameters); every gradient is
/// written exactly once; no gradient is computed for `x` or `y`, nor for any
/// tensor no parameter's gradient depends on. Shapes follow the op definitions.
///
/// Hints: walk `graph.forward` backwards. Which forward op produces the seed
/// gradient? Can one activation feed two ops in an MLP, and if it could, what
/// would its gradient be (and why does "written exactly once" then need care)?
pub fn backward(graph: &mut Graph) -> Backward {
    todo!("tape::backward")
}
