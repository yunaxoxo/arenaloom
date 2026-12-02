//! # arenaloom-plan: turn a model into a [`arenaloom::Plan`]
//!
//! | File            | Status                                                       |
//! |-----------------|--------------------------------------------------------------|
//! | `graph.rs`      | **done**: an MLP as tensors and forward ops                  |
//! | `tape.rs`       | **`todo!()`**: reverse-mode autograd: the backward ops        |
//! | `liveness.rs`   | **`todo!()`**: each scratch tensor's first and last step      |
//! | `pack.rs`       | bump allocator **done**; best-fit packer **`todo!()`**        |
//! | `checkpoint.rs` | **`todo!()`**: which activations to keep under a byte budget  |
//! | `plan.rs`       | **done**: assembling a plan from the pieces above             |
//! | `trace.rs`, `data.rs`, `main.rs` | **done**: JSON trace, toy data, the CLI     |
//!
//! Planning allocates freely: it runs once, ahead of time. Only the plan it
//! produces has to be executable without an allocator.

pub mod checkpoint;
pub mod data;
pub mod graph;
pub mod liveness;
pub mod pack;
pub mod plan;
pub mod tape;
pub mod trace;
