//! Typed views into the caller's bytes. **Yours to implement.**
//!
//! The plan guarantees that tensors live at aligned offsets and that two
//! tensors an op touches together never overlap. Turning those guarantees into
//! safe Rust borrows (one `&mut [f32]` and two `&[f32]` out of one `&mut [u8]`)
//! is the point of this module.
//!
//! Acceptance tests: `arenaloom-plan/tests/arena.rs`.

// TODO(you): delete once every stub here is implemented.
#![allow(unused_variables, dead_code)]

use crate::{Error, Plan, TensorInfo};

pub struct Arena<'a> {
    bytes: &'a mut [u8],
}

impl<'a> Arena<'a> {
    /// Wrap the caller's bytes. Fails on a start address that is not a multiple of
    /// [`crate::ALIGN`].
    pub fn new(bytes: &'a mut [u8]) -> Result<Self, Error> {
        todo!("arena::Arena::new")
    }

    /// Check a plan against this arena before running it: length, and every
    /// tensor's offset aligned, `f32` tensors 4-byte sized, and in bounds.
    pub fn check(&self, plan: &Plan<'_>) -> Result<(), Error> {
        todo!("arena::Arena::check")
    }

    /// The bytes of one tensor as `f32`s.
    ///
    /// Hint: there are two ways to reinterpret aligned bytes as `f32`s: an
    /// `unsafe` pointer cast (state every condition that makes it sound) or
    /// `f32::from_le_bytes` on each element (safe, slower). Which does the
    /// zero-allocation, zero-copy goal require?
    pub fn f32s(&mut self, t: &TensorInfo) -> &mut [f32] {
        todo!("arena::Arena::f32s")
    }

    /// Two read views and one write view at once, for an op `out = f(a, b)`.
    ///
    /// Contract: panics if `out` overlaps `a` or `b` (the plan promised it would
    /// not; if it does, the planner has a bug). `a` and `b` may be the same tensor.
    ///
    /// Hint: `split_at_mut` gives disjoint `&mut` halves. How do you get three
    /// views at arbitrary offsets without `unsafe`, or what exactly must you check
    /// to make the `unsafe` version sound?
    pub fn split3(
        &mut self,
        a: &TensorInfo,
        b: &TensorInfo,
        out: &TensorInfo,
    ) -> (&[f32], &[f32], &mut [f32]) {
        todo!("arena::Arena::split3")
    }
}
