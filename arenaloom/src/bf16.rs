//! bfloat16 conversion. **Yours to implement** (Phase 6).
//!
//! bfloat16 keeps `f32`'s sign and 8-bit exponent and truncates the mantissa
//! to 7 bits: the top 16 bits of an `f32`. Activations stored as bf16 halve
//! their scratch bytes; weights and gradients stay `f32`.
//!
//! Acceptance tests: `arenaloom-plan/tests/bf16.rs`.

// TODO(you): delete once every stub here is implemented.
#![allow(unused_variables, dead_code)]

/// Round to the nearest bf16, ties to even. NaN stays NaN (quiet); ±∞ stays ±∞.
///
/// Hint: plain truncation (`bits >> 16`) is round-toward-zero. What do you add to
/// the bits before shifting to round to nearest, and how do ties become even?
pub fn from_f32(x: f32) -> u16 {
    todo!("bf16::from_f32")
}

/// Exact: every bf16 is an `f32`.
pub fn to_f32(b: u16) -> f32 {
    todo!("bf16::to_f32")
}
