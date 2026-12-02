//! Numerical kernels over plain slices. **Yours to implement.**
//!
//! Row-major matrices; shapes are passed explicitly. No allocation, no
//! scratch buffers: every kernel writes only its `out` slice. Part B of the
//! specification gives each kernel's definition; derive the backward ones on
//! paper first and check them against finite differences.
//!
//! Acceptance tests: `arenaloom-plan/tests/kernels.rs`.

// TODO(you): delete once every stub here is implemented.
#![allow(unused_variables, dead_code)]

/// `out[r×c] = a[r×k] · b[k×c]`. `out` is overwritten, not accumulated into.
pub fn matmul(a: &[f32], b: &[f32], out: &mut [f32], r: usize, k: usize, c: usize) {
    todo!("kernels::matmul")
}

/// `da[r×k]`, the gradient of `matmul` with respect to `a`, from `dout[r×c]` and `b[k×c]`.
pub fn matmul_grad_a(dout: &[f32], b: &[f32], da: &mut [f32], r: usize, k: usize, c: usize) {
    todo!("kernels::matmul_grad_a")
}

/// `db[k×c]`, the gradient of `matmul` with respect to `b`, from `a[r×k]` and `dout[r×c]`.
pub fn matmul_grad_b(a: &[f32], dout: &[f32], db: &mut [f32], r: usize, k: usize, c: usize) {
    todo!("kernels::matmul_grad_b")
}

/// `out[r×c] = x[r×c] + bias[1×c]`.
pub fn add_bias(x: &[f32], bias: &[f32], out: &mut [f32], r: usize, c: usize) {
    todo!("kernels::add_bias")
}

/// `dbias[1×c]`, the gradient of `add_bias` with respect to `bias`, from `dout[r×c]`.
pub fn bias_grad(dout: &[f32], dbias: &mut [f32], r: usize, c: usize) {
    todo!("kernels::bias_grad")
}

pub fn relu(x: &[f32], out: &mut [f32]) {
    todo!("kernels::relu")
}

/// The gradient of `relu` at `x`, given `dout`. Decide (and state) the value at exactly 0.
pub fn relu_grad(x: &[f32], dout: &[f32], dx: &mut [f32]) {
    todo!("kernels::relu_grad")
}

/// Mean squared error over all elements.
pub fn mse(pred: &[f32], target: &[f32]) -> f32 {
    todo!("kernels::mse")
}

/// The gradient of `mse` with respect to `pred`.
pub fn mse_grad(pred: &[f32], target: &[f32], dpred: &mut [f32]) {
    todo!("kernels::mse_grad")
}

/// `param -= lr · grad`, in place.
pub fn sgd(param: &mut [f32], grad: &[f32], lr: f32) {
    todo!("kernels::sgd")
}
