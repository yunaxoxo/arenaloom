//! Deterministic weights and toy data, written straight into arena bytes. **Finished.**
//!
//! The task: `y = sin(Σx) · 0.5` per output, `x` uniform in [-1, 1]. Small, smooth,
//! and learnable by a two-layer MLP in a few hundred steps.

use arenaloom::TensorInfo;

use crate::graph::Kind;
use crate::plan::PlanBuf;

/// xorshift64*: reproducible, no dependency.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    /// Uniform in [-1, 1).
    pub fn uniform(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40; // 24 bits
        (bits as f32 / (1u64 << 23) as f32) - 1.0
    }
}

/// A 16-aligned byte buffer of `len` bytes, without unsafe: over-allocate and slice.
pub fn aligned_arena(len: usize) -> (Vec<u8>, usize) {
    let buf = vec![0u8; len + arenaloom::ALIGN];
    let start = buf.as_ptr().align_offset(arenaloom::ALIGN);
    (buf, start)
}

pub fn write_f32s(arena: &mut [u8], t: &TensorInfo, values: &[f32]) {
    assert_eq!(values.len(), t.len(), "value count must match the tensor");
    for (i, v) in values.iter().enumerate() {
        let at = t.offset + 4 * i;
        arena[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
}

pub fn read_f32s(arena: &[u8], t: &TensorInfo) -> Vec<f32> {
    (0..t.len())
        .map(|i| {
            let at = t.offset + 4 * i;
            f32::from_le_bytes(arena[at..at + 4].try_into().expect("4 bytes"))
        })
        .collect()
}

/// Uniform weights scaled by `1/sqrt(fan_in)`, zero biases.
pub fn init_params(plan: &PlanBuf, arena: &mut [u8], rng: &mut Rng) {
    for &p in &plan.graph.params {
        let d = plan.graph.desc(p);
        let t = &plan.tensors[usize::from(p)];
        let values: Vec<f32> = match d.kind {
            Kind::Weight => {
                let scale = 1.0 / (d.rows as f32).sqrt();
                (0..t.len()).map(|_| rng.uniform() * scale).collect()
            }
            _ => vec![0.0; t.len()],
        };
        write_f32s(arena, t, &values);
    }
}

/// A fresh batch into the input and target tensors.
pub fn write_batch(plan: &PlanBuf, arena: &mut [u8], rng: &mut Rng) {
    let x = &plan.tensors[usize::from(plan.graph.input)];
    let y = &plan.tensors[usize::from(plan.graph.target)];
    let xs: Vec<f32> = (0..x.len()).map(|_| rng.uniform()).collect();
    let ys: Vec<f32> = (0..y.len())
        .map(|i| {
            let row = i / y.cols;
            let s: f32 = xs[row * x.cols..(row + 1) * x.cols].iter().sum();
            0.5 * s.sin()
        })
        .collect();
    write_f32s(arena, x, &xs);
    write_f32s(arena, y, &ys);
}
