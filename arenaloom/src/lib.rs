//! # arenaloom: execute a statically planned training step in a caller's byte slice
//!
//! `#![no_std]` with no `alloc`: this crate cannot allocate, by construction.
//! A [`Plan`] (made by the `arenaloom-plan` crate, or baked into a binary)
//! says where every tensor lives in the arena and which ops to run; the
//! runtime only executes it.
//!
//! | File        | Status                                                    |
//! |-------------|-----------------------------------------------------------|
//! | `lib.rs`    | **done**: the plan format (tensors, ops, errors)          |
//! | `arena.rs`  | **`todo!()`**: typed, non-overlapping views of the bytes   |
//! | `kernels.rs`| **`todo!()`**: forward and backward kernels, SGD           |
//! | `exec.rs`   | **`todo!()`**: `train_step`, the interpreter loop          |
//! | `bf16.rs`   | **`todo!()`**: bfloat16 conversion                         |

#![no_std]

pub mod arena;
pub mod bf16;
pub mod exec;
pub mod kernels;

/// Every tensor offset is a multiple of this.
pub const ALIGN: usize = 16;

/// Index into [`Plan::tensors`].
pub type TensorId = u16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    /// bfloat16: the top 16 bits of an `f32`. Activations only; never weights or gradients.
    Bf16,
}

impl DType {
    pub const fn size(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::Bf16 => 2,
        }
    }
}

/// Where one tensor lives and what shape it has. Every tensor is a row-major matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorInfo {
    pub offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub dtype: DType,
}

impl TensorInfo {
    pub const fn len(&self) -> usize {
        self.rows * self.cols
    }

    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub const fn bytes(&self) -> usize {
        self.len() * self.dtype.size()
    }
}

/// One instruction. Shapes are the operands' `rows × cols`; Part B of the
/// specification defines what each computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// `out[r×c] = a[r×k] · b[k×c]`
    MatMul {
        a: TensorId,
        b: TensorId,
        out: TensorId,
    },
    /// `out[r×c] = x[r×c] + bias[1×c]` (the bias row added to every row)
    AddBias {
        x: TensorId,
        bias: TensorId,
        out: TensorId,
    },
    /// `out = max(x, 0)` elementwise
    Relu { x: TensorId, out: TensorId },
    /// `out[1×1] = mean((pred − target)²)` over all elements
    MseLoss {
        pred: TensorId,
        target: TensorId,
        out: TensorId,
    },
    /// The gradient of `MseLoss` with respect to `pred`.
    MseLossGrad {
        pred: TensorId,
        target: TensorId,
        dpred: TensorId,
    },
    /// The gradient of `Relu` with respect to its input `x`, given `dout`.
    ReluGrad {
        x: TensorId,
        dout: TensorId,
        dx: TensorId,
    },
    /// The gradient of `MatMul` with respect to `a`, given `dout` and `b`.
    MatMulGradA {
        dout: TensorId,
        b: TensorId,
        da: TensorId,
    },
    /// The gradient of `MatMul` with respect to `b`, given `a` and `dout`.
    MatMulGradB {
        a: TensorId,
        dout: TensorId,
        db: TensorId,
    },
    /// The gradient of `AddBias` with respect to `bias`, given `dout`.
    BiasGrad { dout: TensorId, dbias: TensorId },
    /// `param -= lr · grad`
    Sgd { param: TensorId, grad: TensorId },
}

impl Op {
    /// The tensors this op reads.
    pub fn reads(&self) -> ([TensorId; 2], usize) {
        match *self {
            Op::MatMul { a, b, .. } => ([a, b], 2),
            Op::AddBias { x, bias, .. } => ([x, bias], 2),
            Op::Relu { x, .. } => ([x, 0], 1),
            Op::MseLoss { pred, target, .. } | Op::MseLossGrad { pred, target, .. } => {
                ([pred, target], 2)
            }
            Op::ReluGrad { x, dout, .. } => ([x, dout], 2),
            Op::MatMulGradA { dout, b, .. } => ([dout, b], 2),
            Op::MatMulGradB { a, dout, .. } => ([a, dout], 2),
            Op::BiasGrad { dout, .. } => ([dout, 0], 1),
            Op::Sgd { param, grad } => ([param, grad], 2),
        }
    }

    /// The tensor this op writes. `Sgd` writes its `param` in place.
    pub fn writes(&self) -> TensorId {
        match *self {
            Op::MatMul { out, .. }
            | Op::AddBias { out, .. }
            | Op::Relu { out, .. }
            | Op::MseLoss { out, .. } => out,
            Op::MseLossGrad { dpred, .. } => dpred,
            Op::ReluGrad { dx, .. } => dx,
            Op::MatMulGradA { da, .. } => da,
            Op::MatMulGradB { db, .. } => db,
            Op::BiasGrad { dbias, .. } => dbias,
            Op::Sgd { param, .. } => param,
        }
    }
}

/// A complete training step: borrowed slices, so a plan can live in a `static`.
#[derive(Debug, Clone, Copy)]
pub struct Plan<'p> {
    pub tensors: &'p [TensorInfo],
    pub program: &'p [Op],
    /// The arena must be at least this long.
    pub arena_bytes: usize,
    pub learning_rate: f32,
    /// The caller writes the batch here before each step.
    pub input: TensorId,
    pub target: TensorId,
    /// The 1×1 tensor holding the loss after the step.
    pub loss: TensorId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The arena is shorter than `plan.arena_bytes`.
    ArenaTooSmall { need: usize, have: usize },
    /// The arena's start address is not a multiple of [`ALIGN`].
    MisalignedArena,
    /// A tensor's offset, size or dtype is not what the plan format allows.
    BadTensor(TensorId),
    /// An op's operand shapes do not fit together.
    ShapeMismatch { op: usize },
}
