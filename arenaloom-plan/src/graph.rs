//! An MLP as tensors and forward ops. **Finished.**
//!
//! Layer `i` (1-based): `z_i = h_{i-1} · W_i`, `a_i = z_i + b_i`, and, except
//! after the last layer, `h_i = relu(a_i)`. `h_0` is the input `x`. The loss is
//! `mse(a_L, y)`.

use std::ops::Range;

use arenaloom::{Op, TensorId};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Input,
    Target,
    Weight,
    Bias,
    Activation,
    Loss,
    Grad,
    /// An activation computed a second time during backward (checkpointing).
    Recomputed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TensorDesc {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub kind: Kind,
}

/// The forward ops of one layer, and the tensor that carries its output onward.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layer {
    pub ops: Range<usize>,
    pub output: TensorId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Graph {
    pub tensors: Vec<TensorDesc>,
    pub forward: Vec<Op>,
    pub layers: Vec<Layer>,
    /// Weights and biases, in layer order.
    pub params: Vec<TensorId>,
    pub input: TensorId,
    pub target: TensorId,
    pub loss: TensorId,
}

impl Graph {
    /// Add a tensor; returns its id.
    pub fn add(
        &mut self,
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        kind: Kind,
    ) -> TensorId {
        self.tensors.push(TensorDesc {
            name: name.into(),
            rows,
            cols,
            kind,
        });
        TensorId::try_from(self.tensors.len() - 1).expect("at most 65 536 tensors")
    }

    pub fn desc(&self, id: TensorId) -> &TensorDesc {
        &self.tensors[usize::from(id)]
    }
}

/// `widths[0]` inputs, `widths[last]` outputs, hidden layers between.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Mlp {
    pub batch: usize,
    pub widths: Vec<usize>,
}

impl Mlp {
    pub fn new(batch: usize, widths: Vec<usize>) -> Result<Self, String> {
        if batch == 0 || widths.len() < 2 || widths.contains(&0) {
            return Err("an MLP needs a batch, at least two widths, and no zero width".into());
        }
        Ok(Self { batch, widths })
    }
}

pub fn mlp(m: &Mlp) -> Graph {
    let mut g = Graph {
        tensors: Vec::new(),
        forward: Vec::new(),
        layers: Vec::new(),
        params: Vec::new(),
        input: 0,
        target: 0,
        loss: 0,
    };
    let last = m.widths.len() - 1;
    g.input = g.add("x", m.batch, m.widths[0], Kind::Input);
    g.target = g.add("y", m.batch, m.widths[last], Kind::Target);
    let mut h = g.input;
    for i in 1..=last {
        let start = g.forward.len();
        let w = g.add(format!("W{i}"), m.widths[i - 1], m.widths[i], Kind::Weight);
        let b = g.add(format!("b{i}"), 1, m.widths[i], Kind::Bias);
        g.params.extend([w, b]);
        let z = g.add(format!("z{i}"), m.batch, m.widths[i], Kind::Activation);
        let a = g.add(format!("a{i}"), m.batch, m.widths[i], Kind::Activation);
        g.forward.push(Op::MatMul { a: h, b: w, out: z });
        g.forward.push(Op::AddBias {
            x: z,
            bias: b,
            out: a,
        });
        h = a;
        if i < last {
            let r = g.add(format!("h{i}"), m.batch, m.widths[i], Kind::Activation);
            g.forward.push(Op::Relu { x: a, out: r });
            h = r;
        }
        g.layers.push(Layer {
            ops: start..g.forward.len(),
            output: h,
        });
    }
    g.loss = g.add("loss", 1, 1, Kind::Loss);
    g.forward.push(Op::MseLoss {
        pred: h,
        target: g.target,
        out: g.loss,
    });
    g
}
