//! The JSON trace the slab visualizer reads. **Finished.**

use serde::Serialize;

use crate::graph::{Kind, Mlp};
use crate::liveness::Interval;
use crate::plan::PlanBuf;

#[derive(Debug, Clone, Serialize)]
pub struct TensorRow {
    pub name: String,
    pub kind: Kind,
    pub rows: usize,
    pub cols: usize,
    pub bytes: usize,
    pub offset: usize,
    pub persistent: bool,
    pub interval: Option<Interval>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PlanTrace {
    pub packer: &'static str,
    pub arena_bytes: usize,
    pub persistent_bytes: usize,
    pub scratch_bytes: usize,
    pub bump_scratch_bytes: usize,
    pub kept_layers: Vec<bool>,
    pub program: Vec<String>,
    pub tensors: Vec<TensorRow>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Trace {
    pub source: &'static str,
    pub mlp: Mlp,
    pub budget_bytes: Option<usize>,
    pub plans: Vec<PlanTrace>,
    /// Loss per step, when the CLI trained.
    pub losses: Vec<f32>,
}

pub fn plan_trace(plan: &PlanBuf, packer: &'static str) -> PlanTrace {
    PlanTrace {
        packer,
        arena_bytes: plan.arena_bytes,
        persistent_bytes: plan.persistent_bytes,
        scratch_bytes: plan.scratch_bytes,
        bump_scratch_bytes: plan.bump_scratch_bytes,
        kept_layers: plan.kept.clone(),
        program: plan.program.iter().map(|op| format!("{op:?}")).collect(),
        tensors: plan
            .graph
            .tensors
            .iter()
            .zip(&plan.tensors)
            .enumerate()
            .map(|(i, (d, t))| TensorRow {
                name: d.name.clone(),
                kind: d.kind,
                rows: d.rows,
                cols: d.cols,
                bytes: t.bytes(),
                offset: t.offset,
                persistent: plan.persistent[i],
                interval: plan.intervals[i],
            })
            .collect(),
    }
}
