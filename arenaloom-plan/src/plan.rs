//! Assembling a plan from the pieces. **Finished.**
//!
//! Layout: persistent tensors (input, target, parameters, loss) first, in id
//! order, each aligned; then the scratch region, placed by the chosen packer.
//! Gradients are scratch: each lives from its op to the `Sgd` that consumes it.

use arenaloom::{ALIGN, DType, Op, Plan, TensorInfo};

use crate::checkpoint::{self, LayerCost};
use crate::graph::{self, Graph, Kind, Mlp};
use crate::liveness::{self, Interval};
use crate::pack::{self, align_up};
use crate::tape;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packer {
    Bump,
    BestFit,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    pub learning_rate: f32,
    pub packer: Packer,
    /// Fit the whole arena in this many bytes, recomputing activations if needed.
    pub budget_bytes: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanError {
    /// No choice of kept layers fits the activation estimate in the budget.
    Infeasible { budget: usize },
    /// The packed arena is larger than the budget.
    OverBudget { need: usize, budget: usize },
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::Infeasible { budget } => {
                write!(f, "no checkpoint choice fits {budget} bytes")
            }
            PlanError::OverBudget { need, budget } => {
                write!(
                    f,
                    "the packed arena needs {need} bytes; the budget is {budget}"
                )
            }
        }
    }
}

/// An owned plan: lend it to the runtime with [`PlanBuf::as_plan`].
#[derive(Debug, Clone)]
pub struct PlanBuf {
    pub graph: Graph,
    pub tensors: Vec<TensorInfo>,
    pub program: Vec<Op>,
    pub intervals: Vec<Option<Interval>>,
    pub persistent: Vec<bool>,
    pub persistent_bytes: usize,
    pub scratch_bytes: usize,
    /// What the scratch region would take with nothing reused.
    pub bump_scratch_bytes: usize,
    pub arena_bytes: usize,
    pub learning_rate: f32,
    /// Per layer: kept (`true`) or recomputed. All `true` without a budget.
    pub kept: Vec<bool>,
}

impl PlanBuf {
    pub fn as_plan(&self) -> Plan<'_> {
        Plan {
            tensors: &self.tensors,
            program: &self.program,
            arena_bytes: self.arena_bytes,
            learning_rate: self.learning_rate,
            input: self.graph.input,
            target: self.graph.target,
            loss: self.graph.loss,
        }
    }
}

fn is_persistent(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::Input | Kind::Target | Kind::Weight | Kind::Bias | Kind::Loss
    )
}

/// Activation bytes and forward work per layer, for the checkpoint chooser.
pub fn layer_costs(graph: &Graph) -> Vec<LayerCost> {
    graph
        .layers
        .iter()
        .map(|layer| {
            let ops = &graph.forward[layer.ops.clone()];
            let bytes = ops
                .iter()
                .map(|op| {
                    let d = graph.desc(op.writes());
                    d.rows * d.cols * DType::F32.size()
                })
                .sum();
            let work = ops
                .iter()
                .map(|op| {
                    let d = graph.desc(op.writes());
                    (d.rows * d.cols) as u64
                })
                .sum();
            LayerCost {
                activation_bytes: bytes,
                recompute_cost: work,
            }
        })
        .collect()
}

/// Plan a training step. With a budget, the whole arena fits in it: choose kept layers for an
/// activation budget, pack, and if the packed arena is still over, shrink the activation budget by
/// the overshoot and choose again, until it fits or nothing more can be dropped.
pub fn build(mlp: &Mlp, options: &Options) -> Result<PlanBuf, PlanError> {
    let Some(budget) = options.budget_bytes else {
        return Ok(assemble(mlp, options, None));
    };
    let free = assemble(mlp, options, None);
    if free.arena_bytes <= budget {
        return Ok(free);
    }
    let costs = layer_costs(&free.graph);
    let mut activation_budget = budget.saturating_sub(free.persistent_bytes);
    loop {
        let keep = checkpoint::choose(&costs, activation_budget)
            .ok_or(PlanError::Infeasible { budget })?;
        let plan = assemble(mlp, options, Some(&keep));
        if plan.arena_bytes <= budget {
            return Ok(plan);
        }
        if activation_budget == 0 {
            return Err(PlanError::OverBudget {
                need: plan.arena_bytes,
                budget,
            });
        }
        activation_budget = activation_budget.saturating_sub((plan.arena_bytes - budget).max(1));
    }
}

/// One plan for a fixed choice of kept layers (`None`: keep everything).
fn assemble(mlp: &Mlp, options: &Options, keep: Option<&[bool]>) -> PlanBuf {
    let mut graph = graph::mlp(mlp);
    let backward = tape::backward(&mut graph);
    let kept = keep.map_or_else(|| vec![true; graph.layers.len()], <[bool]>::to_vec);
    let mut program = if kept.iter().all(|&k| k) {
        let mut p = graph.forward.clone();
        p.extend(backward.ops.iter().copied());
        p
    } else {
        checkpoint::rematerialize(&mut graph, &backward.ops, &kept)
    };
    program.extend(
        backward
            .grads
            .iter()
            .map(|&(param, grad)| Op::Sgd { param, grad }),
    );

    let persistent: Vec<bool> = graph
        .tensors
        .iter()
        .map(|d| is_persistent(d.kind))
        .collect();
    let sizes: Vec<usize> = graph.tensors.iter().map(|d| d.rows * d.cols * 4).collect();
    let intervals = liveness::intervals(graph.tensors.len(), &program, &persistent);

    let bump = pack::bump(&sizes, &intervals, ALIGN);
    let packing = match options.packer {
        Packer::Bump => bump.clone(),
        Packer::BestFit => pack::best_fit(&sizes, &intervals, ALIGN),
    };

    let mut tensors = Vec::with_capacity(graph.tensors.len());
    let mut end = 0;
    for (i, d) in graph.tensors.iter().enumerate() {
        let offset = if persistent[i] {
            let at = end;
            end = align_up(end + sizes[i], ALIGN);
            at
        } else {
            0 // fixed below, once the persistent region's size is known
        };
        tensors.push(TensorInfo {
            offset,
            rows: d.rows,
            cols: d.cols,
            dtype: DType::F32,
        });
    }
    let persistent_bytes = end;
    for (i, t) in tensors.iter_mut().enumerate() {
        if !persistent[i] {
            t.offset = persistent_bytes + packing.offsets[i];
        }
    }
    PlanBuf {
        graph,
        tensors,
        program,
        intervals,
        persistent,
        persistent_bytes,
        scratch_bytes: packing.bytes,
        bump_scratch_bytes: bump.bytes,
        arena_bytes: persistent_bytes + packing.bytes,
        learning_rate: options.learning_rate,
        kept,
    }
}
