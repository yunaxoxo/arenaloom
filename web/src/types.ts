// Mirrors arenaloom-plan/src/trace.rs and graph.rs (serde names).

export type Kind = "input" | "target" | "weight" | "bias" | "activation" | "loss" | "grad" | "recomputed";

export interface TensorRow {
  name: string;
  kind: Kind;
  rows: number;
  cols: number;
  bytes: number;
  offset: number;
  persistent: boolean;
  interval: { birth: number; death: number } | null;
}

export interface PlanTrace {
  packer: string;
  arena_bytes: number;
  persistent_bytes: number;
  scratch_bytes: number;
  bump_scratch_bytes: number;
  kept_layers: boolean[];
  program: string[];
  tensors: TensorRow[];
}

export interface Trace {
  source: "live" | "sample";
  mlp: { batch: number; widths: number[] };
  budget_bytes: number | null;
  plans: PlanTrace[];
  losses: number[];
}
