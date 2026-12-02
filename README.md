# arenaloom

**Plan a neural network's training step ahead of time; run it in a byte slice you own, with no allocator.**

arenaloom splits training into two programs. The **planner** (`arenaloom-plan`, ordinary Rust) builds the computation
graph, derives the backward pass, works out when every intermediate tensor is born and dies, and packs tensors whose
lifetimes do not overlap into the same bytes. Under a byte budget it also chooses which activations to drop and
recompute during the backward pass. The **runtime** (`arenaloom`, `#![no_std]`, no `alloc`) only executes that plan:
every activation, gradient and weight lives at a fixed offset in one `&mut [u8]` the caller provides, and a training
step allocates nothing.

```
            arenaloom-plan (std, runs once)                         arenaloom (no_std, every step)
 MLP ─▶ graph ─▶ backward ops ─▶ lifetimes ─▶ packing ─▶ Plan ─▶ train_step(plan, &mut [u8]) ─▶ loss
                                     │            ▲                │
                                     └─ budget? ──┴─ drop and      └─ kernels: matmul, bias, relu, mse,
                                        recompute activations         their gradients, SGD
```

**Status.** The plan format, graph builder, plan assembly, bump allocator (the baseline), traces, toy data, CLI,
tests, CI and the slab visualizer are complete. The interesting parts are being written by hand as a learning project:
the backward pass, liveness, best-fit packing, checkpointing, the arena views, the kernels, the interpreter and
bfloat16. Until they exist, `arenaloom` names the piece it is waiting for and the visualizer shows a bundled sample.

| Part | State |
|---|---|
| Plan format, graph, assembly, bump allocator, traces, CLI, visualizer, tests, CI | complete |
| Reverse-mode autograd tape (`arenaloom-plan/src/tape.rs`) | in progress |
| Liveness and best-fit packing (`liveness.rs`, `pack.rs`) | in progress |
| Budgeted checkpointing (`checkpoint.rs`) | in progress |
| Arena views, kernels, interpreter (`arenaloom/src/arena.rs`, `kernels.rs`, `exec.rs`) | in progress |
| bfloat16 activations (`arenaloom/src/bf16.rs`) | in progress |

## Prior art

The idea of moving automatic differentiation to compile time and planning memory statically comes from MIT's Tiny
Training Engine ("On-Device Training Under 256KB Memory", Lin et al., NeurIPS 2022), written in C on TVM. In Rust, the
crates that run on microcontrollers are inference-only (`embedded-nn`, MicroFlow) or train with heap allocation; no
`no_std`, allocator-free training engine with a byte budget appears to exist. arenaloom is that engine, built to be
small enough to read.

## Guarantees

| Guarantee | How it is checked |
|---|---|
| The runtime cannot allocate | `#![no_std]`, no `alloc`; CI builds it for `thumbv7em-none-eabihf` and `wasm32-unknown-unknown`; a test greps its source for `std` and `alloc` |
| A training step allocates nothing | a counting global allocator observes ten steps |
| Packing changes bytes, never results | the bump-allocated and packed plans train to bit-identical parameters |
| Packing pays | at least 50% less scratch than bump allocation on a 4-layer MLP |
| Checkpointing changes bytes, never results | a budgeted plan fits its budget and trains bit-identically |
| Gradients are right | every kernel's gradient matches central finite differences |

## Quick start

```bash
cargo test                       # finished code passes; tests for unwritten pieces are ignored and named
cargo test -- --ignored          # the to-do list
cargo run -- plan                # once the planner exists: bump vs packed, as JSON
cargo run -- train --out web/public/trace.json && (cd web && npm install && npm run dev)
```

## Command line

`arenaloom plan` plans the step with bump allocation and with best-fit packing; `arenaloom train` plans with packing and
trains on a toy regression task (`y = ½ sin Σx`). Both print a JSON trace to standard output or `--out FILE`; `train`
also prints one `{"step", "loss"}` line per step to standard error. Exit codes: `0`, `1` an error (including an
unwritten piece, named), `2` usage.

| Option | Default | Meaning |
|---|---|---|
| `--widths` | `8,64,64,64,1` | layer widths, input first |
| `--batch` | 16 | rows per batch |
| `--budget` | none | fit the whole arena in this many bytes, recomputing activations if needed |
| `--lr`, `--steps`, `--seed` | 0.05, 300, 7 | training |

## Layout

| Path | Holds |
|---|---|
| `arenaloom/` | the `no_std` runtime: `lib.rs` (plan format), `arena.rs`, `kernels.rs`, `exec.rs`, `bf16.rs` |
| `arenaloom-plan/` | the planner and CLI: `graph.rs`, `tape.rs`, `liveness.rs`, `pack.rs`, `checkpoint.rs`, `plan.rs`, `trace.rs`, `data.rs`, `main.rs` |
| `arenaloom-plan/tests/` | contract tests; those for unwritten pieces are `#[ignore]`d |
| `web/` | the slab visualizer, reading `public/trace.json` or its sample |

## Slab visualizer

The headline states the packed plan's saving. Below it, every scratch tensor as a rectangle: across, the program steps it is alive; down, the bytes it occupies. Switch
between "nothing reused" and "packed" on the same scale, where the band packing reclaimed is marked; read the same
tensors in a list beside the map (hover, tap, tab or arrow through it and the rectangle lights up), with the selected
tensor explained: what it is, its shape, offset and lifetime, and how many other tensors reuse its bytes; and follow
the training loss.

## Author & License

* **Frendzo Charles Pelagio** — Core Systems Architecture & Implementation
* **License** — Refer to the repository's `LICENSE` file for terms and conditions.
