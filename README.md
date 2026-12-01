# tessera

**`#![no_std]` Zero-Allocation Static-Arena Autograd & Mixed-Precision Micro-Training Engine in Rust**

*Plan lifetimes statically. Pack tensors in place. Rematerialize under hard RAM caps.*

`tessera` is a zero-heap-allocation reverse-mode automatic differentiation and micro-training engine written in pure `#![no_std]` Rust with zero `extern crate alloc` linkage. Instead of allocating dynamic heap buffers during forward and backward passes, `tessera` compiles a static neural network computation graph into a deterministic execution plan over a single caller-supplied `&mut [u8]` slice—tiling non-overlapping activations and gradients via interval coloring, storing activations in mixed precision (`FP32` / `BF16` / `INT8`), and automatically trading recomputation for bytes when constrained by a hard RAM ceiling (`--budget B`).

---

## Why `tessera`?

Standard ML runtimes (`PyTorch`, `burn`, `candle`) rely on dynamic heap allocators and runtime reference counting, while embedded inference engines (`TFLite Micro`) strip out backpropagation entirely. `tessera` brings deterministic, bounded-memory training to bare-metal, WASM, and strict-RAM environments:

1. **`#![no_std]` Zero-Heap Guarantee (`0` `alloc` Linkage):**
   The core crate compiles without `std` or `alloc`, proving by construction—and verifying in CI via a custom `#[global_allocator]` harness—that `train_step()` performs `0` heap allocations.
2. **Interval-Colored Dynamic Storage Allocation (DSA):**
   Computes exact tensor birth and death steps $[t_{\text{birth}}, t_{\text{death}}]$ across the forward + backward tape and packs ephemeral buffers into overlapping aligned offsets, cutting peak scratch RAM by 50–70% compared to linear bump allocation.
3. **Hard RAM-Budget Activation Checkpointing (`--budget B`):**
   When full activation storage exceeds a caller-defined byte cap (e.g., `16 KB`), a dynamic-programming rematerialization solver selects optimal checkpoint boundaries—discarding intermediate activations during forward and recomputing them just-in-time during backpropagation to stay strictly under the byte ceiling.
4. **Mixed-Precision Slab Views (`FP32` / `BF16` / `INT8`):**
   Packs forward activations as `BF16` or per-tensor symmetric `INT8` alongside `FP32` master weights and gradient accumulators to halve or quarter scratch slab width without sacrificing convergence.
5. **Closed-Loop Ecosystem Integration (`kuro` & `sluice`):**
   Compiles cleanly to `wasm32-unknown-unknown` for step-by-step linear memory forensics inside `kuro`, while exporting its recomputation-vs-storage cost model to `sluice` for NVMe swap arbitration.

---

## System Pipeline

```text
  [ Static Model Graph Definition (Ops, Shapes & Byte Budget B) ]
                                 │
                                 ▼
        ┌─────────────────────────────────────────────────┐
        │       Liveness & Interval Arena Planner         │
        │  - Computes [birth_step, death_step] Lifetimes  │
        │  - DP Checkpointing Solver (if > Budget B)      │
        │  - Best-Fit Decreasing Aligned Offset Packer    │
        └────────────────────────┬────────────────────────┘
                                 │
                                 ▼
        ┌─────────────────────────────────────────────────┐
        │        Caller-Supplied Arena (&mut [u8])        │
        │  [ Persistent Weights | Optim State | Scratch ] │
        └────────────────────────┬────────────────────────┘
                                 │
                                 ▼
        ┌─────────────────────────────────────────────────┐
        │     Zero-Alloc Forward / Backward Tape Loop     │
        │  - FP32 / BF16 / INT8 Numerical Kernels         │
        │  - In-Place SGD / AdamW Parameter Updates       │
        └─────────────────────────────────────────────────┘
```

---

## Repository Structure

```text
tessera/
├── Cargo.toml                  # `#![no_std]` core crate + std CLI & visualizer binary
├── src/
│   ├── lib.rs                  # Public `#![no_std]` engine API & error types
│   ├── arena.rs                # Aligned byte-slice partitioning & non-owning tensor views
│   ├── graph.rs                # Fixed-capacity static computation graph & op tape
│   ├── planner.rs              # Liveness analyzer & Best-Fit Decreasing DSA interval packer
│   ├── checkpoint.rs           # DP activation checkpointing (rematerialization) solver
│   ├── kernels.rs              # Forward & reverse-mode kernels (MatMul, Norm, Loss)
│   ├── optim.rs                # Zero-allocation SGD & AdamW optimizer updates
│   └── svg_map.rs              # 2D Space-Time memory packing SVG & JSON trace emitter
├── tests/
│   ├── finite_diff.rs          # Central finite-difference numerical gradient verification
│   ├── arena_bounds.rs         # Custom `#[global_allocator]` 0-byte allocation proof
│   └── budget_checkpoint.rs    # Convergence & peak-byte enforcement under tight RAM caps
└── web/                        # Interactive 2D Space-Time Memory Slab Visualizer
```

---

## Local Development Setup

### Prerequisites
* **Rust 1.78+** (via `rustup`, including `wasm32-unknown-unknown` target for WASM builds)
* **Node.js 20+** (optional, for the `web/` Space-Time Memory Slab Visualizer)

### 1. Clone & Verify `#![no_std]` Build
```bash
git clone [https://github.com/yunaxoxo/tessera.git](https://github.com/yunaxoxo/tessera.git)
cd tessera
cargo check --no-default-features
```

### 2. Run Gradient Verification & Zero-Allocation Tests
```bash
# Run finite-difference gradient checks, budget checkpointing & 0-alloc proofs
cargo test --no-fail-fast
```

### 3. Generate 2D Space-Time Memory Slab Map & Launch Visualizer
```bash
# Emit JSON & SVG packing trace for a 4-layer MLP under a 16 KB RAM cap
cargo run --features cli -- plan --layers 4 --budget 16384 --out trace.json

# Launch interactive 2D Space-Time Slab Visualizer
cd web && npm install && npm run dev
```

---

## CI Verification Gates

| Metric | Target |
| :--- | :--- |
| Heap allocations during `train_step()` | `0` bytes (`alloc_calls == 0`) |
| Max relative gradient error vs. central finite diff (`FP32`) | $< 10^{-5}$ |
| Scratch RAM reduction vs. linear bump allocator | $\ge 50\%$ on 4+ layer MLPs |
| `train_step()` latency (4-layer MLP, batch 32) | $< 250\,\mu\text{s}$ |

---

## Author & License

* **Frendzo Charles Pelagio** — Core Systems Architecture & Implementation
* **License** — Refer to the repository's `LICENSE` file for terms and conditions.
