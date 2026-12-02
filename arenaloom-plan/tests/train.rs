//! A whole training step: learning, packing equivalence, and zero allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use arenaloom::arena::Arena;
use arenaloom::exec::train_step;
use arenaloom_plan::data::{Rng, aligned_arena, init_params, read_f32s, write_batch};
use arenaloom_plan::graph::Mlp;
use arenaloom_plan::plan::{Options, Packer, PlanBuf, build};

/// Counts every allocation made by this test binary.
struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::SeqCst);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn plan(packer: Packer, budget: Option<usize>) -> PlanBuf {
    plan_for(vec![8, 64, 64, 64, 1], packer, budget)
}

fn plan_for(widths: Vec<usize>, packer: Packer, budget: Option<usize>) -> PlanBuf {
    let mlp = Mlp::new(16, widths).unwrap();
    build(
        &mlp,
        &Options {
            learning_rate: 0.05,
            packer,
            budget_bytes: budget,
        },
    )
    .unwrap()
}

/// Train `steps` steps from a fixed seed; return losses and the final parameters.
fn train(p: &PlanBuf, steps: usize) -> (Vec<f32>, Vec<Vec<f32>>) {
    let (mut buf, start) = aligned_arena(p.arena_bytes);
    let bytes = &mut buf[start..start + p.arena_bytes];
    let mut rng = Rng::new(7);
    init_params(p, bytes, &mut rng);
    let mut losses = Vec::with_capacity(steps);
    for _ in 0..steps {
        write_batch(p, bytes, &mut rng);
        let mut arena = Arena::new(bytes).unwrap();
        losses.push(train_step(&p.as_plan(), &mut arena).unwrap());
    }
    let params = p
        .graph
        .params
        .iter()
        .map(|&t| read_f32s(bytes, &p.tensors[usize::from(t)]))
        .collect();
    (losses, params)
}

#[test]
#[ignore = "stub: exec::train_step and everything it needs"]
fn the_loss_falls() {
    let (losses, _) = train(&plan(Packer::BestFit, None), 300);
    let first: f32 = losses[..20].iter().sum::<f32>() / 20.0;
    let last: f32 = losses[280..].iter().sum::<f32>() / 20.0;
    assert!(last < 0.5 * first, "{first} -> {last}");
}

#[test]
#[ignore = "stub: exec::train_step and everything it needs"]
fn packing_changes_bytes_not_results() {
    let bump = plan(Packer::Bump, None);
    let packed = plan(Packer::BestFit, None);
    assert!(
        packed.scratch_bytes * 2 <= bump.scratch_bytes,
        "at least 50% less scratch"
    );
    assert_eq!(train(&bump, 20), train(&packed, 20), "bit for bit");
}

#[test]
#[ignore = "stub: checkpoint and exec::train_step"]
fn checkpointing_fits_the_budget_and_changes_nothing_else() {
    // Eight equal hidden layers: dropping every other one clearly saves a quarter of the scratch.
    let deep = vec![8, 32, 32, 32, 32, 32, 32, 32, 32, 1];
    let free = plan_for(deep.clone(), Packer::BestFit, None);
    let budget = free.arena_bytes - free.scratch_bytes / 4;
    let tight = plan_for(deep, Packer::BestFit, Some(budget));
    assert!(tight.arena_bytes <= budget);
    assert!(tight.kept.iter().any(|k| !k), "something was dropped");
    assert_eq!(train(&free, 20), train(&tight, 20), "bit for bit");
}

#[test]
#[ignore = "stub: exec::train_step and everything it needs"]
fn train_step_allocates_nothing() {
    let p = plan(Packer::BestFit, None);
    let (mut buf, start) = aligned_arena(p.arena_bytes);
    let bytes = &mut buf[start..start + p.arena_bytes];
    let mut rng = Rng::new(7);
    init_params(&p, bytes, &mut rng);
    write_batch(&p, bytes, &mut rng);
    let plan = p.as_plan();
    let mut arena = Arena::new(bytes).unwrap();
    let before = ALLOCS.load(Ordering::SeqCst);
    for _ in 0..10 {
        train_step(&plan, &mut arena).unwrap();
    }
    assert_eq!(ALLOCS.load(Ordering::SeqCst) - before, 0);
}
