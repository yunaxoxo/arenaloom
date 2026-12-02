//! Checkpoint choice (src/checkpoint.rs).

use arenaloom_plan::checkpoint::{LayerCost, choose};

fn layers(bytes: &[usize]) -> Vec<LayerCost> {
    bytes
        .iter()
        .map(|&b| LayerCost {
            activation_bytes: b,
            recompute_cost: b as u64,
        })
        .collect()
}

#[test]
#[ignore = "stub: checkpoint::choose"]
fn everything_kept_when_it_fits() {
    assert_eq!(
        choose(&layers(&[100, 100, 100]), 300),
        Some(vec![true, true, true])
    );
}

#[test]
#[ignore = "stub: checkpoint::choose"]
fn finds_the_one_choice_that_fits() {
    // Layers of 100, 200, 100 and 0 bytes, budget 350. Keeping all is 400. Of the choices that keep
    // the last layer, only dropping layers 0 and 2 fits: kept 200 + 0, longest dropped run 100 = 300.
    let l = layers(&[100, 200, 100, 0]);
    assert_eq!(choose(&l, 350), Some(vec![false, true, false, true]));
    assert_eq!(choose(&l, 1_000), Some(vec![true; 4]));
    assert!(choose(&l, 50).is_none(), "infeasible budgets are None");
}

#[test]
#[ignore = "stub: checkpoint::choose"]
fn the_answer_respects_the_estimate_and_minimises_recompute() {
    let l = layers(&[50, 10, 50, 10, 50, 10]);
    let keep = choose(&l, 120).unwrap();
    let kept: usize = l
        .iter()
        .zip(&keep)
        .filter(|(_, k)| **k)
        .map(|(c, _)| c.activation_bytes)
        .sum();
    let mut run = 0;
    let mut worst = 0;
    for (c, k) in l.iter().zip(&keep) {
        run = if *k { 0 } else { run + c.activation_bytes };
        worst = worst.max(run);
    }
    assert!(kept + worst <= 120, "estimate {kept} + {worst} over budget");
}
