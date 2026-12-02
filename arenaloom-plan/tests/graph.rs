//! The MLP graph and the runtime's no_std promise (finished code).

use arenaloom::Op;
use arenaloom_plan::graph::{Kind, Mlp, mlp};

#[test]
fn a_two_layer_mlp_has_the_expected_ops_and_shapes() {
    let g = mlp(&Mlp::new(4, vec![3, 5, 2]).unwrap());
    let names: Vec<&str> = g.tensors.iter().map(|d| d.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "x", "y", "W1", "b1", "z1", "a1", "h1", "W2", "b2", "z2", "a2", "loss"
        ]
    );
    assert_eq!(g.forward.len(), 6); // matmul, bias, relu; matmul, bias; loss
    assert!(matches!(g.forward[5], Op::MseLoss { .. }));
    assert_eq!((g.desc(2).rows, g.desc(2).cols), (3, 5));
    assert_eq!(g.params.len(), 4);
    assert_eq!(g.layers.len(), 2);
    assert_eq!(g.desc(g.layers[0].output).name, "h1");
    assert_eq!(g.desc(g.loss).kind, Kind::Loss);
}

#[test]
fn every_op_reads_what_was_written_before_it() {
    let g = mlp(&Mlp::new(2, vec![4, 8, 8, 1]).unwrap());
    let mut ready = vec![false; g.tensors.len()];
    for &p in &g.params {
        ready[usize::from(p)] = true;
    }
    ready[usize::from(g.input)] = true;
    ready[usize::from(g.target)] = true;
    for op in &g.forward {
        let (reads, n) = op.reads();
        assert!(reads[..n].iter().all(|&t| ready[usize::from(t)]), "{op:?}");
        ready[usize::from(op.writes())] = true;
    }
}

#[test]
fn the_runtime_names_neither_std_nor_alloc() {
    let src = concat!(env!("CARGO_MANIFEST_DIR"), "/../arenaloom/src");
    for entry in std::fs::read_dir(src).unwrap() {
        let path = entry.unwrap().path();
        let text = std::fs::read_to_string(&path).unwrap();
        for banned in [
            "extern crate alloc",
            "extern crate std",
            "use std::",
            "use alloc::",
            "std::",
            "alloc::",
        ] {
            let hits = text
                .lines()
                .filter(|l| !l.trim_start().starts_with("//") && l.contains(banned))
                .count();
            assert_eq!(hits, 0, "{} uses {banned}", path.display());
        }
    }
}
