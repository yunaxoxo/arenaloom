//! The autograd tape (src/tape.rs).

use arenaloom::Op;
use arenaloom_plan::graph::{Kind, Mlp, mlp};
use arenaloom_plan::tape::backward;

#[test]
#[ignore = "stub: tape::backward"]
fn one_gradient_per_parameter_none_for_data() {
    let mut g = mlp(&Mlp::new(4, vec![3, 5, 2]).unwrap());
    let params = g.params.clone();
    let bw = backward(&mut g);
    assert_eq!(bw.grads.iter().map(|&(p, _)| p).collect::<Vec<_>>(), params);
    for &(p, d) in &bw.grads {
        assert_eq!(g.desc(d).kind, Kind::Grad);
        assert_eq!(
            (g.desc(d).rows, g.desc(d).cols),
            (g.desc(p).rows, g.desc(p).cols)
        );
        assert_eq!(g.desc(d).name, format!("d{}", g.desc(p).name));
    }
    let writes: Vec<_> = bw.ops.iter().map(Op::writes).collect();
    assert!(
        !writes.iter().any(|&t| t == g.input || t == g.target),
        "no gradient for x or y"
    );
}

#[test]
#[ignore = "stub: tape::backward"]
fn the_backward_ops_only_read_what_exists() {
    let mut g = mlp(&Mlp::new(2, vec![4, 8, 8, 1]).unwrap());
    let bw = backward(&mut g);
    let mut ready = vec![false; g.tensors.len()];
    for &t in g.params.iter().chain([&g.input, &g.target]) {
        ready[usize::from(t)] = true;
    }
    let mut written = std::collections::HashSet::new();
    for op in g.forward.iter().chain(&bw.ops) {
        let (reads, n) = op.reads();
        assert!(
            reads[..n].iter().all(|&t| ready[usize::from(t)]),
            "{op:?} reads an unwritten tensor"
        );
        assert!(written.insert(op.writes()), "{op:?} writes a tensor twice");
        ready[usize::from(op.writes())] = true;
    }
    assert!(
        matches!(bw.ops[0], Op::MseLossGrad { .. }),
        "the seed comes first"
    );
}
