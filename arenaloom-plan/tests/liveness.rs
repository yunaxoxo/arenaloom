//! Liveness (src/liveness.rs).

use arenaloom::Op;
use arenaloom_plan::liveness::{Interval, intervals};

#[test]
#[ignore = "stub: liveness::intervals"]
fn birth_at_the_write_death_at_the_last_read() {
    // tensors: 0 x (persistent), 1 w (persistent), 2 z, 3 h, 4 unused
    let program = [
        Op::MatMul { a: 0, b: 1, out: 2 },
        Op::Relu { x: 2, out: 3 },
        Op::MatMul { a: 3, b: 1, out: 4 },
    ];
    let iv = intervals(5, &program, &[true, true, false, false, false]);
    assert_eq!(iv[0], None);
    assert_eq!(iv[2], Some(Interval { birth: 0, death: 1 }));
    assert_eq!(iv[3], Some(Interval { birth: 1, death: 2 }));
    assert_eq!(
        iv[4],
        Some(Interval { birth: 2, death: 2 }),
        "written, never read: dies at birth"
    );
}

#[test]
#[ignore = "stub: liveness::intervals"]
#[should_panic(expected = "2")]
fn a_read_before_the_write_is_a_planner_bug() {
    let program = [Op::Relu { x: 2, out: 3 }, Op::Relu { x: 0, out: 2 }];
    intervals(4, &program, &[true, false, false, false]);
}
