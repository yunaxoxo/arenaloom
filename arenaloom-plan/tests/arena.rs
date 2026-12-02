//! Arena views (arenaloom/src/arena.rs).

use arenaloom::arena::Arena;
use arenaloom::{DType, Error, TensorInfo};
use arenaloom_plan::data::aligned_arena;

fn t(offset: usize, rows: usize, cols: usize) -> TensorInfo {
    TensorInfo {
        offset,
        rows,
        cols,
        dtype: DType::F32,
    }
}

#[test]
#[ignore = "stub: arena::Arena"]
fn misaligned_bytes_are_refused() {
    let (mut buf, start) = aligned_arena(64);
    assert!(matches!(
        Arena::new(&mut buf[start + 4..start + 64]),
        Err(Error::MisalignedArena)
    ));
}

#[test]
#[ignore = "stub: arena::Arena"]
fn views_see_the_bytes_and_split3_gives_disjoint_views() {
    let (mut buf, start) = aligned_arena(96);
    let bytes = &mut buf[start..start + 96];
    bytes[0..4].copy_from_slice(&1.5f32.to_le_bytes());
    let mut arena = Arena::new(bytes).unwrap();
    let a = t(0, 1, 4);
    let b = t(32, 1, 4);
    let out = t(64, 1, 4);
    assert_eq!(arena.f32s(&a)[0], 1.5);
    let (ra, rb, wo) = arena.split3(&a, &b, &out);
    wo[0] = ra[0] + rb[0];
    assert_eq!(arena.f32s(&out)[0], 1.5);
    let (ra, rb, _) = arena.split3(&a, &a, &out); // a read twice is fine
    assert_eq!(ra, rb);
}

#[test]
#[ignore = "stub: arena::Arena"]
#[should_panic]
fn split3_refuses_an_output_that_overlaps_an_input() {
    let (mut buf, start) = aligned_arena(64);
    let mut arena = Arena::new(&mut buf[start..start + 64]).unwrap();
    arena.split3(&t(0, 1, 8), &t(32, 1, 4), &t(16, 1, 4));
}
