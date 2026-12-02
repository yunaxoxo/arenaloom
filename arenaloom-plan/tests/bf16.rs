//! bfloat16 (arenaloom/src/bf16.rs).

use arenaloom::bf16::{from_f32, to_f32};

#[test]
#[ignore = "stub: bf16"]
fn exact_values_round_trip() {
    for x in [
        0.0f32,
        -0.0,
        1.0,
        -2.0,
        0.5,
        65_536.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert_eq!(to_f32(from_f32(x)).to_bits(), x.to_bits(), "{x}");
    }
    assert!(to_f32(from_f32(f32::NAN)).is_nan());
}

#[test]
#[ignore = "stub: bf16"]
fn rounds_to_nearest_ties_to_even() {
    // 1 + 2^-8 is exactly halfway between bf16 neighbours 1.0 and 1 + 2^-7: ties go to even (1.0).
    assert_eq!(to_f32(from_f32(1.0 + 2f32.powi(-8))), 1.0);
    // 1 + 3·2^-8 is halfway between 1 + 2^-7 and 1 + 2^-6: ties go to even (1 + 2^-6).
    assert_eq!(
        to_f32(from_f32(1.0 + 3.0 * 2f32.powi(-8))),
        1.0 + 2f32.powi(-6)
    );
    // just above halfway rounds up
    assert_eq!(
        to_f32(from_f32(1.0 + 2f32.powi(-8) + 2f32.powi(-20))),
        1.0 + 2f32.powi(-7)
    );
}
