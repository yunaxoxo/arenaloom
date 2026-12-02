//! Packing (src/pack.rs).

use arenaloom_plan::liveness::Interval;
use arenaloom_plan::pack::{best_fit, bump, peak_live_bytes};

fn iv(birth: usize, death: usize) -> Option<Interval> {
    Some(Interval { birth, death })
}

#[test]
fn bump_gives_every_scratch_tensor_its_own_aligned_bytes() {
    let p = bump(&[10, 32, 7, 64], &[iv(0, 1), None, iv(1, 2), iv(3, 4)], 16);
    assert_eq!(p.offsets, vec![0, 0, 16, 32]);
    assert_eq!(p.bytes, 96);
}

fn assert_valid(sizes: &[usize], intervals: &[Option<Interval>], offsets: &[usize], align: usize) {
    for (i, a) in intervals.iter().enumerate() {
        let Some(a) = a else { continue };
        assert_eq!(offsets[i] % align, 0, "tensor {i} misaligned");
        for (j, b) in intervals.iter().enumerate().skip(i + 1) {
            let Some(b) = b else { continue };
            let bytes_overlap =
                offsets[i] < offsets[j] + sizes[j] && offsets[j] < offsets[i] + sizes[i];
            assert!(
                !(a.overlaps(b) && bytes_overlap),
                "tensors {i} and {j} collide"
            );
        }
    }
}

#[test]
#[ignore = "stub: pack::best_fit"]
fn best_fit_reuses_dead_bytes() {
    // a chain: each tensor dies when the next is born
    let sizes = [64, 64, 64, 64];
    let ivs = [iv(0, 1), iv(1, 2), iv(2, 3), iv(3, 4)];
    let p = best_fit(&sizes, &ivs, 16);
    assert_valid(&sizes, &ivs, &p.offsets, 16);
    assert_eq!(p.bytes, 128);
    assert_eq!(peak_live_bytes(&sizes, &ivs), 128);
}

#[test]
#[ignore = "stub: pack::best_fit"]
fn best_fit_is_valid_and_never_worse_than_bump_on_generated_cases() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = |m: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % m as u64) as usize
    };
    for _ in 0..200 {
        let n = 1 + next(24);
        let sizes: Vec<usize> = (0..n).map(|_| 4 * (1 + next(64))).collect();
        let ivs: Vec<Option<Interval>> = (0..n)
            .map(|_| {
                let b = next(30);
                (next(5) > 0).then(|| Interval {
                    birth: b,
                    death: b + next(10),
                })
            })
            .collect();
        let p = best_fit(&sizes, &ivs, 16);
        assert_valid(&sizes, &ivs, &p.offsets, 16);
        assert!(p.bytes <= bump(&sizes, &ivs, 16).bytes);
        assert!(p.bytes >= peak_live_bytes(&sizes, &ivs));
    }
}
