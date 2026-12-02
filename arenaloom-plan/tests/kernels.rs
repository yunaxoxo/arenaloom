//! Kernels (arenaloom/src/kernels.rs): known values, then finite differences.

use arenaloom::kernels::*;

fn close(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

#[test]
#[ignore = "stub: kernels"]
fn matmul_by_hand() {
    // [1 2; 3 4] · [5; 6] = [17; 39]
    let mut out = [0.0; 2];
    matmul(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0], &mut out, 2, 2, 1);
    assert_eq!(out, [17.0, 39.0]);
}

#[test]
#[ignore = "stub: kernels"]
fn elementwise_and_loss_by_hand() {
    let mut out = [0.0; 3];
    relu(&[-1.0, 0.0, 2.0], &mut out);
    assert_eq!(out, [0.0, 0.0, 2.0]);
    let mut biased = [0.0; 4];
    add_bias(&[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0], &mut biased, 2, 2);
    assert_eq!(biased, [11.0, 22.0, 13.0, 24.0]);
    assert_eq!(mse(&[1.0, 3.0], &[0.0, 1.0]), 2.5);
    let mut p = [1.0, 1.0];
    sgd(&mut p, &[0.5, -1.0], 0.1);
    assert_eq!(p, [0.95, 1.1]);
}

/// Central differences of `loss(a) = Σ g ⊙ matmul(a, b)`, compared with matmul_grad_a(g, b).
#[test]
#[ignore = "stub: kernels"]
fn matmul_gradients_match_finite_differences() {
    let (r, k, c) = (3, 4, 2);
    let a: Vec<f32> = (0..r * k).map(|i| (i as f32 * 0.37).sin()).collect();
    let b: Vec<f32> = (0..k * c).map(|i| (i as f32 * 0.91).cos()).collect();
    let g: Vec<f32> = (0..r * c).map(|i| 0.1 * i as f32 - 0.2).collect();
    let loss = |a: &[f32], b: &[f32]| {
        let mut out = vec![0.0; r * c];
        matmul(a, b, &mut out, r, k, c);
        out.iter().zip(&g).map(|(o, g)| o * g).sum::<f32>()
    };
    let mut da = vec![0.0; r * k];
    let mut db = vec![0.0; k * c];
    matmul_grad_a(&g, &b, &mut da, r, k, c);
    matmul_grad_b(&a, &g, &mut db, r, k, c);
    let h = 1e-2;
    for i in 0..a.len() {
        let (mut p, mut m) = (a.clone(), a.clone());
        p[i] += h;
        m[i] -= h;
        assert!(
            close(da[i], (loss(&p, &b) - loss(&m, &b)) / (2.0 * h), 1e-3),
            "da[{i}]"
        );
    }
    for i in 0..b.len() {
        let (mut p, mut m) = (b.clone(), b.clone());
        p[i] += h;
        m[i] -= h;
        assert!(
            close(db[i], (loss(&a, &p) - loss(&a, &m)) / (2.0 * h), 1e-3),
            "db[{i}]"
        );
    }
}

#[test]
#[ignore = "stub: kernels"]
fn loss_bias_and_relu_gradients_match_finite_differences() {
    let pred = [0.3f32, -1.2, 0.8, 2.0];
    let target = [0.0f32, -1.0, 1.0, 1.5];
    let mut d = [0.0; 4];
    mse_grad(&pred, &target, &mut d);
    let h = 1e-3;
    for i in 0..4 {
        let (mut p, mut m) = (pred, pred);
        p[i] += h;
        m[i] -= h;
        assert!(
            close(
                d[i],
                (mse(&p, &target) - mse(&m, &target)) / (2.0 * h),
                1e-2
            ),
            "dpred[{i}]"
        );
    }
    let mut dbias = [0.0; 2];
    bias_grad(&[1.0, 2.0, 3.0, 4.0], &mut dbias, 2, 2);
    assert_eq!(dbias, [4.0, 6.0]);
    let mut dx = [0.0; 3];
    relu_grad(&[-1.0, 0.5, 2.0], &[9.0, 9.0, 9.0], &mut dx);
    assert_eq!(dx, [0.0, 9.0, 9.0]);
}
