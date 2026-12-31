//! Reference values from `scripts/reference_values.py` (mpmath, 340 decimal places).

use eindir_sample::transform::{ConstraintMap, TruncatedNormal};

fn number(token: &str) -> f64 {
    token.parse().expect("reference number")
}

fn endpoint(token: &str) -> Option<f64> {
    if token == "none" {
        None
    } else {
        Some(number(token))
    }
}

/// Relative `1e-10`, down to about `1e-300`. A true zero crossing may instead
/// be judged against `cancel`, the size of the terms being subtracted.
fn acceptable(got: f64, reference: f64, cancel: f64) -> bool {
    if !reference.is_finite() {
        return got.is_infinite() && got.signum() == reference.signum();
    }
    if reference == 0.0 {
        let bound = if cancel > 0.0 {
            1.0e-10 * cancel
        } else {
            1.0e-14
        };
        return got.abs() <= bound;
    }
    if reference.abs() < 1.0e-308 {
        return got.abs() <= 1.0e-308;
    }
    if !got.is_finite() {
        return reference.abs() > 1.0e300;
    }
    let scale = reference.abs().max(cancel);
    (got - reference).abs() <= 1.0e-10 * scale
}

fn relative_gap(got: f64, reference: f64) -> f64 {
    if !reference.is_finite() || !got.is_finite() || reference == 0.0 {
        return 0.0;
    }
    (got - reference).abs() / reference.abs()
}

#[test]
fn bounds_match_mpmath() {
    let mut worst = 0.0_f64;
    let mut checked = 0_u32;
    for line in include_str!("fixtures/transforms.txt").lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.first() != Some(&"B") {
            continue;
        }
        let z = number(fields[2]);
        let lower = endpoint(fields[3]);
        let upper = endpoint(fields[4]);
        let map = match fields[1] {
            "lower" => ConstraintMap::lower(lower.expect("lower bound")),
            "upper" => ConstraintMap::upper(upper.expect("upper bound")),
            "interval" => ConstraintMap::interval(lower.expect("lower"), upper.expect("upper")),
            other => panic!("unknown bound kind {other}"),
        }
        .expect("bound");
        let image = map.forward(z).expect("forward");
        for (got, reference) in [
            (image.value, number(fields[5])),
            (image.log_abs_det, number(fields[6])),
            (image.log_abs_det_derivative, number(fields[7])),
        ] {
            worst = worst.max(relative_gap(got, reference));
            checked += 1;
            assert!(
                acceptable(got, reference, 0.0),
                "bound got {got:e} reference {reference:e} on {line}"
            );
        }
        if let Ok(recovered) = map.inverse(image.value) {
            let gap = (recovered - z).abs();
            assert!(gap <= 1.0e-8, "inverse gap {gap:e} on {line}");
        }
    }
    assert!(checked > 0, "no bound rows");
    assert!(worst <= 1.0e-10, "worst bound gap {worst:e}");
}

#[test]
fn truncated_normal_matches_mpmath() {
    let mut worst = 0.0_f64;
    let mut checked = 0_u32;
    for line in include_str!("fixtures/transforms.txt").lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.first() != Some(&"T") {
            continue;
        }
        let z = number(fields[1]);
        let center = number(fields[2]);
        let scale = number(fields[3]);
        let lower = endpoint(fields[4]);
        let upper = endpoint(fields[5]);
        let map = TruncatedNormal::new(center, scale)
            .and_then(|map| map.with_lower(lower))
            .and_then(|map| map.with_upper(upper))
            .expect("truncated normal");
        let image = map
            .forward(z)
            .unwrap_or_else(|err| panic!("{err} on {line}"));
        let got = [
            image.value,
            image.log_abs_det,
            image.d_value_d_latent,
            image.d_value_d_center,
            image.d_value_d_scale,
            image.d_log_abs_det_d_latent,
            image.d_log_abs_det_d_center,
            image.d_log_abs_det_d_scale,
        ];
        let cancel = [
            number(fields[18]),
            number(fields[19]),
            0.0,
            number(fields[14]),
            number(fields[15]),
            if z.abs() < 1.0e-3 {
                number(fields[16])
            } else {
                number(fields[20])
            },
            number(fields[16]),
            number(fields[17]),
        ];
        for (got, (reference, scale)) in got
            .iter()
            .zip(fields[6..14].iter().map(|token| number(token)).zip(cancel))
        {
            assert!(
                acceptable(*got, reference, scale),
                "got {got:e} reference {reference:e} cancel {scale:e} on {line}"
            );
            if reference.abs() >= 1.0e-300 && scale <= reference.abs() {
                worst = worst.max(relative_gap(*got, reference));
            }
            checked += 1;
        }
        if let Some(lower) = lower {
            assert!(image.value >= lower, "{}", image.value);
        }
        if let Some(upper) = upper {
            assert!(image.value <= upper, "{}", image.value);
        }
    }
    assert!(checked > 40, "too few truncated rows");
    assert!(worst <= 1.0e-10, "derivative gap {worst:e}");
}

#[test]
fn pushforward_matches_known_moments() {
    use rand::SeedableRng;
    use rand_distr::{Distribution, StandardNormal};
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    let draws = 200_000_usize;
    let mut sample = Vec::with_capacity(draws);
    for _ in 0..draws {
        sample.push(StandardNormal.sample(&mut rng));
    }

    let lognormal = ConstraintMap::lower(0.0).expect("lower");
    let pushed: Vec<f64> = sample
        .iter()
        .map(|z| lognormal.forward(*z).expect("forward").value)
        .collect();
    let mean = pushed.iter().sum::<f64>() / draws as f64;
    // E[exp(Z)] = exp(1/2) for Z standard normal.
    let expected = (0.5_f64).exp();
    let variance = pushed.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / (draws as f64 - 1.0);
    let standard_error = (variance / draws as f64).sqrt();
    assert!(
        (mean - expected).abs() < 6.0 * standard_error,
        "lognormal mean {mean} expected {expected} se {standard_error}"
    );

    let window = TruncatedNormal::interval(0.0, 1.0, -1.0, 1.0).expect("window");
    let pushed: Vec<f64> = sample
        .iter()
        .map(|z| window.forward(*z).expect("forward").value)
        .collect();
    let mean = pushed.iter().sum::<f64>() / draws as f64;
    // Standard normal truncated to (-1, 1) is symmetric, so the mean is 0.
    let variance = pushed.iter().map(|y| y * y).sum::<f64>() / (draws as f64 - 1.0);
    let standard_error = (variance / draws as f64).sqrt();
    assert!(
        mean.abs() < 6.0 * standard_error,
        "truncated mean {mean} se {standard_error}"
    );
    // Var(Y) = 1 - 2 phi(1) / (2 Phi(1) - 1).
    let density = (-0.5_f64).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let mass = 2.0 * rgsafemath_core::normal_cdf_certified(1.0) - 1.0;
    let expected_variance = 1.0 - 2.0 * density / mass;
    assert!(
        (variance - expected_variance).abs() < 0.01,
        "variance {variance} expected {expected_variance}"
    );
}
