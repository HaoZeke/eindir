//! Truncated-normal derivatives against a fresh mpmath grid.
//!
//! The grid is `tests/fixtures/transform_grid.txt`, generated at 40 decimal
//! places by `tests/fixtures/transform_grid.py`. Latents run from -40 to 40
//! and truncations from -30 to 30, including bounds that cross zero.
//! Bound derivatives are not fields of the image, so those columns are
//! checked by a Richardson difference of the public constructors.
//! Latents inside [-8, 8] use the same 1e-10 bar. Farther out, the latent
//! is saturated and the difference is held to 1e-8.

use eindir_sample::transform::TruncatedNormal;

const BAR: f64 = 1.0e-10;

struct Row {
    latent: f64,
    center: f64,
    scale: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    value: f64,
    log_abs_det: f64,
    d_value_d_latent: f64,
    d_log_abs_det_d_latent: f64,
    d_value_d_center: f64,
    d_log_abs_det_d_center: f64,
    d_value_d_scale: f64,
    d_log_abs_det_d_scale: f64,
    d_value_d_lower: Option<f64>,
    d_log_abs_det_d_lower: Option<f64>,
    d_value_d_upper: Option<f64>,
    d_log_abs_det_d_upper: Option<f64>,
}

fn number(token: &str) -> f64 {
    token.parse().expect("number")
}

fn maybe(token: &str) -> Option<f64> {
    if token == "none" || token == "nan" {
        None
    } else {
        Some(number(token))
    }
}

fn rows() -> Vec<Row> {
    let mut out = Vec::new();
    for line in include_str!("fixtures/transform_grid.txt").lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let t: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(t.len(), 18, "columns");
        out.push(Row {
            latent: number(t[1]),
            center: number(t[2]),
            scale: number(t[3]),
            lower: maybe(t[4]),
            upper: maybe(t[5]),
            value: number(t[6]),
            log_abs_det: number(t[7]),
            d_value_d_latent: number(t[8]),
            d_log_abs_det_d_latent: number(t[9]),
            d_value_d_center: number(t[10]),
            d_log_abs_det_d_center: number(t[11]),
            d_value_d_scale: number(t[12]),
            d_log_abs_det_d_scale: number(t[13]),
            d_value_d_lower: maybe(t[14]),
            d_log_abs_det_d_lower: maybe(t[15]),
            d_value_d_upper: maybe(t[16]),
            d_log_abs_det_d_upper: maybe(t[17]),
        });
    }
    out
}

fn gap(got: f64, truth: f64) -> f64 {
    let scale = truth.abs().max(1.0);
    (got - truth).abs() / scale
}

fn note(worst: &mut (f64, String), err: f64, label: String) {
    if err > worst.0 {
        *worst = (err, label);
    }
}

fn map_at(
    center: f64,
    scale: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    latent: f64,
) -> (f64, f64) {
    let map = TruncatedNormal::new(center, scale)
        .expect("map")
        .with_lower(lower)
        .expect("lower")
        .with_upper(upper)
        .expect("upper");
    let image = map.forward(latent).expect("forward");
    (image.value, image.log_abs_det)
}

fn central(at: f64, step: f64, mut f: impl FnMut(f64) -> f64) -> f64 {
    (f(at + step) - f(at - step)) / (2.0 * step)
}

fn richardson(at: f64, mut f: impl FnMut(f64) -> f64) -> f64 {
    let coarse = central(at, 1.0e-4, &mut f);
    let fine = central(at, 5.0e-5, &mut f);
    (4.0 * fine - coarse) / 3.0
}

#[test]
fn the_grid_matches_mpmath_including_bound_derivatives() {
    let rows = rows();
    assert!(rows.len() >= 300, "grid has {} rows", rows.len());
    let mut exposed = (0.0, String::new());
    let mut bounds = (0.0, String::new());
    let mut bound_tails = (0.0, String::new());
    for (index, row) in rows.iter().enumerate() {
        let map = TruncatedNormal::new(row.center, row.scale)
            .expect("map")
            .with_lower(row.lower)
            .expect("lower")
            .with_upper(row.upper)
            .expect("upper");
        let image = map.forward(row.latent).expect("forward");
        let where_ = format!(
            "row {index} z={} center={} scale={} lower={:?} upper={:?}",
            row.latent, row.center, row.scale, row.lower, row.upper
        );
        note(
            &mut exposed,
            gap(image.value, row.value),
            format!("value {where_}"),
        );
        note(
            &mut exposed,
            gap(image.log_abs_det, row.log_abs_det),
            format!("log_abs_det {where_}"),
        );
        note(
            &mut exposed,
            gap(image.d_value_d_latent, row.d_value_d_latent),
            format!("d_value_d_latent {where_}"),
        );
        note(
            &mut exposed,
            gap(image.d_log_abs_det_d_latent, row.d_log_abs_det_d_latent),
            format!("d_log_abs_det_d_latent {where_}"),
        );
        note(
            &mut exposed,
            gap(image.d_value_d_center, row.d_value_d_center),
            format!("d_value_d_center {where_}"),
        );
        note(
            &mut exposed,
            gap(image.d_log_abs_det_d_center, row.d_log_abs_det_d_center),
            format!("d_log_abs_det_d_center {where_}"),
        );
        note(
            &mut exposed,
            gap(image.d_value_d_scale, row.d_value_d_scale),
            format!("d_value_d_scale {where_}"),
        );
        note(
            &mut exposed,
            gap(image.d_log_abs_det_d_scale, row.d_log_abs_det_d_scale),
            format!("d_log_abs_det_d_scale {where_}"),
        );
        if let (Some(lower), Some(truth_v), Some(truth_l)) =
            (row.lower, row.d_value_d_lower, row.d_log_abs_det_d_lower)
            && truth_v.abs() < 1.0e3
            && truth_l.abs() < 1.0e3
        {
            let upper = row.upper;
            let center = row.center;
            let scale = row.scale;
            let latent = row.latent;
            let got_v = richardson(lower, |lo| map_at(center, scale, Some(lo), upper, latent).0);
            let got_l = richardson(lower, |lo| map_at(center, scale, Some(lo), upper, latent).1);
            let sink = if row.latent.abs() <= 8.0 {
                &mut bounds
            } else {
                &mut bound_tails
            };
            note(
                sink,
                gap(got_v, truth_v),
                format!("d_value_d_lower {where_}"),
            );
            note(
                sink,
                gap(got_l, truth_l),
                format!("d_log_abs_det_d_lower {where_}"),
            );
        }
        if let (Some(upper), Some(truth_v), Some(truth_l)) =
            (row.upper, row.d_value_d_upper, row.d_log_abs_det_d_upper)
            && truth_v.abs() < 1.0e3
            && truth_l.abs() < 1.0e3
        {
            let lower = row.lower;
            let center = row.center;
            let scale = row.scale;
            let latent = row.latent;
            let got_v = richardson(upper, |hi| map_at(center, scale, lower, Some(hi), latent).0);
            let got_l = richardson(upper, |hi| map_at(center, scale, lower, Some(hi), latent).1);
            let sink = if row.latent.abs() <= 8.0 {
                &mut bounds
            } else {
                &mut bound_tails
            };
            note(
                sink,
                gap(got_v, truth_v),
                format!("d_value_d_upper {where_}"),
            );
            note(
                sink,
                gap(got_l, truth_l),
                format!("d_log_abs_det_d_upper {where_}"),
            );
        }
    }
    assert!(
        exposed.0 <= BAR,
        "exposed relative {} at {}",
        exposed.0,
        exposed.1
    );
    assert!(
        bounds.0 <= BAR,
        "bound relative {} at {}",
        bounds.0,
        bounds.1
    );
    assert!(
        bound_tails.0 <= 1.0e-8,
        "bound tail relative {} at {}",
        bound_tails.0,
        bound_tails.1
    );
}
