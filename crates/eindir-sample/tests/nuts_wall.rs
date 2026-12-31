//! NUTS when a wall is a non-finite energy rather than an outside point.
//!
//! A doubling that diverges is dropped. The candidate stays in the tree built
//! before that doubling, and the draws match the analytic moments.

use eindir_sample::{Chain, Evaluation, Metric, NutsConfig, Setup, Tangent, Target};
use rand::SeedableRng;
use rand::rngs::StdRng;

struct HalfLine;

impl Target for HalfLine {
    fn dim(&self) -> usize {
        1
    }

    fn evaluate(
        &mut self,
        q: &[f64],
        gradient: &mut [f64],
    ) -> Result<Evaluation, eindir_sample::Error> {
        if q[0] < 0.0 {
            gradient[0] = 0.0;
            return Ok(Evaluation::Energy(f64::NAN));
        }
        gradient[0] = 1.0;
        Ok(Evaluation::Energy(q[0]))
    }
}

struct Box;

impl Target for Box {
    fn dim(&self) -> usize {
        2
    }

    fn evaluate(
        &mut self,
        q: &[f64],
        gradient: &mut [f64],
    ) -> Result<Evaluation, eindir_sample::Error> {
        if q.iter().any(|qi| qi.abs() > 1.0) {
            gradient.fill(0.0);
            return Ok(Evaluation::Energy(f64::NAN));
        }
        gradient.fill(0.0);
        Ok(Evaluation::Energy(0.0))
    }
}

struct Moment {
    mean: f64,
    se: f64,
    capped: bool,
}

fn moment(values: &[f64]) -> Moment {
    let n = values.len();
    let mean = values.iter().sum::<f64>() / n as f64;
    let var = cov(values, mean, 0);
    if var <= 1.0e-30 {
        return Moment {
            mean,
            se: 0.0,
            capped: false,
        };
    }
    let max_lag = (n / 4).min(4096);
    let mut sum = 0.0;
    let mut lag = 1;
    let mut capped = true;
    while lag < max_lag {
        let pair = cov(values, mean, lag) + cov(values, mean, lag + 1);
        if pair <= 0.0 {
            capped = false;
            break;
        }
        sum += pair;
        lag += 2;
    }
    let tau = (1.0 + 2.0 * sum / var).max(1.0);
    Moment {
        mean,
        se: (var * tau / n as f64).sqrt(),
        capped,
    }
}

fn cov(values: &[f64], mean: f64, lag: usize) -> f64 {
    let n = values.len();
    let mut sum = 0.0;
    for i in 0..(n - lag) {
        sum += (values[i] - mean) * (values[i + lag] - mean);
    }
    sum / n as f64
}

fn require(label: &str, stat: &Moment, truth: f64, scale: f64) {
    let gap = (stat.mean - truth).abs();
    assert!(
        stat.mean.is_finite() && stat.se.is_finite(),
        "{label} non-finite"
    );
    assert!(!stat.capped, "{label} autocorrelation stayed positive");
    assert!(
        gap <= 4.0 * stat.se,
        "{label} estimate {:.5} truth {truth:.5} se {:.5}",
        stat.mean,
        stat.se
    );
    assert!(
        stat.se <= 0.2 * scale.abs().max(1.0e-8),
        "{label} standard error {:.5} is too wide",
        stat.se
    );
}

fn nuts_draws(
    target: &mut dyn Target,
    start: &[f64],
    kt: f64,
    step: f64,
    seed: u64,
) -> (Vec<Vec<f64>>, u32, u32) {
    let metric = Metric::identity(target.dim()).expect("identity");
    let tangent = Tangent::free(target.dim()).expect("tangent");
    let setup = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    let mut rng = StdRng::seed_from_u64(seed);
    let mut chain = Chain::from_target(target, start, kt, &mut rng).expect("start");
    let config = NutsConfig::new(step, 8).expect("nuts");
    let burn = 400;
    let draws = 4_000;
    let mut kept = Vec::with_capacity(draws);
    let mut diverged = 0u32;
    let mut boundary = 0u32;
    for i in 0..(burn + draws) {
        let drawing = chain
            .nuts(target, &setup, &config, step, &mut rng)
            .expect("nuts step");
        diverged += u32::from(drawing.divergence);
        boundary += u32::from(drawing.boundary);
        if i >= burn {
            kept.push(chain.position().to_vec());
        }
    }
    (kept, diverged, boundary)
}

struct Closed {
    calls: u32,
}

impl Target for Closed {
    fn dim(&self) -> usize {
        1
    }

    fn admit(&mut self, _q: &[f64]) -> bool {
        false
    }

    fn evaluate(
        &mut self,
        q: &[f64],
        gradient: &mut [f64],
    ) -> Result<Evaluation, eindir_sample::Error> {
        self.calls += 1;
        gradient[0] = q[0];
        Ok(Evaluation::Energy(0.5 * q[0] * q[0]))
    }
}

#[test]
fn a_refused_leapfrog_does_not_spend_a_gradient() {
    let metric = Metric::identity(1).expect("identity");
    let tangent = Tangent::free(1).expect("tangent");
    let mut target = Closed { calls: 0 };
    let mut rng = StdRng::seed_from_u64(11);
    let mut chain = Chain::from_target(&mut target, &[0.25], 1.0, &mut rng).expect("start");
    let calls_after_start = target.calls;
    let config = NutsConfig::new(0.2, 4).expect("nuts");
    let drawing = chain
        .nuts(
            &mut target,
            &Setup {
                metric: &metric,
                constraint: None,
                tangent: &tangent,
            },
            &config,
            0.2,
            &mut rng,
        )
        .expect("nuts");
    assert!(drawing.boundary, "the refused point was not a boundary");
    assert!(!drawing.divergence);
    assert_eq!(
        target.calls, calls_after_start,
        "admit refused the point and the target was still evaluated"
    );
    assert_eq!(
        drawing.evaluations, 0,
        "a refused leapfrog was charged as a gradient"
    );
    assert_eq!(chain.position(), &[0.25]);
}

#[test]
fn a_non_finite_wall_keeps_half_line_and_box_moments() {
    let kt = 1.5;
    let (half, diverged, boundary) = nuts_draws(&mut HalfLine, &[1.0], kt, 0.2, 0x4E17_5A11);
    assert!(diverged > 0, "the wall never registered as a divergence");
    assert_eq!(boundary, 0, "a non-finite wall was counted as a boundary");
    assert!(
        half.iter().all(|row| row[0].is_finite() && row[0] >= 0.0),
        "half-line left the support"
    );
    let col: Vec<f64> = half.iter().map(|row| row[0]).collect();
    let squares: Vec<f64> = col.iter().map(|v| v * v).collect();
    require("half-line mean", &moment(&col), kt, kt);
    require(
        "half-line second moment",
        &moment(&squares),
        2.0 * kt * kt,
        2.0 * kt * kt,
    );

    let (boxed, diverged, boundary) = nuts_draws(&mut Box, &[0.0, 0.0], 1.0, 0.25, 0xB0C5_4A11);
    assert!(
        diverged > 0,
        "the box wall never registered as a divergence"
    );
    assert_eq!(boundary, 0, "a non-finite wall was counted as a boundary");
    let truth = 1.0_f64 / 3.0;
    for index in 0..2 {
        let col: Vec<f64> = boxed.iter().map(|row| row[index]).collect();
        assert!(
            col.iter().all(|v| v.is_finite() && v.abs() <= 1.0 + 1.0e-9),
            "box left the support"
        );
        let squares: Vec<f64> = col.iter().map(|v| v * v).collect();
        require(
            &format!("box mean {index}"),
            &moment(&col),
            0.0,
            truth.sqrt(),
        );
        require(&format!("box m2 {index}"), &moment(&squares), truth, truth);
    }
}
