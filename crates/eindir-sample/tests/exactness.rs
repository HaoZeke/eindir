//! Moments, supports and rank uniformity for the whitened-velocity kernels.
//!
//! A moment misses when it lies more than four standard errors from the truth.
//! The standard error uses Geyer's initial positive sequence (Statistical
//! Science 7, 1992). Four standard errors is a two-sided normal tail near
//! `6.3e-5`. The standard error must also be at most 5% of the estimand
//! (10% on the funnel). A fifth of the estimand would let an 80% miss through.
//!
//! `EXACTNESS_SEED` selects the base seed. The default is `0xE4AC7517`.
//!
//! From the crate directory:
//!
//! ```text
//! cargo test --test exactness
//! cargo test --test exactness -- --ignored --test-threads=1
//! ```

use eindir_sample::{
    Chain, Constraint, Drawing, Error, Evaluation, GhmcConfig, HmcConfig, Metric, NutsConfig,
    Setup, Tangent, Target,
};
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::StandardNormal;

const SEED: u64 = 0xE4AC_7517;
const ERRORS: f64 = 4.0;
const GAUSS_FRACTION: f64 = 0.05;
const FUNNEL_FRACTION: f64 = 0.10;
/// Chi-squared, 4 degrees of freedom, upper tail `1e-4`.
/// `P(X > x) = exp(-x/2) (1 + x/2)` equals `1e-4` at this `x`.
const CHI2_DF4_P0001: f64 = 23.5127;
const FUNNEL_LATENT: f64 = 9.0;
const BURN: usize = 800;

#[derive(Clone, Copy)]
enum Kernel {
    Hmc,
    Jitter,
    Ghmc,
    GhmcSteps,
    Nuts,
}

const KERNELS: [Kernel; 5] = [
    Kernel::Hmc,
    Kernel::Jitter,
    Kernel::Ghmc,
    Kernel::GhmcSteps,
    Kernel::Nuts,
];

fn kernel_name(kernel: Kernel) -> &'static str {
    match kernel {
        Kernel::Hmc => "hmc",
        Kernel::Jitter => "jitter",
        Kernel::Ghmc => "ghmc",
        Kernel::GhmcSteps => "ghmc4",
        Kernel::Nuts => "nuts",
    }
}

fn base_seed() -> u64 {
    std::env::var("EXACTNESS_SEED")
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(SEED)
}

#[derive(Clone, Copy)]
struct Moment {
    mean: f64,
    se: f64,
    tau: f64,
    capped: bool,
}

fn average(values: &[f64]) -> Moment {
    let n = values.len();
    assert!(n >= 8, "series shorter than 8");
    let mean = values.iter().sum::<f64>() / n as f64;
    let var = cov_at(values, mean, 0);
    assert!(var.is_finite(), "non-finite variance");
    if var <= 1.0e-30 {
        return Moment {
            mean,
            se: 0.0,
            tau: 1.0,
            capped: false,
        };
    }
    let max_lag = (n / 4).min(4096);
    let mut sum = 0.0;
    let mut lag = 1;
    let mut capped = true;
    while lag < max_lag {
        let pair = cov_at(values, mean, lag) + cov_at(values, mean, lag + 1);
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
        tau,
        capped,
    }
}

fn cov_at(values: &[f64], mean: f64, lag: usize) -> f64 {
    let n = values.len();
    let mut sum = 0.0;
    for i in 0..(n - lag) {
        sum += (values[i] - mean) * (values[i + lag] - mean);
    }
    sum / n as f64
}

fn require(label: &str, estimate: f64, truth: f64, stat: &Moment, scale: f64, fraction: f64) {
    let gap = (estimate - truth).abs();
    let scale = scale.abs().max(1.0e-8);
    assert!(
        estimate.is_finite() && stat.se.is_finite(),
        "{label} non-finite estimate {estimate} se {}",
        stat.se
    );
    assert!(
        !stat.capped,
        "{label} autocorrelation still positive at the lag cap, tau {:.2}",
        stat.tau
    );
    if stat.se == 0.0 {
        assert!(
            gap <= 1.0e-8 * scale,
            "{label} gap {gap:.4} with a zero standard error"
        );
        return;
    }
    assert!(
        gap <= ERRORS * stat.se,
        "{label} estimate {estimate:.5} truth {truth:.5} se {:.5} tau {:.2}",
        stat.se,
        stat.tau
    );
    assert!(
        stat.se <= fraction * scale,
        "{label} standard error {:.5} exceeds {fraction} of {scale:.5} (estimate {estimate:.5} truth {truth:.5} tau {:.2})",
        stat.se,
        stat.tau
    );
}

fn column(draws: &[Vec<f64>], index: usize) -> Vec<f64> {
    draws.iter().map(|row| row[index]).collect()
}

struct Ledger {
    draws: Vec<Vec<f64>>,
    numerical: u32,
    boundary: u32,
    evaluations: u64,
    leaves: u64,
}

struct Run {
    kt: f64,
    step: f64,
    steps: usize,
    depth: u32,
    burn: usize,
    draws: usize,
    seed: u64,
}

fn record(ledger: &mut Ledger, drawing: &Drawing, position: &[f64], keep: bool) {
    ledger.numerical += u32::from(drawing.divergence);
    ledger.boundary += u32::from(drawing.boundary);
    ledger.evaluations += u64::from(drawing.evaluations);
    ledger.leaves += u64::from(drawing.leaves);
    if keep {
        ledger.draws.push(position.to_vec());
    }
}

fn drive(
    kernel: Kernel,
    target: &mut dyn Target,
    start: &[f64],
    metric: &Metric,
    constraint: Option<&Constraint>,
    run: &Run,
) -> Ledger {
    let mut rng = StdRng::seed_from_u64(run.seed);
    let mut chain = Chain::from_target(target, start, run.kt, &mut rng).expect("start");
    let tangent = match constraint {
        Some(constraint) => constraint.bind(metric).expect("bind"),
        None => Tangent::free(target.dim()).expect("tangent"),
    };
    let hmc = HmcConfig::new(run.step, run.steps)
        .expect("hmc")
        .with_jitter(matches!(kernel, Kernel::Jitter));
    let ghmc_steps = match kernel {
        Kernel::GhmcSteps => run.steps.max(2),
        _ => 1,
    };
    let ghmc = GhmcConfig::from_friction(run.step, ghmc_steps, 1.4).expect("ghmc");
    let nuts = NutsConfig::new(run.step, run.depth).expect("nuts");
    let mut ledger = Ledger {
        draws: Vec::with_capacity(run.draws),
        numerical: 0,
        boundary: 0,
        evaluations: 0,
        leaves: 0,
    };
    for i in 0..(run.burn + run.draws) {
        let setup = Setup {
            metric,
            constraint,
            tangent: &tangent,
        };
        let drawing = match kernel {
            Kernel::Hmc | Kernel::Jitter => chain
                .hmc(target, &setup, &hmc, run.step, &mut rng)
                .expect("hmc"),
            Kernel::Ghmc | Kernel::GhmcSteps => chain
                .ghmc(target, &setup, &ghmc, run.step, &mut rng)
                .expect("ghmc"),
            Kernel::Nuts => chain
                .nuts(target, &setup, &nuts, run.step, &mut rng)
                .expect("nuts"),
        };
        record(&mut ledger, &drawing, chain.position(), i >= run.burn);
    }
    ledger
}

fn gaussian(ledger: &Ledger, kt: f64, variance: &[f64], label: &str) {
    for (index, &var) in variance.iter().enumerate() {
        let col = column(&ledger.draws, index);
        let mean = average(&col);
        let second = average(&col.iter().map(|value| value * value).collect::<Vec<_>>());
        let truth = kt * var;
        require(
            &format!("{label} mean[{index}]"),
            mean.mean,
            0.0,
            &mean,
            truth.sqrt(),
            GAUSS_FRACTION,
        );
        require(
            &format!("{label} m2[{index}]"),
            second.mean,
            truth,
            &second,
            truth,
            GAUSS_FRACTION,
        );
    }
}

struct Diagonal {
    variance: Vec<f64>,
}

impl Target for Diagonal {
    fn dim(&self) -> usize {
        self.variance.len()
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        let mut energy = 0.0;
        for (slope, (position, variance)) in gradient.iter_mut().zip(q.iter().zip(&self.variance)) {
            *slope = position / variance;
            energy += 0.5 * position * *slope;
        }
        Ok(Evaluation::Energy(energy))
    }
}

struct Correlated {
    rho: f64,
}

impl Target for Correlated {
    fn dim(&self) -> usize {
        2
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        let scale = 1.0 / (1.0 - self.rho * self.rho);
        let off = -self.rho * scale;
        gradient[0] = scale * q[0] + off * q[1];
        gradient[1] = off * q[0] + scale * q[1];
        Ok(Evaluation::Energy(
            0.5 * (q[0] * gradient[0] + q[1] * gradient[1]),
        ))
    }
}

struct HalfLine {
    nonfinite: bool,
}

impl Target for HalfLine {
    fn dim(&self) -> usize {
        1
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        if q[0] < 0.0 {
            if self.nonfinite {
                return Ok(Evaluation::Energy(f64::NAN));
            }
            return Ok(Evaluation::Outside);
        }
        gradient[0] = 1.0;
        Ok(Evaluation::Energy(q[0]))
    }
}

struct Box {
    nonfinite: bool,
}

impl Target for Box {
    fn dim(&self) -> usize {
        2
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        if q.iter().any(|qi| qi.abs() > 1.0) {
            if self.nonfinite {
                return Ok(Evaluation::Energy(f64::NAN));
            }
            return Ok(Evaluation::Outside);
        }
        gradient.fill(0.0);
        Ok(Evaluation::Energy(0.0))
    }
}

struct Plane;

impl Target for Plane {
    fn dim(&self) -> usize {
        3
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        let mut energy = 0.0;
        for (slope, position) in gradient.iter_mut().zip(q) {
            *slope = *position;
            energy += 0.5 * position * position;
        }
        Ok(Evaluation::Energy(energy))
    }
}

struct Posterior {
    mean: f64,
}

impl Target for Posterior {
    fn dim(&self) -> usize {
        1
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        let delta = q[0] - self.mean;
        gradient[0] = 2.0 * delta;
        Ok(Evaluation::Energy(delta * delta))
    }
}

struct Funnel;

impl Target for Funnel {
    fn dim(&self) -> usize {
        2
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        let (latent, observed) = (q[0], q[1]);
        let width = (-latent).exp();
        gradient[0] = latent / FUNNEL_LATENT - 0.5 * observed * observed * width + 0.5;
        gradient[1] = observed * width;
        Ok(Evaluation::Energy(
            0.5 * latent * latent / FUNNEL_LATENT
                + 0.5 * observed * observed * width
                + 0.5 * latent,
        ))
    }
}

fn half_moments(ledger: &Ledger, kt: f64, label: &str) {
    assert!(
        ledger
            .draws
            .iter()
            .all(|row| row[0].is_finite() && row[0] >= 0.0),
        "{label} left the half-line"
    );
    let col = column(&ledger.draws, 0);
    let mean = average(&col);
    let second = average(&col.iter().map(|value| value * value).collect::<Vec<_>>());
    require(
        &format!("{label} mean"),
        mean.mean,
        kt,
        &mean,
        kt,
        GAUSS_FRACTION,
    );
    require(
        &format!("{label} m2"),
        second.mean,
        2.0 * kt * kt,
        &second,
        2.0 * kt * kt,
        GAUSS_FRACTION,
    );
}

fn box_moments(ledger: &Ledger, label: &str) {
    let truth: f64 = 1.0 / 3.0;
    for index in 0..2 {
        let col = column(&ledger.draws, index);
        assert!(
            col.iter()
                .all(|value| value.is_finite() && value.abs() <= 1.0 + 1.0e-9),
            "{label} left the box"
        );
        let mean = average(&col);
        let second = average(&col.iter().map(|value| value * value).collect::<Vec<_>>());
        require(
            &format!("{label} mean {index}"),
            mean.mean,
            0.0,
            &mean,
            truth.sqrt(),
            GAUSS_FRACTION,
        );
        require(
            &format!("{label} m2 {index}"),
            second.mean,
            truth,
            &second,
            truth,
            GAUSS_FRACTION,
        );
    }
}

fn run_for(kernel: Kernel, case_id: u64, kt: f64, step: f64, steps: usize, draws: usize) -> Run {
    Run {
        kt,
        step,
        steps,
        depth: 6,
        burn: BURN,
        draws,
        seed: base_seed()
            .wrapping_add(case_id.wrapping_mul(17))
            .wrapping_add(kernel_tag(kernel).wrapping_mul(1_009)),
    }
}

fn gauss_run(kernel: Kernel, case_id: u64, kt: f64) -> Run {
    let (step, steps, draws) = match kernel {
        Kernel::Ghmc => (0.55, 1, 20_000),
        Kernel::GhmcSteps => (0.31, 4, 12_000),
        Kernel::Nuts => (0.25, 8, 8_000),
        Kernel::Hmc | Kernel::Jitter => (0.23, 11, 14_000),
    };
    run_for(kernel, case_id, kt, step, steps, draws)
}

fn wrong_run(kernel: Kernel) -> Run {
    // Identity metric on variances 0.25 and 4. Not a multiple of either scale.
    let (step, steps, draws) = match kernel {
        Kernel::Ghmc => (0.4, 1, 28_000),
        Kernel::GhmcSteps => (0.25, 4, 16_000),
        Kernel::Nuts => (0.22, 8, 10_000),
        Kernel::Hmc | Kernel::Jitter => (0.18, 14, 16_000),
    };
    run_for(kernel, 4, 1.5, step, steps, draws)
}

fn line_run(kernel: Kernel, case_id: u64, kt: f64) -> Run {
    let (step, steps, draws) = match kernel {
        Kernel::Ghmc => (0.55, 1, 110_000),
        Kernel::GhmcSteps => (0.28, 4, 32_000),
        Kernel::Nuts => (0.3, 8, 64_000),
        Kernel::Hmc | Kernel::Jitter => (0.22, 16, 20_000),
    };
    run_for(kernel, case_id, kt, step, steps, draws)
}

fn box_run(kernel: Kernel, case_id: u64, kt: f64) -> Run {
    let (step, steps, draws) = match kernel {
        Kernel::Ghmc => (0.18, 1, 28_000),
        Kernel::GhmcSteps => (0.1, 4, 14_000),
        Kernel::Nuts => (0.08, 8, 8_000),
        Kernel::Hmc | Kernel::Jitter => (0.05, 10, 12_000),
    };
    run_for(kernel, case_id, kt, step, steps, draws)
}

fn kernel_tag(kernel: Kernel) -> u64 {
    match kernel {
        Kernel::Hmc => 1,
        Kernel::Jitter => 2,
        Kernel::Ghmc => 3,
        Kernel::GhmcSteps => 4,
        Kernel::Nuts => 5,
    }
}

#[test]
fn every_kernel_matches_the_moment_table() {
    for kernel in KERNELS {
        let name = kernel_name(kernel);
        for &kt in &[0.5_f64, 2.0] {
            let variance = vec![1.0, 4.0];
            let scaled: Vec<f64> = variance.iter().map(|value| value * kt).collect();
            let metric = Metric::from_variance(&scaled).expect("metric");
            let mut target = Diagonal {
                variance: variance.clone(),
            };
            let ledger = drive(
                kernel,
                &mut target,
                &[0.0, 0.0],
                &metric,
                None,
                &gauss_run(kernel, 1 + kt.to_bits(), kt),
            );
            gaussian(&ledger, kt, &variance, &format!("{name} diagonal kt={kt}"));
            if matches!(kernel, Kernel::Nuts) && kt == 2.0 {
                assert!(ledger.leaves > 0, "no leaves");
                let per_leaf = ledger.evaluations as f64 / ledger.leaves as f64;
                assert!(per_leaf <= 1.25, "{name} gradients per leaf {per_leaf:.3}");
            }
        }

        let stiff = vec![1.0e-2, 1.0e2];
        let metric = Metric::from_variance(&stiff).expect("stiff metric");
        let mut target = Diagonal {
            variance: stiff.clone(),
        };
        let ledger = drive(
            kernel,
            &mut target,
            &[0.0, 0.0],
            &metric,
            None,
            &gauss_run(kernel, 3, 1.0),
        );
        gaussian(&ledger, 1.0, &stiff, &format!("{name} stiff"));

        // Identity factor on an anisotropic normal. The scales are 0.25 and 4,
        // so the factor matches neither coordinate.
        let wrong_var = vec![0.25, 4.0];
        let metric = Metric::from_variance(&[1.0, 1.0]).expect("wrong metric");
        let mut target = Diagonal {
            variance: wrong_var.clone(),
        };
        let ledger = drive(
            kernel,
            &mut target,
            &[0.0, 0.0],
            &metric,
            None,
            &wrong_run(kernel),
        );
        gaussian(
            &ledger,
            1.5,
            &wrong_var,
            &format!("{name} stiff-wrong-metric"),
        );

        let rho = 0.8;
        let kt = 1.5;
        let metric = Metric::from_covariance(&[kt, rho * kt, rho * kt, kt], 2).expect("cov");
        let mut target = Correlated { rho };
        let ledger = drive(
            kernel,
            &mut target,
            &[0.0, 0.0],
            &metric,
            None,
            &run_for(kernel, 5, kt, 0.5, 6, 16_000),
        );
        gaussian(&ledger, kt, &[1.0, 1.0], &format!("{name} correlated"));
        let products: Vec<f64> = ledger.draws.iter().map(|row| row[0] * row[1]).collect();
        let cov = average(&products);
        require(
            &format!("{name} covariance"),
            cov.mean,
            rho * kt,
            &cov,
            (rho * kt).abs(),
            GAUSS_FRACTION,
        );

        let kt = 1.5;
        let metric = Metric::identity(1).expect("id");
        let mut target = HalfLine { nonfinite: false };
        let ledger = drive(
            kernel,
            &mut target,
            &[1.0],
            &metric,
            None,
            &line_run(kernel, 6, kt),
        );
        half_moments(&ledger, kt, &format!("{name} half"));

        let kt = 2.0;
        let metric = Metric::identity(2).expect("id");
        let mut target = Box { nonfinite: false };
        let ledger = drive(
            kernel,
            &mut target,
            &[0.0, 0.0],
            &metric,
            None,
            &box_run(kernel, 7, kt),
        );
        box_moments(&ledger, &format!("{name} box"));

        let kt = 1.25;
        let metric = Metric::from_variance(&[kt, 2.0 * kt, 4.0 * kt]).expect("plane");
        let normal = 3.0_f64.sqrt().recip();
        let constraint = Constraint::new(3, &[normal, normal, normal], &[0.0]).expect("plane");
        let mut target = Plane;
        let ledger = drive(
            kernel,
            &mut target,
            &[1.0, -0.5, -0.5],
            &metric,
            Some(&constraint),
            &run_for(kernel, 8, kt, 0.22, 10, 36_000),
        );
        let variance = kt * 2.0 / 3.0;
        let cov_truth = -kt / 3.0;
        for index in 0..3 {
            let col = column(&ledger.draws, index);
            let second = average(&col.iter().map(|value| value * value).collect::<Vec<_>>());
            require(
                &format!("{name} plane m2 {index}"),
                second.mean,
                variance,
                &second,
                variance,
                GAUSS_FRACTION,
            );
        }
        let products: Vec<f64> = ledger.draws.iter().map(|row| row[0] * row[1]).collect();
        let cov = average(&products);
        require(
            &format!("{name} plane cov"),
            cov.mean,
            cov_truth,
            &cov,
            cov_truth.abs(),
            GAUSS_FRACTION,
        );
        let residual = ledger
            .draws
            .iter()
            .map(|row| (row[0] + row[1] + row[2]).abs())
            .fold(0.0_f64, f64::max);
        assert!(residual < 1.0e-8, "{name} left the plane by {residual:e}");
    }
}

#[test]
fn nonfinite_wall_matches_the_analytic_law() {
    // The wall is a non-finite energy, not an outside point. On the unfixed
    // no-U-turn kernel the outer doubling still adopts the candidate of a
    // divergent subtree, and these moments move.
    for kernel in KERNELS {
        let name = kernel_name(kernel);
        let kt = 1.5;
        let metric = Metric::identity(1).expect("id");
        let mut target = HalfLine { nonfinite: true };
        let ledger = drive(
            kernel,
            &mut target,
            &[0.8],
            &metric,
            None,
            &line_run(kernel, 11, kt),
        );
        assert!(ledger.numerical > 0, "{name} never saw the non-finite wall");
        assert_eq!(ledger.boundary, 0, "{name} counted the wall as a boundary");
        half_moments(&ledger, kt, &format!("{name} half-nonfinite"));

        let metric = Metric::identity(2).expect("id");
        let mut target = Box { nonfinite: true };
        let ledger = drive(
            kernel,
            &mut target,
            &[0.0, 0.0],
            &metric,
            None,
            &box_run(kernel, 12, 2.0),
        );
        assert!(ledger.numerical > 0, "{name} box never diverged");
        assert_eq!(ledger.boundary, 0, "{name} box wall counted as a boundary");
        box_moments(&ledger, &format!("{name} box-nonfinite"));
    }
}

#[test]
fn rank_uniformity_short() {
    // Talts, Betancourt, Simpson, Vehtari and Gelman, arXiv:1804.06788.
    rank_study(80, 4, 24, false);
}

#[test]
fn a_repeated_seed_matches_across_threads() {
    let once = || -> Vec<f64> {
        let metric = Metric::identity(1).expect("id");
        let mut target = Diagonal {
            variance: vec![1.0],
        };
        let ledger = drive(
            Kernel::Hmc,
            &mut target,
            &[0.3],
            &metric,
            None,
            &Run {
                kt: 1.0,
                step: 0.25,
                steps: 6,
                depth: 4,
                burn: 10,
                draws: 40,
                seed: base_seed() + 51,
            },
        );
        column(&ledger.draws, 0)
    };
    let serial = once();
    let parallel = std::thread::spawn(once).join().expect("thread");
    assert_eq!(serial, parallel);
}

#[test]
fn funnel_quadrature_uses_the_library_cdf() {
    let mass = funnel_mass_near_zero();
    assert!((mass - 0.622).abs() < 5.0e-3, "funnel quadrature {mass:.4}");
}

#[test]
#[ignore = "cargo test --test exactness funnel_long -- --ignored --exact --test-threads=1"]
fn funnel_long() {
    // Scale only the latent coordinate. A unit step is then one standard
    // deviation of v, and the conditional width of x is left alone.
    let metric = Metric::from_variance(&[FUNNEL_LATENT, 1.0]).expect("metric");
    for kernel in [Kernel::Hmc, Kernel::GhmcSteps, Kernel::Nuts] {
        let mut target = Funnel;
        let (step, steps, depth, burn, draws) = match kernel {
            Kernel::Hmc => (0.08, 40, 6, 3_000, 16_000),
            Kernel::GhmcSteps => (0.12, 8, 6, 3_000, 16_000),
            Kernel::Nuts => (0.12, 8, 7, 1_500, 8_000),
            Kernel::Ghmc | Kernel::Jitter => (0.12, 8, 6, 1_500, 8_000),
        };
        let ledger = drive(
            kernel,
            &mut target,
            &[0.0, 0.0],
            &metric,
            None,
            &Run {
                kt: 1.0,
                step,
                steps,
                depth,
                burn,
                draws,
                seed: base_seed() + 60 + kernel_tag(kernel),
            },
        );
        let latent = column(&ledger.draws, 0);
        let mean = average(&latent);
        let second = average(&latent.iter().map(|value| value * value).collect::<Vec<_>>());
        let label = kernel_name(kernel);
        require(
            &format!("{label} funnel mean"),
            mean.mean,
            0.0,
            &mean,
            FUNNEL_LATENT.sqrt(),
            FUNNEL_FRACTION,
        );
        require(
            &format!("{label} funnel variance"),
            second.mean,
            FUNNEL_LATENT,
            &second,
            FUNNEL_LATENT,
            FUNNEL_FRACTION,
        );
        let reference = funnel_mass_near_zero();
        let flags: Vec<f64> = column(&ledger.draws, 1)
            .iter()
            .map(|value| f64::from(value.abs() < 1.0))
            .collect();
        let freq = average(&flags);
        require(
            &format!("{label} funnel mass"),
            freq.mean,
            reference,
            &freq,
            reference.max(0.05),
            FUNNEL_FRACTION,
        );
    }
}

#[test]
#[ignore = "cargo test --test exactness rank_uniformity_long -- --ignored --exact --test-threads=1"]
fn rank_uniformity_long() {
    rank_study(1_000, 4, 32, true);
}

fn rank_study(sims: u32, thin: usize, kept: usize, nuts: bool) {
    let mut rng = StdRng::seed_from_u64(base_seed() + 41 + u64::from(sims));
    let mut counts = [0u32; 5];
    let metric = Metric::from_variance(&[0.5]).expect("metric");
    for sim in 0..sims {
        let theta: f64 = rng.sample(StandardNormal);
        let noise: f64 = rng.sample(StandardNormal);
        let mean = 0.5 * (theta + noise);
        let mut target = Posterior { mean };
        let kernel = if nuts { Kernel::Nuts } else { Kernel::Hmc };
        let raw = drive(
            kernel,
            &mut target,
            &[mean],
            &metric,
            None,
            &Run {
                kt: 1.0,
                step: 0.3,
                steps: 6,
                depth: 5,
                burn: 40,
                draws: kept * thin,
                seed: base_seed() + 8_000 + u64::from(sim),
            },
        );
        let thinned: Vec<f64> = raw
            .draws
            .iter()
            .enumerate()
            .filter(|(index, _)| index % thin == thin - 1)
            .map(|(_, row)| row[0])
            .collect();
        assert_eq!(thinned.len(), kept);
        let rank = thinned.iter().filter(|value| **value < theta).count();
        counts[rank * counts.len() / (kept + 1)] += 1;
    }
    let chi2 = chi_square(&counts);
    assert!(
        chi2 <= CHI2_DF4_P0001,
        "rank chi-squared {chi2:.3} above {CHI2_DF4_P0001}, bins {counts:?}"
    );
}

fn funnel_mass_near_zero() -> f64 {
    let density = |latent: f64| {
        let phi = (-0.5 * latent * latent / FUNNEL_LATENT).exp()
            / (FUNNEL_LATENT.sqrt() * (2.0 * std::f64::consts::PI).sqrt());
        let sigma = (0.5 * latent).exp();
        let z = 1.0 / sigma;
        phi * (rgsafemath_core::normal_cdf_certified(z) - rgsafemath_core::normal_cdf_certified(-z))
    };
    simpson(density, -30.0, 30.0, 4_000)
}

fn simpson<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, panels: usize) -> f64 {
    let panels = panels.max(2).next_multiple_of(2);
    let h = (b - a) / panels as f64;
    let mut acc = f(a) + f(b);
    for i in 1..panels {
        let weight = if i % 2 == 0 { 2.0 } else { 4.0 };
        acc += weight * f(a + i as f64 * h);
    }
    acc * h / 3.0
}

fn chi_square(counts: &[u32]) -> f64 {
    let total: u32 = counts.iter().sum();
    let expected = f64::from(total) / counts.len() as f64;
    counts
        .iter()
        .map(|count| {
            let delta = f64::from(*count) - expected;
            delta * delta / expected
        })
        .sum()
}
