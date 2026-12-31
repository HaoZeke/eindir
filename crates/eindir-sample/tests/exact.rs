//! Exact targets. Tolerances are several standard errors of a nearly independent sample,
//! written next to each bound.

use eindir_sample::{
    Chain, Constraint, Draw, EnergyCap, EnergySide, Error, Evaluation, GhmcConfig, HmcConfig,
    Integrator, Kernel, MAX_ENERGY_ERROR, Metric, NutsConfig, SamplePlan, Setup, Slot, Tangent,
    Target, Trajectory,
};
use rand::SeedableRng;
use rand::rngs::StdRng;

struct Harmonic {
    dim: usize,
}

impl Target for Harmonic {
    fn dim(&self) -> usize {
        self.dim
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        let mut energy = 0.0;
        for (position, slope) in q.iter().zip(gradient.iter_mut()) {
            energy += 0.5 * position * position;
            *slope = *position;
        }
        Ok(Evaluation::Energy(energy))
    }
}

/// `U = 0.5 q^T P q` with a 2 by 2 precision. Equilibrium covariance is `P^{-1}` at `kT = 1`.
struct Correlated;

impl Target for Correlated {
    fn dim(&self) -> usize {
        2
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        // rho = 0.8, P = 1/(1-rho^2) * [[1, -rho], [-rho, 1]]
        let scale = 1.0 / (1.0 - 0.8 * 0.8);
        let p01 = -0.8 * scale;
        gradient[0] = scale * q[0] + p01 * q[1];
        gradient[1] = p01 * q[0] + scale * q[1];
        let energy = 0.5 * (q[0] * gradient[0] + q[1] * gradient[1]);
        Ok(Evaluation::Energy(energy))
    }
}

struct Half {
    dim: usize,
}

impl Target for Half {
    fn dim(&self) -> usize {
        self.dim
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        if q[0] < 0.0 {
            return Ok(Evaluation::Outside);
        }
        let mut energy = 0.0;
        for (position, slope) in q.iter().zip(gradient.iter_mut()) {
            energy += 0.5 * position * position;
            *slope = *position;
        }
        Ok(Evaluation::Energy(energy))
    }
}

struct Spike;

impl Target for Spike {
    fn dim(&self) -> usize {
        1
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        gradient[0] = 0.0;
        if q[0] == 0.0 {
            Ok(Evaluation::Energy(0.0))
        } else {
            Ok(Evaluation::Energy(100.0))
        }
    }
}

struct Stop;

impl Target for Stop {
    fn dim(&self) -> usize {
        1
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        gradient[0] = q[0];
        if q[0] == 0.0 {
            Ok(Evaluation::Energy(0.0))
        } else {
            Err(Error::Invalid("the target stopped the run"))
        }
    }
}

fn chain(dim: usize, kt: f64, seed: u64) -> (Harmonic, Chain, StdRng) {
    let mut target = Harmonic { dim };
    let mut rng = StdRng::seed_from_u64(seed);
    let chain = Chain::from_target(&mut target, &vec![0.0; dim], kt, &mut rng).unwrap();
    (target, chain, rng)
}

fn moments(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let second = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    (mean, second)
}

#[test]
fn a_standard_normal_at_two_kt_has_that_variance() {
    // One chain, 800 kept draws. HMC on this target has an integrated
    // autocorrelation near 1, so the standard error of a variance is about
    // sqrt(2/800) * (kT)^2 ≈ 0.14. The bound is four of those.
    let (target, chain, rng) = chain(2, 2.0, 11);
    let mut slots = vec![Slot::new(target, chain, rng)];
    let plan = SamplePlan::new(Kernel::Hmc(HmcConfig::new(1.0, 8).unwrap()))
        .with_warmup_gradients(150)
        .with_draws(800)
        .with_search(true);
    let sample = eindir_sample::sample(&mut slots, &plan, |_| false).unwrap();
    assert_eq!(sample.divergences, 0);
    for coord in 0..2 {
        let column: Vec<f64> = (0..sample.kept)
            .map(|t| sample.draws[t * 2 + coord])
            .collect();
        let (mean, variance) = moments(&column);
        assert!(mean.abs() < 0.35, "mean {mean}");
        assert!((variance - 2.0).abs() < 0.6, "variance {variance}");
    }
}

#[test]
fn jittered_hmc_and_nuts_match_a_correlated_gaussian() {
    // 600 draws. Sampling variance of a correlation 0.8 is about
    // (1-0.64)/sqrt(600) ≈ 0.015 when the draws are independent. The bound
    // allows an autocorrelation of 10.
    for kernel in [
        Kernel::Hmc(HmcConfig::new(0.5, 10).unwrap().with_jitter(true)),
        Kernel::Nuts(NutsConfig::new(0.5, 6).unwrap()),
    ] {
        let mut target = Correlated;
        let mut rng = StdRng::seed_from_u64(3);
        let chain = Chain::from_target(&mut target, &[0.0, 0.0], 1.0, &mut rng).unwrap();
        let mut slots = vec![Slot::new(target, chain, rng)];
        // Warmup is a gradient budget. These trajectories spend several
        // evaluations, so the budget covers about a hundred transitions.
        let plan = SamplePlan::new(kernel)
            .with_warmup_gradients(2_000)
            .with_draws(600);
        let sample = eindir_sample::sample(&mut slots, &plan, |_| false).unwrap();
        assert_eq!(sample.divergences, 0, "depth sample {:?}", sample.step);
        let mut q0 = Vec::new();
        let mut q1 = Vec::new();
        for t in 0..sample.kept {
            q0.push(sample.draws[t * 2]);
            q1.push(sample.draws[t * 2 + 1]);
        }
        let (m0, v0) = moments(&q0);
        let (m1, v1) = moments(&q1);
        let cov = q0
            .iter()
            .zip(&q1)
            .map(|(a, b)| (a - m0) * (b - m1))
            .sum::<f64>()
            / (q0.len() - 1) as f64;
        let corr = cov / (v0 * v1).sqrt();
        assert!(v0 > 0.5 && v0 < 1.6, "variance {v0}");
        assert!(v1 > 0.5 && v1 < 1.6, "variance {v1}");
        assert!((corr - 0.8).abs() < 0.2, "correlation {corr}");
    }
}

#[test]
fn nuts_reports_a_mean_acceptance_and_uses_one_gradient_per_leaf() {
    let (target, chain, rng) = chain(1, 1.0, 9);
    let metric = Metric::identity(1).unwrap();
    let tangent = Tangent::free(1).unwrap();
    let config = NutsConfig::new(0.4, 5).unwrap();
    let mut slot = Slot::new(target, chain, rng);
    let drawing = slot
        .chain
        .nuts(
            &mut slot.target,
            &Setup {
                metric: &metric,
                constraint: None,
                tangent: &tangent,
            },
            &config,
            0.4,
            &mut slot.rng,
        )
        .unwrap();
    assert_eq!(drawing.evaluations, drawing.leaves);
    assert!(drawing.leaves > 0);
    assert!(drawing.depth > 0);
    assert!((0.0..=1.0).contains(&drawing.accept_stat));
    assert!(!drawing.divergence);
}

#[test]
fn a_half_space_stays_positive_and_counts_the_wall() {
    // Half-normal mean is sqrt(2/pi) ≈ 0.798. With 700 draws the standard
    // error is about 0.6/sqrt(700) ≈ 0.023. The bound is ten of those, which
    // still fails a chain that ignores the wall.
    let mut target = Half { dim: 1 };
    let mut rng = StdRng::seed_from_u64(5);
    let chain = Chain::from_target(&mut target, &[0.5], 1.0, &mut rng).unwrap();
    let mut slots = vec![Slot::new(target, chain, rng)];
    let plan = SamplePlan::new(Kernel::Hmc(HmcConfig::new(0.7, 6).unwrap()))
        .with_warmup_gradients(100)
        .with_draws(700);
    let mut walls = 0u64;
    let sample = eindir_sample::sample(&mut slots, &plan, |record| {
        if record.boundary {
            walls += 1;
        }
        assert!(!record.divergence);
        false
    })
    .unwrap();
    assert!(walls > 0);
    assert_eq!(sample.divergences, 0);
    assert!(sample.boundaries > 0);
    let (mean, _) = moments(&sample.draws);
    assert!(sample.draws.iter().all(|q| *q >= -1.0e-9));
    assert!(
        (mean - (2.0 / std::f64::consts::PI).sqrt()).abs() < 0.25,
        "mean {mean}"
    );
}

#[test]
fn a_constraint_holds_its_anchor() {
    let constraint = Constraint::axis(2, 0, 0.4).unwrap();
    let (mut target, _origin, mut rng) = chain(2, 1.0, 8);
    let chain = Chain::from_target(&mut target, &[0.4, 0.2], 1.0, &mut rng).unwrap();
    let mut slots = vec![Slot::new(target, chain, rng)];
    let plan = SamplePlan::new(Kernel::Ghmc(GhmcConfig::new(0.3, 2, 0.15).unwrap()))
        .with_warmup_gradients(40)
        .with_draws(80)
        .with_constraint(constraint);
    let sample = eindir_sample::sample(&mut slots, &plan, |_| false).unwrap();
    for t in 0..sample.kept {
        let held = sample.draws[t * 2];
        assert!((held - 0.4).abs() < 1.0e-8, "held coordinate {held}");
    }
}

#[test]
fn ghmc_with_a_full_refresh_matches_hmc_positions() {
    let metric = Metric::identity(1).unwrap();
    let tangent = Tangent::free(1).unwrap();
    let mut left_target = Harmonic { dim: 1 };
    let mut right_target = Harmonic { dim: 1 };
    let mut left_rng = StdRng::seed_from_u64(21);
    let mut right_rng = StdRng::seed_from_u64(21);
    let mut left = Chain::from_target(&mut left_target, &[0.2], 1.5, &mut left_rng).unwrap();
    let mut right = Chain::from_target(&mut right_target, &[0.2], 1.5, &mut right_rng).unwrap();
    let hmc = HmcConfig::new(0.25, 4).unwrap();
    let ghmc = GhmcConfig::new(0.25, 4, 1.0).unwrap();
    for _ in 0..25 {
        left.hmc(
            &mut left_target,
            &Setup {
                metric: &metric,
                constraint: None,
                tangent: &tangent,
            },
            &hmc,
            0.25,
            &mut left_rng,
        )
        .unwrap();
        right
            .ghmc(
                &mut right_target,
                &Setup {
                    metric: &metric,
                    constraint: None,
                    tangent: &tangent,
                },
                &ghmc,
                0.25,
                &mut right_rng,
            )
            .unwrap();
        assert_eq!(left.position(), right.position());
    }
}

#[test]
fn a_rejected_ghmc_step_reverses_the_velocity_and_restores_the_position() {
    let metric = Metric::identity(1).unwrap();
    let tangent = Tangent::free(1).unwrap();
    let mut target = Spike;
    let mut rng = StdRng::seed_from_u64(2);
    let mut chain = Chain::from_target(&mut target, &[0.0], 1.0, &mut rng).unwrap();
    let before = chain.velocity()[0];
    let config = GhmcConfig::new(0.4, 1, 0.0).unwrap();
    let drawing = chain
        .ghmc(
            &mut target,
            &Setup {
                metric: &metric,
                constraint: None,
                tangent: &tangent,
            },
            &config,
            0.4,
            &mut rng,
        )
        .unwrap();
    assert!(!drawing.accepted);
    assert!(!drawing.divergence);
    assert!(!drawing.boundary);
    assert_eq!(chain.position(), &[0.0]);
    assert!((chain.velocity()[0] + before).abs() < 1.0e-12);
}

#[test]
fn an_outside_start_is_an_error_and_a_blown_gradient_stops_the_run() {
    let mut half = Half { dim: 1 };
    let mut rng = StdRng::seed_from_u64(1);
    let started = Chain::from_target(&mut half, &[-0.2], 1.0, &mut rng);
    assert!(matches!(started, Err(Error::StartOutside)));

    let metric = Metric::identity(1).unwrap();
    let tangent = Tangent::free(1).unwrap();
    let mut target = Stop;
    let mut rng = StdRng::seed_from_u64(1);
    let mut chain = Chain::from_target(&mut target, &[0.0], 1.0, &mut rng).unwrap();
    let config = HmcConfig::new(0.2, 1).unwrap();
    let result = chain.hmc(
        &mut target,
        &Setup {
            metric: &metric,
            constraint: None,
            tangent: &tangent,
        },
        &config,
        0.2,
        &mut rng,
    );
    assert!(result.is_err());
}

#[test]
fn the_same_seed_repeats_and_the_thread_count_does_not_matter() {
    fn once(threads: usize) -> Vec<f64> {
        let mut slots = Vec::new();
        for seed in [4u64, 5, 6, 7] {
            let (target, chain, rng) = chain(2, 1.0, seed);
            slots.push(Slot::new(target, chain, rng));
        }
        let plan = SamplePlan::new(Kernel::Hmc(HmcConfig::new(0.4, 5).unwrap()))
            .with_warmup_gradients(12)
            .with_draws(10)
            .with_threads(threads)
            .with_estimator(eindir_sample::EstimatorKind::DiagonalGradient);
        eindir_sample::sample(&mut slots, &plan, |_| false)
            .unwrap()
            .draws
    }
    assert_eq!(once(1), once(1));
    assert_eq!(once(1), once(4));
}

#[test]
fn temperature_rescales_velocity_and_a_diagonal_metric_is_used() {
    let (mut target, mut chain, _rng) = chain(2, 1.0, 6);
    let before = chain.velocity().to_vec();
    chain.set_temperature(4.0).unwrap();
    for (scaled, old) in chain.velocity().iter().zip(&before) {
        assert!((scaled - 2.0 * old).abs() < 1.0e-12);
    }
    let _ = target.dim();
    let metric = Metric::diagonal(&[1.0, 0.25]).unwrap();
    let tangent = Tangent::free(2).unwrap();
    let mut rng = StdRng::seed_from_u64(6);
    let config = HmcConfig::new(0.2, 3).unwrap();
    let drawing = chain
        .hmc(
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
        .unwrap();
    assert_eq!(drawing.evaluations, 3);
    assert!(!drawing.divergence);
}

#[test]
fn q_gaussian_momentum_still_samples_the_position() {
    // q = 1.2 is inside 1 + 2/dim for dim 1. The position marginal is the
    // target, so the variance stays kT. 500 draws, bound 0.5 around 1.
    let mut target = Harmonic { dim: 1 };
    let mut rng = StdRng::seed_from_u64(14);
    let chain = Chain::from_target(&mut target, &[0.0], 1.0, &mut rng).unwrap();
    let mut slots = vec![Slot::new(target, chain, rng)];
    let kernel = Kernel::Hmc(
        HmcConfig::new(0.4, 6)
            .unwrap()
            .with_draw(Draw::q_gaussian(1.2).unwrap()),
    );
    let plan = SamplePlan::new(kernel)
        .with_warmup_gradients(800)
        .with_draws(500);
    let sample = eindir_sample::sample(&mut slots, &plan, |_| false).unwrap();
    let (_mean, variance) = moments(&sample.draws);
    assert!((variance - 1.0).abs() < 0.5, "variance {variance}");
}

#[test]
fn an_absolute_cap_rejects_a_large_decrease() {
    struct Shelf;
    impl Target for Shelf {
        fn dim(&self) -> usize {
            1
        }
        fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
            gradient[0] = 0.0;
            let energy = if q[0].abs() < 1e-12 { 2_000.0 } else { 0.0 };
            Ok(Evaluation::Energy(energy))
        }
    }
    let metric = Metric::identity(1).unwrap();
    let tangent = Tangent::free(1).unwrap();
    let setup = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    let mut rng = StdRng::seed_from_u64(1);
    let mut run = |cap: EnergyCap| {
        let mut target = Shelf;
        let mut chain = Chain::from_state(&[0.0], &[1.0], &[0.0], 2_000.0, 1.0).unwrap();
        chain
            .advance(
                &mut target,
                &setup,
                &Trajectory {
                    integrator: Integrator::Leapfrog,
                    steps: 1,
                    draw: Draw::Gaussian,
                    epsilon: 1.0,
                    energy: cap,
                },
                &mut rng,
            )
            .unwrap()
    };
    let config = GhmcConfig::new(1.0, 15, 0.5).unwrap();
    assert_eq!(config.energy_cap(), EnergyCap::stan());
    let open = run(EnergyCap::stan());
    assert!(open.accepted);
    assert!(!open.divergence);
    assert!(open.energy_error < -MAX_ENERGY_ERROR);
    let held = run(EnergyCap::new(MAX_ENERGY_ERROR, EnergySide::Absolute).unwrap());
    assert!(!held.accepted);
    assert!(held.divergence);
    assert!(held.energy_error < -MAX_ENERGY_ERROR);
}

#[test]
fn warmup_freezes_the_step() {
    let (target, chain, rng) = chain(2, 1.0, 7);
    let mut slots = vec![Slot::new(target, chain, rng)];
    let plan = SamplePlan::new(Kernel::Hmc(HmcConfig::new(0.5, 4).unwrap()))
        .with_warmup_gradients(30)
        .with_draws(0)
        .with_search(true);
    let adapting = eindir_sample::Adapting::new(&mut slots, &plan).unwrap();
    assert!(adapting.gradients() > 0);
    let mut frozen = adapting.freeze().unwrap();
    let eps = frozen.epsilon(0).unwrap();
    assert!(eps.is_finite() && eps > 0.0);
    frozen.step(&mut slots).unwrap();
    assert_eq!(frozen.epsilon(0).unwrap(), eps);
}

#[test]
fn a_non_finite_energy_is_a_divergence_and_not_a_wall() {
    struct Blow;

    impl Target for Blow {
        fn dim(&self) -> usize {
            1
        }
        fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
            gradient[0] = 0.0;
            if q[0] == 0.0 {
                Ok(Evaluation::Energy(0.0))
            } else {
                Ok(Evaluation::Energy(f64::NAN))
            }
        }
    }

    let metric = Metric::identity(1).unwrap();
    let tangent = Tangent::free(1).unwrap();
    let mut target = Blow;
    let mut rng = StdRng::seed_from_u64(1);
    let mut chain = Chain::from_target(&mut target, &[0.0], 1.0, &mut rng).unwrap();
    let config = HmcConfig::new(0.3, 1).unwrap();
    let drawing = chain
        .hmc(
            &mut target,
            &Setup {
                metric: &metric,
                constraint: None,
                tangent: &tangent,
            },
            &config,
            0.3,
            &mut rng,
        )
        .unwrap();
    assert!(drawing.divergence);
    assert!(!drawing.boundary);
    assert!(!drawing.accepted);
    assert_eq!(chain.position(), &[0.0]);
    assert_eq!(drawing.divergent_point.len(), 1);
}

#[test]
fn reload_keeps_the_buffers_and_a_spent_budget_restores_the_point() {
    let metric = Metric::identity(1).unwrap();
    let tangent = Tangent::free(1).unwrap();
    let setup = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    let mut target = Harmonic { dim: 1 };
    let mut rng = StdRng::seed_from_u64(9);
    let mut chain = Chain::from_target(&mut target, &[0.2], 1.0, &mut rng).unwrap();
    let velocity = chain.velocity()[0];
    chain.reload(&mut target, &[0.7], None, None).unwrap();
    assert!((chain.position()[0] - 0.7).abs() < 1e-15);
    assert!((chain.energy() - 0.5 * 0.7 * 0.7).abs() < 1e-12);
    assert!((chain.velocity()[0] - velocity).abs() < 1e-15);
    chain
        .reload(
            &mut target,
            &[0.1],
            Some(&[0.3]),
            Some((0.5 * 0.1 * 0.1, &[0.1])),
        )
        .unwrap();
    struct Budget {
        left: u32,
    }
    impl Target for Budget {
        fn dim(&self) -> usize {
            1
        }
        fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
            if self.left == 0 {
                return Ok(Evaluation::Exhausted);
            }
            self.left -= 1;
            gradient[0] = q[0];
            Ok(Evaluation::Energy(0.5 * q[0] * q[0]))
        }
    }
    let mut budget = Budget { left: 0 };
    let config = HmcConfig::new(0.2, 2).unwrap();
    let drawing = chain
        .hmc(&mut budget, &setup, &config, 0.2, &mut rng)
        .unwrap();
    assert!(drawing.exhausted);
    assert!(!drawing.accepted);
    assert!(!drawing.divergence);
    assert!(!drawing.boundary);
    assert_eq!(chain.position(), &[0.1]);
    assert!((chain.velocity()[0] - 0.3).abs() < 1e-15);
}

#[test]
fn a_spent_budget_does_not_fill_the_sample_with_the_same_point() {
    struct Budget;

    impl Target for Budget {
        fn dim(&self) -> usize {
            1
        }

        fn evaluate(&mut self, _q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
            gradient[0] = 0.0;
            Ok(Evaluation::Exhausted)
        }
    }

    let rng = StdRng::seed_from_u64(3);
    let chain = Chain::from_state(&[0.4], &[0.2], &[0.4], 0.08, 1.0).unwrap();
    let mut slots = vec![Slot::new(Budget, chain, rng)];
    let plan = SamplePlan::new(Kernel::Hmc(HmcConfig::new(0.2, 1).unwrap()))
        .with_search(false)
        .with_warmup_gradients(0)
        .with_draws(8);
    let result = eindir_sample::sample(&mut slots, &plan, |_| false);
    assert!(
        matches!(result, Err(Error::Exhausted)),
        "the driver kept drawing after the budget was spent: {result:?}"
    );
    assert_eq!(slots[0].chain.position(), &[0.4]);
    assert!((slots[0].chain.velocity()[0] - 0.2).abs() < 1e-15);

    let chain = Chain::from_state(&[0.4], &[0.2], &[0.4], 0.08, 1.0).unwrap();
    let rng = StdRng::seed_from_u64(4);
    let mut slots = vec![Slot::new(Budget, chain, rng)];
    let warming = SamplePlan::new(Kernel::Hmc(HmcConfig::new(0.2, 1).unwrap()))
        .with_search(false)
        .with_warmup_gradients(30)
        .with_draws(2);
    let warmed = eindir_sample::sample(&mut slots, &warming, |_| false);
    assert!(
        matches!(warmed, Err(Error::Exhausted)),
        "warmup kept adapting after the budget was spent: {warmed:?}"
    );
    assert_eq!(slots[0].chain.position(), &[0.4]);
    assert!((slots[0].chain.velocity()[0] - 0.2).abs() < 1e-15);
}
