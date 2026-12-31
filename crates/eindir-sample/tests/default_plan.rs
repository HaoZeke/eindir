//! The default plan is the no-U-turn sampler with Stan's windowed warmup.
//!
//! Hoffman and Gelman, JMLR 15 (2014) 1593-1623. The Stan reference manual,
//! "Warmup" and "Automatic parameter tuning".

use eindir_sample::{
    Adapting, Chain, Error, Evaluation, GhmcConfig, Kernel, SamplePlan, Slot, Target, WindowShape,
    sample,
};
use rand::SeedableRng;
use rand::rngs::StdRng;

struct Gaussian {
    /// Precision matrix, row major, 2 by 2.
    precision: [f64; 4],
}

impl Target for Gaussian {
    fn dim(&self) -> usize {
        2
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        let p = &self.precision;
        gradient[0] = p[0] * q[0] + p[1] * q[1];
        gradient[1] = p[2] * q[0] + p[3] * q[1];
        let energy = 0.5 * (q[0] * gradient[0] + q[1] * gradient[1]);
        Ok(Evaluation::Energy(energy))
    }
}

fn pair(precision: [f64; 4], kt: f64, seed: u64) -> Vec<Slot<Gaussian, StdRng>> {
    let mut out = Vec::new();
    for offset in 0..2 {
        let mut target = Gaussian { precision };
        let mut rng = StdRng::seed_from_u64(seed + offset);
        let chain = Chain::from_target(&mut target, &[0.2, -0.3], kt, &mut rng).unwrap();
        out.push(Slot::new(target, chain, rng));
    }
    out
}

fn one(precision: [f64; 4], kt: f64, seed: u64) -> Vec<Slot<Gaussian, StdRng>> {
    let mut target = Gaussian { precision };
    let mut rng = StdRng::seed_from_u64(seed);
    let chain = Chain::from_target(&mut target, &[0.2, -0.3], kt, &mut rng).unwrap();
    vec![Slot::new(target, chain, rng)]
}

fn scales(frozen: &eindir_sample::Frozen) -> [f64; 2] {
    let mut image = [0.0, 0.0];
    let mut out = [0.0, 0.0];
    for i in 0..2 {
        let mut axis = [0.0, 0.0];
        axis[i] = 1.0;
        frozen.metric().apply(&axis, &mut image).unwrap();
        out[i] = image[i];
    }
    out
}

#[test]
fn the_default_is_nuts_with_stan_windows() {
    let plan = SamplePlan::standard().unwrap();
    let Kernel::Nuts(config) = plan.kernel() else {
        panic!("the default kernel is the no-U-turn sampler");
    };
    assert_eq!(config.max_depth(), eindir_sample::DEFAULT_TREE_DEPTH);
    assert_eq!(plan.warmup_trajectories(), 1_000);
    assert_eq!(plan.warmup_gradients(), None);
    assert_eq!(plan.windows(), WindowShape::Stan);
    assert!(!plan.shared_step());
    assert_eq!(plan.stride(), 1);
    assert_eq!(eindir_sample::stride_for_budget(1_000_000, 4_000, 15), 17);
    assert_eq!(eindir_sample::stride_for_budget(1_000_000, 4_000, 1), 250);
    assert_eq!(eindir_sample::stride_for_budget(1_000_000, 8_000, 15), 9);
    let seeds: Vec<u64> = (0..4)
        .map(|chain| eindir_sample::chain_seed(11, chain))
        .collect();
    assert!(
        seeds
            .windows(2)
            .all(|pair| pair[0] != pair[1] && pair[0].abs_diff(pair[1]) != 1)
    );
    let mut slots = pair([1.0, 0.0, 0.0, 1.0], 1.0, 11);
    let adapting = Adapting::new(&mut slots, &plan).unwrap();
    assert!(
        adapting.gradients() >= 1_000,
        "warmup {}",
        adapting.gradients()
    );
    assert!(
        adapting.gradients() < 250_000,
        "warmup {}",
        adapting.gradients()
    );
}

#[test]
fn a_scale_floor_lifts_the_quiet_coordinate() {
    let config = GhmcConfig::new(0.2, 1, 0.5).unwrap();
    let open = SamplePlan::new(Kernel::Ghmc(config))
        .with_warmup_gradients(400)
        .with_draws(1);
    let config = GhmcConfig::new(0.2, 1, 0.5).unwrap();
    let floored = SamplePlan::new(Kernel::Ghmc(config))
        .with_warmup_gradients(400)
        .with_draws(1)
        .with_scale_floor(0.2)
        .unwrap();
    assert!(
        SamplePlan::new(Kernel::Ghmc(GhmcConfig::new(0.2, 1, 0.5).unwrap()))
            .with_scale_floor(0.0)
            .is_err()
    );
    let mut wide = one([1.0, 0.0, 0.0, 1.0e-4], 1.0, 5);
    let mut same = one([1.0, 0.0, 0.0, 1.0e-4], 1.0, 5);
    let plain = Adapting::new(&mut wide, &open).unwrap().freeze().unwrap();
    let held = Adapting::new(&mut same, &floored)
        .unwrap()
        .freeze()
        .unwrap();
    let before = scales(&plain);
    let after = scales(&held);
    let quiet_before = before[0].min(before[1]);
    let quiet_after = after[0].min(after[1]);
    assert!(
        quiet_after > quiet_before * 2.0,
        "before {before:?} after {after:?}"
    );
}

#[test]
fn a_wide_scale_ratio_is_not_capped_at_five() {
    let plan = SamplePlan::standard().unwrap().with_draws(20);
    let mut slots = pair([1.0, 0.0, 0.0, 1.0e-6], 1.0, 3);
    let adapting = Adapting::new(&mut slots, &plan).unwrap();
    let frozen = adapting.freeze().unwrap();
    let found = scales(&frozen);
    let ratio = found[1] / found[0];
    assert!(
        ratio > 20.0,
        "scale ratio {ratio} from {found:?} would be at most 5 with a median floor"
    );
}

#[test]
fn a_correlated_gaussian_stays_near_the_origin() {
    let rho = 0.9;
    let factor = 1.0 / (1.0 - rho * rho);
    let precision = [factor, -factor * rho, -factor * rho, factor];
    let plan = SamplePlan::standard().unwrap().with_draws(40);
    let mut slots = pair(precision, 1.0, 9);
    let drawn = sample(&mut slots, &plan, |_| false).unwrap();
    let kept = drawn.draws.len() / (drawn.chains * 2);
    assert!(kept >= 40, "kept {kept}");
    let mut mean = [0.0, 0.0];
    let (rows, _) = drawn.draws.as_chunks::<2>();
    for value in rows {
        mean[0] += value[0];
        mean[1] += value[1];
    }
    let n = drawn.draws.len() / 2;
    mean[0] /= n as f64;
    mean[1] /= n as f64;
    assert!(
        mean[0].abs() < 0.75 && mean[1].abs() < 0.75,
        "mean {mean:?}"
    );
}

#[test]
fn the_second_moment_follows_a_temperature_other_than_one() {
    let kt = 4.0;
    let plan = SamplePlan::standard().unwrap().with_draws(80);
    let mut slots = pair([1.0, 0.0, 0.0, 1.0], kt, 15);
    let drawn = sample(&mut slots, &plan, |_| false).unwrap();
    let n = drawn.draws.len() / 2;
    let mut moment = 0.0;
    let (rows, _) = drawn.draws.as_chunks::<2>();
    for value in rows {
        moment += value[0] * value[0] + value[1] * value[1];
    }
    moment /= (2 * n) as f64;
    assert!(
        moment > 0.4 * kt && moment < 2.5 * kt,
        "second moment {moment} at kT {kt}"
    );
}

#[test]
fn one_chain_runs() {
    let plan = SamplePlan::standard()
        .unwrap()
        .with_warmup_gradients(200)
        .with_draws(4);
    let mut slots = one([1.0, 0.0, 0.0, 1.0], 1.0, 4);
    let drawn = sample(&mut slots, &plan, |_| false).unwrap();
    assert_eq!(drawn.chains, 1);
    assert!(!drawn.draws.is_empty());
}

#[test]
fn a_caller_budget_above_thirty_thousand_is_spent() {
    let config = GhmcConfig::new(0.2, 1, 0.5).unwrap();
    let plan = SamplePlan::new(Kernel::Ghmc(config))
        .with_warmup_gradients(32_000)
        .with_draws(1);
    let mut slots = pair([1.0, 0.0, 0.0, 1.0], 1.0, 8);
    let adapting = Adapting::new(&mut slots, &plan).unwrap();
    assert!(
        adapting.gradients() > 30_000,
        "warmup {}",
        adapting.gradients()
    );
}

#[test]
fn both_window_shapes_are_caller_settings() {
    let multistep = GhmcConfig::new(1.0, 15, 0.5).unwrap();
    let shares = SamplePlan::new(Kernel::Ghmc(multistep))
        .with_warmup_gradients(300)
        .with_shared_step(true)
        .with_windows(WindowShape::Shares {
            first: 0.15,
            second: 0.35,
        })
        .unwrap()
        .with_target_accept(0.85)
        .unwrap()
        .with_draws(2);
    let mut slots = pair([1.0, 0.0, 0.0, 0.25], 1.0, 21);
    let adapting = Adapting::new(&mut slots, &shares).unwrap();
    assert!(
        adapting.gradients() >= 300,
        "warmup {}",
        adapting.gradients()
    );
    let _ = adapting.freeze().unwrap();

    let onestep = GhmcConfig::new(1.0, 1, 0.15).unwrap();
    let stan = SamplePlan::new(Kernel::Ghmc(onestep))
        .with_warmup_gradients(200)
        .with_shared_step(false)
        .with_windows(WindowShape::Stan)
        .unwrap()
        .with_target_accept(0.8)
        .unwrap()
        .with_draws(2);
    let mut slots = pair([1.0, 0.0, 0.0, 0.25], 1.0, 22);
    let adapting = Adapting::new(&mut slots, &stan).unwrap();
    assert!(
        adapting.gradients() >= 200,
        "warmup {}",
        adapting.gradients()
    );
}

#[test]
fn bad_shares_are_rejected() {
    let config = GhmcConfig::new(1.0, 1, 0.15).unwrap();
    let plan = SamplePlan::new(Kernel::Ghmc(config));
    assert!(
        plan.with_windows(WindowShape::Shares {
            first: 0.7,
            second: 0.4,
        })
        .is_err()
    );
}

#[test]
fn a_gradient_budget_clears_the_trajectory_count() {
    let cleared = SamplePlan::standard().unwrap().with_warmup(0);
    assert_eq!(cleared.warmup_trajectories(), 0);
    assert_eq!(cleared.warmup(), 0);
    let config = GhmcConfig::new(1.0, 1, 0.15).unwrap();
    let plan = SamplePlan::new(Kernel::Ghmc(config))
        .with_warmup(30_000)
        .with_warmup_trajectories(1_000);
    assert_eq!(plan.warmup_trajectories(), 1_000);
    assert_eq!(plan.warmup_gradients(), None);
    assert_eq!(plan.warmup(), 0);
}

#[test]
fn drop_every_other_keeps_the_even_indices() {
    let mut values = vec![0, 1, 2, 3, 4];
    eindir_sample::drop_every_other(&mut values);
    assert_eq!(values, vec![0, 2, 4]);
}

#[test]
fn progressive_sampling_keeps_four_draws() {
    let config = GhmcConfig::new(1.0, 1, 0.15).unwrap();
    let plan = SamplePlan::new(Kernel::Ghmc(config))
        .with_warmup(0)
        .with_search(false)
        .with_draws(4)
        .with_progressive(true);
    let mut slots = one([1.0, 0.0, 0.0, 1.0], 1.0, 3);
    assert!(sample(&mut slots, &plan, |_| false).is_err());
    let plan = plan.with_sample_budget(40);
    let mut seen = Vec::new();
    let drawn = sample(&mut slots, &plan, |record| {
        seen.push(record.stored);
        false
    })
    .unwrap();
    assert!(drawn.kept <= 4, "kept {}", drawn.kept);
    assert!(drawn.kept >= 1, "kept {}", drawn.kept);
    assert_eq!(seen.last().copied(), Some(drawn.kept));
}

#[test]
fn an_evaluation_limit_stops_a_longer_budget() {
    let config = GhmcConfig::new(0.2, 1, 0.5).unwrap();
    let plan = SamplePlan::new(Kernel::Ghmc(config))
        .with_warmup_gradients(10_000)
        .with_evaluation_limit(80);
    let mut slots = pair([1.0, 0.0, 0.0, 1.0], 1.0, 6);
    let adapting = Adapting::new(&mut slots, &plan).unwrap();
    let spent = adapting.gradients();
    assert!(spent <= 200, "limit {spent}");
    assert!(spent >= 40, "limit {spent}");
}
