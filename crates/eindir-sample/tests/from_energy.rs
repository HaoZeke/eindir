//! A chain that stores an energy and no gradient evaluates on the first step.

use eindir_sample::{
    Chain, Evaluation, GhmcConfig, HmcConfig, Metric, NutsConfig, Setup, Tangent, Target,
};
use rand::SeedableRng;
use rand::rngs::StdRng;

struct Counts {
    calls: u32,
}

impl Target for Counts {
    fn dim(&self) -> usize {
        1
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

fn pair() -> (Chain, Counts, Chain, Counts, StdRng) {
    let mut hot = Counts { calls: 0 };
    let mut rng = StdRng::seed_from_u64(7);
    let ready = Chain::from_target(&mut hot, &[0.4], 1.0, &mut rng).unwrap();
    let cold = Chain::from_energy(&[0.4], 0.0, 1.0).unwrap();
    let bare = Counts { calls: 0 };
    (ready, hot, cold, bare, rng)
}

fn geometry() -> (Metric, Tangent) {
    (Metric::identity(1).unwrap(), Tangent::free(1).unwrap())
}

#[test]
fn hmc_from_energy_matches_a_prepared_chain() {
    let (mut ready, mut hot, mut cold, mut bare, rng) = pair();
    let (metric, tangent) = geometry();
    let setup = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    let config = HmcConfig::new(0.2, 3).unwrap();
    let mut left = rng.clone();
    let mut right = rng;
    let hot_before = hot.calls;
    let hot_draw = ready
        .hmc(&mut hot, &setup, &config, 0.15, &mut left)
        .unwrap();
    let cold_draw = cold
        .hmc(&mut bare, &setup, &config, 0.15, &mut right)
        .unwrap();
    assert_eq!(bare.calls, hot.calls - hot_before + 1);
    assert_eq!(cold_draw.evaluations, hot_draw.evaluations + 1);
    assert_eq!(ready.position(), cold.position());
    assert_eq!(ready.velocity(), cold.velocity());
    assert!((ready.energy() - cold.energy()).abs() < 1e-12);
}

#[test]
fn ghmc_from_energy_matches_a_prepared_chain() {
    let (mut ready, mut hot, mut cold, mut bare, rng) = pair();
    let (metric, tangent) = geometry();
    let setup = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    let config = GhmcConfig::new(0.2, 3, 1.0).unwrap();
    let mut left = rng.clone();
    let mut right = rng;
    let hot_before = hot.calls;
    let hot_draw = ready
        .ghmc(&mut hot, &setup, &config, 0.15, &mut left)
        .unwrap();
    let cold_draw = cold
        .ghmc(&mut bare, &setup, &config, 0.15, &mut right)
        .unwrap();
    assert_eq!(bare.calls, hot.calls - hot_before + 1);
    assert_eq!(cold_draw.evaluations, hot_draw.evaluations + 1);
    assert_eq!(ready.position(), cold.position());
    assert_eq!(ready.velocity(), cold.velocity());
}

#[test]
fn nuts_from_energy_matches_a_prepared_chain() {
    let (mut ready, mut hot, mut cold, mut bare, rng) = pair();
    let (metric, tangent) = geometry();
    let setup = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    let config = NutsConfig::new(0.2, 4).unwrap();
    let mut left = rng.clone();
    let mut right = rng;
    let hot_before = hot.calls;
    let hot_draw = ready
        .nuts(&mut hot, &setup, &config, 0.15, &mut left)
        .unwrap();
    let cold_draw = cold
        .nuts(&mut bare, &setup, &config, 0.15, &mut right)
        .unwrap();
    assert_eq!(bare.calls, hot.calls - hot_before + 1);
    assert_eq!(cold_draw.evaluations, hot_draw.evaluations + 1);
    assert_eq!(ready.position(), cold.position());
    assert_eq!(ready.velocity(), cold.velocity());
}

#[test]
fn the_step_search_from_energy_matches_a_prepared_chain() {
    let (mut ready, mut hot, mut cold, mut bare, rng) = pair();
    let (metric, tangent) = geometry();
    let setup = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    let mut left = rng.clone();
    let mut right = rng;
    let hot_before = hot.calls;
    let (step_ready, ready_evals) = ready.initial_step(&mut hot, &setup, &mut left).unwrap();
    let (step_cold, cold_evals) = cold.initial_step(&mut bare, &setup, &mut right).unwrap();
    assert_eq!(bare.calls, hot.calls - hot_before + 1);
    assert_eq!(cold_evals, ready_evals + 1);
    assert!((step_ready - step_cold).abs() < 1e-12);
    assert_eq!(ready.position(), cold.position());
}

struct Flat;

impl Target for Flat {
    fn dim(&self) -> usize {
        1
    }

    fn evaluate(
        &mut self,
        _q: &[f64],
        gradient: &mut [f64],
    ) -> Result<Evaluation, eindir_sample::Error> {
        gradient[0] = 0.0;
        Ok(Evaluation::Energy(0.0))
    }
}

#[test]
fn a_deep_tree_is_accepted() {
    assert!(NutsConfig::new(0.2, 62).is_ok());
    assert!(NutsConfig::new(0.2, 0).is_ok());
    let (metric, tangent) = geometry();
    let setup = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    let mut flat = Flat;
    let mut rng = StdRng::seed_from_u64(7);
    let mut chain = Chain::from_target(&mut flat, &[0.0], 1.0, &mut rng).unwrap();
    let shallow = NutsConfig::new(0.2, 0).unwrap();
    let drawing = chain
        .nuts(&mut Flat, &setup, &shallow, 0.15, &mut rng)
        .unwrap();
    assert_eq!(drawing.evaluations, 0);
    assert_eq!(drawing.depth, 0);
    assert_eq!(drawing.leaves, 0);
    let config = NutsConfig::new(0.2, 13).unwrap();
    let drawing = chain
        .nuts(&mut Flat, &setup, &config, 0.15, &mut rng)
        .unwrap();
    assert!(drawing.leaves > 4096, "leaves {}", drawing.leaves);
    assert!(drawing.capped);
}
