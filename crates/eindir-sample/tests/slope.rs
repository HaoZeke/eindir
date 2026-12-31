//! Which target method each evaluation of a fixed-length trajectory calls.

use eindir_sample::integrator::{Geometry, Phase};
use eindir_sample::{
    Chain, Draw, EnergyCap, Error, Evaluation, GhmcConfig, HmcConfig, Integrator, Metric,
    NutsConfig, OMELYAN_LAMBDA, Scratch, Setup, Slope, Tangent, Target, Trajectory, leapfrog,
    omelyan,
};
use rand::SeedableRng;
use rand::rngs::StdRng;

#[derive(Default)]
struct Split {
    energies: u32,
    slopes: u32,
}

impl Target for Split {
    fn dim(&self) -> usize {
        2
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        self.energies += 1;
        gradient.copy_from_slice(q);
        Ok(Evaluation::Energy(0.5 * (q[0] * q[0] + q[1] * q[1])))
    }

    fn slope(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Slope, Error> {
        self.slopes += 1;
        gradient.copy_from_slice(q);
        Ok(Slope::Ready)
    }
}

/// The default `slope`, so every evaluation is a full one.
struct Fused(Split);

impl Target for Fused {
    fn dim(&self) -> usize {
        2
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        self.0.evaluate(q, gradient)
    }
}

fn setup() -> (Metric, Tangent) {
    let metric = Metric::identity(2).unwrap();
    let tangent = Tangent::free(2).unwrap();
    (metric, tangent)
}

#[test]
fn only_the_last_evaluation_of_a_trajectory_asks_for_the_energy() {
    let (metric, tangent) = setup();
    let geometry = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    for (integrator, interior) in [
        (Integrator::Leapfrog, 4),
        (Integrator::Omelyan(OMELYAN_LAMBDA), 9),
    ] {
        let config = HmcConfig::new(0.2, 5)
            .unwrap()
            .with_integrator(integrator)
            .unwrap();
        let mut rng = StdRng::seed_from_u64(3);
        let mut other = rng.clone();
        let (mut split, mut fused) = (Split::default(), Fused(Split::default()));
        let mut chain = Chain::from_target(&mut split, &[0.4, -0.7], 1.0, &mut rng).unwrap();
        let mut twin = Chain::from_target(&mut fused, &[0.4, -0.7], 1.0, &mut other).unwrap();
        for _ in 0..50 {
            split = Split::default();
            let drawing = chain
                .hmc(&mut &mut split, &geometry, &config, 0.2, &mut rng)
                .unwrap();
            assert_eq!((split.energies, split.slopes), (1, interior));
            assert_eq!(drawing.evaluations, 1 + interior);
            fused.0 = Split::default();
            twin.hmc(&mut fused, &geometry, &config, 0.2, &mut other)
                .unwrap();
            assert_eq!(fused.0.energies, 1 + interior);
            assert_eq!(chain.position(), twin.position());
        }
    }
}

#[test]
fn jitter_advance_and_generalized_keep_one_energy() {
    let (metric, tangent) = setup();
    let geometry = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    let mut rng = StdRng::seed_from_u64(9);
    let mut split = Split::default();
    let mut chain = Chain::from_target(&mut split, &[0.4, -0.7], 1.0, &mut rng).unwrap();
    let jitter = HmcConfig::new(0.2, 5)
        .unwrap()
        .with_jitter(true)
        .with_integrator(Integrator::Omelyan(OMELYAN_LAMBDA))
        .unwrap();
    split = Split::default();
    let drawn = chain
        .hmc(&mut split, &geometry, &jitter, 0.2, &mut rng)
        .unwrap();
    assert_eq!(split.energies, 1);
    assert_eq!(split.slopes + 1, drawn.evaluations);

    let generalized = GhmcConfig::new(0.2, 5, 0.5)
        .unwrap()
        .with_integrator(Integrator::Leapfrog)
        .unwrap();
    split = Split::default();
    let drawn = chain
        .ghmc(&mut split, &geometry, &generalized, 0.2, &mut rng)
        .unwrap();
    assert_eq!((split.energies, split.slopes), (1, 4));
    assert_eq!(drawn.evaluations, 5);

    split = Split::default();
    let drawn = chain
        .advance(
            &mut split,
            &geometry,
            &Trajectory {
                integrator: Integrator::Omelyan(OMELYAN_LAMBDA),
                steps: 5,
                draw: Draw::gaussian(),
                epsilon: 0.2,
                energy: EnergyCap::stan(),
            },
            &mut rng,
        )
        .unwrap();
    assert_eq!((split.energies, split.slopes), (1, 9));
    assert_eq!(drawn.evaluations, 10);
}

#[test]
fn one_step_functions_and_trees_ask_for_every_energy() {
    let (metric, tangent) = setup();
    let mut split = Split::default();
    let (mut q, mut v, mut g) = ([0.4, -0.7], [0.3, 0.1], [0.4, -0.7]);
    let mut energy = 0.325;
    let mut scratch = Scratch::new(2);
    let mut geometry = Geometry {
        target: &mut split,
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    let mut phase = Phase {
        q: &mut q,
        v: &mut v,
        gradient: &mut g,
        energy: &mut energy,
    };
    let draw = Draw::gaussian();
    leapfrog(&mut geometry, &mut phase, draw, 1.0, &mut scratch, 0.1).unwrap();
    omelyan(
        &mut geometry,
        &mut phase,
        draw,
        1.0,
        &mut scratch,
        0.1,
        OMELYAN_LAMBDA,
    )
    .unwrap();
    assert_eq!((split.energies, split.slopes), (3, 0));

    let shared = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    let mut rng = StdRng::seed_from_u64(5);
    let mut chain = Chain::from_target(&mut split, &[0.4, -0.7], 1.0, &mut rng).unwrap();
    split = Split::default();
    let config = NutsConfig::new(0.2, 6).unwrap();
    let drawing = chain
        .nuts(&mut split, &shared, &config, 0.2, &mut rng)
        .unwrap();
    assert_eq!((split.energies, split.slopes), (drawing.evaluations, 0));
}

#[test]
fn a_cached_reload_and_from_state_call_neither_method() {
    let mut split = Split::default();
    let _ = Chain::from_state(&[0.4, -0.7], &[0.1, 0.2], &[0.4, -0.7], 0.325, 1.0).unwrap();
    let mut chain = Chain::from_energy(&[0.0, 0.0], 0.0, 1.0).unwrap();
    chain
        .reload(
            &mut split,
            &[0.4, -0.7],
            Some(&[0.1, 0.2]),
            Some((0.325, &[0.4, -0.7])),
        )
        .unwrap();
    assert_eq!((split.energies, split.slopes), (0, 0));
}

struct Wall {
    energies: u32,
    slopes: u32,
    stop: Slope,
}

impl Target for Wall {
    fn dim(&self) -> usize {
        2
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        self.energies += 1;
        gradient.copy_from_slice(q);
        Ok(Evaluation::Energy(0.5 * (q[0] * q[0] + q[1] * q[1])))
    }

    fn slope(&mut self, _q: &[f64], _gradient: &mut [f64]) -> Result<Slope, Error> {
        self.slopes += 1;
        match self.stop {
            Slope::Divergent => Err(Error::NonFinite),
            other => Ok(other),
        }
    }
}

#[test]
fn an_interior_stop_restores_the_chain_and_skips_the_energy() {
    let (metric, tangent) = setup();
    let geometry = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    let config = HmcConfig::new(0.2, 5).unwrap();
    for stop in [Slope::Outside, Slope::Exhausted, Slope::Divergent] {
        let mut wall = Wall {
            energies: 0,
            slopes: 0,
            stop,
        };
        let mut rng = StdRng::seed_from_u64(4);
        let start = [0.4, -0.7];
        let mut chain = Chain::from_target(&mut wall, &start, 1.0, &mut rng).unwrap();
        wall.energies = 0;
        wall.slopes = 0;
        let drawn = chain.hmc(&mut wall, &geometry, &config, 0.2, &mut rng);
        assert_eq!(chain.position(), &start);
        assert_eq!(wall.energies, 0, "{stop:?}");
        match stop {
            Slope::Divergent => assert!(drawn.is_err()),
            Slope::Outside => {
                let drawn = drawn.unwrap();
                assert!(drawn.boundary);
                assert_eq!(wall.slopes, 1);
            }
            Slope::Exhausted => {
                let drawn = drawn.unwrap();
                assert!(drawn.exhausted);
                assert_eq!(wall.slopes, 1);
            }
            Slope::Ready => unreachable!(),
        }
    }
}

/// A target that does not override `slope`. The second evaluation is not finite.
struct Blow {
    calls: u32,
}

impl Target for Blow {
    fn dim(&self) -> usize {
        2
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        self.calls += 1;
        gradient.copy_from_slice(q);
        if self.calls > 1 {
            return Ok(Evaluation::Energy(f64::NAN));
        }
        Ok(Evaluation::Energy(0.5 * (q[0] * q[0] + q[1] * q[1])))
    }
}

#[test]
fn a_non_finite_interior_energy_still_stops_the_trajectory() {
    let (metric, tangent) = setup();
    let geometry = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    let mut blow = Blow { calls: 0 };
    let mut rng = StdRng::seed_from_u64(8);
    let start = [0.4, -0.7];
    let mut chain = Chain::from_state(&start, &[0.2, -0.1], &start, 0.325, 1.0).unwrap();
    let config = HmcConfig::new(0.2, 5).unwrap();
    let drawn = chain
        .hmc(&mut blow, &geometry, &config, 0.2, &mut rng)
        .unwrap();
    assert!(drawn.divergence);
    assert!(!drawn.accepted);
    assert_eq!(chain.position(), &start);
    // The first interior energy is finite. The next one is not, and the
    // endpoint is never asked.
    assert_eq!(blow.calls, 2);
}
