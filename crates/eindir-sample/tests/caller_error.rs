//! A target error comes back as the caller's own type.
//! A chain can start from a position and an energy without an evaluation.

use std::fmt;

use eindir_sample::{Chain, Error, Evaluation, Target};
use rand::SeedableRng;
use rand::rngs::StdRng;

#[derive(Debug)]
struct Mine;

impl fmt::Display for Mine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("mine")
    }
}

impl std::error::Error for Mine {}

struct Stops;

impl Target for Stops {
    fn dim(&self) -> usize {
        1
    }

    fn evaluate(&mut self, _q: &[f64], _gradient: &mut [f64]) -> Result<Evaluation, Error> {
        Err(Error::target(Mine))
    }
}

#[test]
fn the_caller_error_downcasts() {
    let mut target = Stops;
    let mut rng = StdRng::seed_from_u64(1);
    let err = Chain::from_target(&mut target, &[0.0], 1.0, &mut rng).expect_err("stops");
    assert!(err.caller().unwrap().downcast_ref::<Mine>().is_some());
}

struct Counts {
    calls: u32,
}

impl Target for Counts {
    fn dim(&self) -> usize {
        1
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        self.calls += 1;
        gradient[0] = q[0];
        Ok(Evaluation::Energy(0.5 * q[0] * q[0]))
    }
}

#[test]
fn a_position_and_an_energy_do_not_evaluate() {
    let target = Counts { calls: 0 };
    let chain = Chain::from_energy(&[0.2], 0.02, 1.0).expect("start");
    assert_eq!(target.calls, 0);
    assert_eq!(chain.energy(), 0.02);
    assert_eq!(chain.position(), &[0.2]);
}
