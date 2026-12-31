//! A q-Gaussian speed whose square overflows is a divergence, not a stop.

use eindir_sample::{
    Chain, Draw, Error, Evaluation, HmcConfig, Integrator, Metric, NutsConfig, OMELYAN_LAMBDA,
    Setup, Tangent, Target,
};
use rand::{SeedableRng, rngs::StdRng};

struct Slope {
    start: f64,
    far: f64,
    refuse: bool,
}

impl Target for Slope {
    fn dim(&self) -> usize {
        2
    }
    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        if self.refuse {
            return Err(Error::NonFinite);
        }
        let home = q.iter().all(|x| *x == 0.0);
        gradient.fill(if home { self.start } else { self.far });
        Ok(Evaluation::Energy(0.0))
    }
}

/// `None` when the kernel returned an error, else whether it diverged.
fn diverged(kernel: usize, q: f64, mut target: Slope, seed: u64) -> Option<bool> {
    let metric = Metric::identity(2).unwrap();
    let tangent = Tangent::free(2).unwrap();
    let setup = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    let mut rng = StdRng::seed_from_u64(seed);
    let mut chain = Chain::from_energy(&[0.0; 2], 0.0, 1.0).unwrap();
    let known = [target.start; 2];
    chain
        .reload(&mut target, &[0.0; 2], None, Some((0.0, &known)))
        .unwrap();
    let draw = Draw::QGaussian(q);
    let drawing = if kernel == 2 {
        let config = NutsConfig::new(0.1, 5).unwrap().with_draw(draw);
        chain.nuts(&mut target, &setup, &config, 0.1, &mut rng)
    } else {
        let map = [Integrator::Leapfrog, Integrator::Omelyan(OMELYAN_LAMBDA)][kernel];
        let config = HmcConfig::new(0.1, 5)
            .unwrap()
            .with_integrator(map)
            .unwrap()
            .with_draw(draw);
        chain.hmc(&mut target, &setup, &config, 0.1, &mut rng)
    };
    let drawing = drawing.ok()?;
    assert!(!(drawing.divergence && drawing.accepted));
    assert!(chain.position().iter().all(|x| x.is_finite()));
    Some(drawing.divergence)
}

#[test]
fn a_huge_gradient_diverges() {
    for kernel in 0..3 {
        for start in [1e200, 0.0] {
            let target = Slope {
                start,
                far: 1e200,
                refuse: false,
            };
            assert_eq!(
                diverged(kernel, 1.5, target, 3),
                Some(true),
                "{kernel} {start}"
            );
        }
    }
}

#[test]
fn an_overflowing_draw_diverges() {
    for kernel in 0..3 {
        let count = (0..1000)
            .filter(|seed| {
                let flat = Slope {
                    start: 0.0,
                    far: 0.0,
                    refuse: false,
                };
                diverged(kernel, 1.999, flat, *seed).expect("a draw stopped the run")
            })
            .count();
        assert!(count > 0, "no draw overflowed in kernel {kernel}");
    }
}

#[test]
fn a_target_that_reports_non_finite_still_stops_the_run() {
    for kernel in 0..3 {
        let target = Slope {
            start: 0.0,
            far: 0.0,
            refuse: true,
        };
        assert_eq!(diverged(kernel, 1.5, target, 3), None);
    }
}
