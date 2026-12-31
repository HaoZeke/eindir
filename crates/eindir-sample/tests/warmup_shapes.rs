//! Warmup on scaled units, at a temperature other than 1, on one chain,
//! and on a multimodal target.

use eindir_sample::{
    Chain, Evaluation, HmcConfig, Kernel, NutsConfig, SamplePlan, Slot, Target, sample,
};
use rand::SeedableRng;
use rand::rngs::StdRng;

struct Scaled {
    variance: Vec<f64>,
}

impl Target for Scaled {
    fn dim(&self) -> usize {
        self.variance.len()
    }

    fn evaluate(
        &mut self,
        q: &[f64],
        gradient: &mut [f64],
    ) -> Result<Evaluation, eindir_sample::Error> {
        let mut potential = 0.0;
        for i in 0..q.len() {
            potential += q[i] * q[i] / (2.0 * self.variance[i]);
            gradient[i] = q[i] / self.variance[i];
        }
        Ok(Evaluation::Energy(potential))
    }
}

struct DoubleWell;

impl Target for DoubleWell {
    fn dim(&self) -> usize {
        1
    }

    fn evaluate(
        &mut self,
        q: &[f64],
        gradient: &mut [f64],
    ) -> Result<Evaluation, eindir_sample::Error> {
        let x = q[0];
        // Wells at -1 and 1. The barrier at 0 is 1/4.
        gradient[0] = x * x * x - x;
        Ok(Evaluation::Energy(0.25 * (x * x - 1.0).powi(2)))
    }
}

fn mean_var(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    (mean, var)
}

fn warmup_one(variance: &[f64], kt: f64, seed: u64, warmup: u64) {
    let dim = variance.len();
    let mut starter = Scaled {
        variance: variance.to_vec(),
    };
    let mut rng = StdRng::seed_from_u64(seed);
    let chain = Chain::from_target(&mut starter, &vec![0.0; dim], kt, &mut rng).expect("start");
    let kernel = Kernel::Nuts(NutsConfig::new(0.25, 5).expect("nuts"));
    let plan = SamplePlan::new(kernel)
        .with_warmup_gradients(warmup)
        .with_draws(200)
        .with_threads(1);
    let mut slots = [Slot::new(starter, chain, rng)];
    let drawn = sample(&mut slots, &plan, |_| false).expect("sample");
    assert_eq!(drawn.divergences, 0, "divergences");
    assert_eq!(drawn.kept, 200);
    for i in 0..dim {
        let column: Vec<f64> = drawn.draws.chunks(dim).map(|row| row[i]).collect();
        let (mean, var) = mean_var(&column);
        let scale = (kt * variance[i]).sqrt();
        assert!(
            mean.abs() < 0.35 * scale,
            "coordinate {i} mean {mean} against scale {scale}"
        );
        let truth = kt * variance[i];
        let relative = (var - truth).abs() / truth;
        assert!(
            relative < 0.35,
            "coordinate {i} variance {var} against {truth} (relative {relative})"
        );
    }
}

#[test]
fn one_chain_at_a_raised_temperature_on_scaled_units() {
    // Standard deviations 1 and 4. The variance ratio is 16, inside the
    // geometry path's inverse-mass condition of 400. kT is not 1.
    warmup_one(&[1.0, 16.0], 2.5, 0xE4AC_7517, 80);
}

#[test]
fn one_chain_across_a_wide_scale_inside_the_cap() {
    // Variances 1 and 1000. The ratio sits inside the metric condition cap.
    // The arithmetic median of a wider pair clamps the soft coordinate.
    warmup_one(&[1.0, 1.0e3], 2.5, 0xE4AC_7517 + 9, 2_000);
}

#[test]
fn one_chain_visits_both_wells() {
    let mut starter = DoubleWell;
    let mut rng = StdRng::seed_from_u64(0xE4AC_7517 + 11);
    let chain = Chain::from_target(&mut starter, &[1.0], 1.2, &mut rng).expect("start");
    let kernel = Kernel::Hmc(HmcConfig::new(0.2, 4).expect("hmc"));
    let plan = SamplePlan::new(kernel)
        .with_warmup_gradients(4_000)
        .with_target_accept(0.8)
        .expect("target")
        .with_draws(400)
        .with_threads(1);
    let mut slots = [Slot::new(starter, chain, rng)];
    let drawn = sample(&mut slots, &plan, |_| false).expect("sample");
    assert_eq!(drawn.divergences, 0, "divergences");
    let negative = drawn.draws.iter().filter(|q| **q < 0.0).count();
    let positive = drawn.draws.iter().filter(|q| **q > 0.0).count();
    assert!(
        negative > 20 && positive > 20,
        "wells visited {negative} negative and {positive} positive of {}",
        drawn.draws.len()
    );
}
