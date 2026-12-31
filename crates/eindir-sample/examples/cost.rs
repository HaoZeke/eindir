//! Gradients per effective sample on three 100-dimensional targets.
//!
//! Ill-conditioned Gaussian: marginal variances log-spaced from 1 to 1e3.
//! Correlated Gaussian: AR(1) with correlation 0.95 and its tridiagonal precision.
//! Funnel: `y ~ N(0, 9)`, `x_i ~ N(0, exp(y))` with standard deviation `exp(y/2)`.
//!
//! `cargo run --release --example cost`

use std::time::Instant;

use eindir_sample::{
    Chain, Error, EstimatorKind, Evaluation, GhmcConfig, HmcConfig, Kernel, NutsConfig, Sample,
    SamplePlan, Slot, Target, effective_sample_size,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

const DIM: usize = 100;
const WARMUP: u64 = 250;
const DRAWS: usize = 400;
const CHAINS: usize = 4;

struct IllConditioned {
    variance: Vec<f64>,
}

impl IllConditioned {
    fn new() -> Self {
        let log_span = 1_000_f64.ln();
        let variance = (0..DIM)
            .map(|i| (log_span * i as f64 / (DIM - 1) as f64).exp())
            .collect();
        Self { variance }
    }
}

impl Target for IllConditioned {
    fn dim(&self) -> usize {
        DIM
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        let mut energy = 0.0;
        for ((position, slope), variance) in q.iter().zip(gradient).zip(&self.variance) {
            energy += 0.5 * position * position / variance;
            *slope = position / variance;
        }
        Ok(Evaluation::Energy(energy))
    }
}

struct Correlated {
    diag: f64,
    off: f64,
    end: f64,
}

impl Correlated {
    fn new() -> Self {
        let rho = 0.95_f64;
        let scale = 1.0 - rho * rho;
        Self {
            diag: (1.0 + rho * rho) / scale,
            off: -rho / scale,
            end: 1.0 / scale,
        }
    }
}

impl Target for Correlated {
    fn dim(&self) -> usize {
        DIM
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        gradient[0] = self.end * q[0] + self.off * q[1];
        for i in 1..DIM - 1 {
            gradient[i] = self.off * q[i - 1] + self.diag * q[i] + self.off * q[i + 1];
        }
        let last = DIM - 1;
        gradient[last] = self.off * q[last - 1] + self.end * q[last];
        let energy = 0.5
            * q.iter()
                .zip(gradient.iter())
                .map(|(left, right)| left * right)
                .sum::<f64>();
        Ok(Evaluation::Energy(energy))
    }
}

struct Funnel;

impl Target for Funnel {
    fn dim(&self) -> usize {
        DIM
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        let y = q[0];
        let mut energy = y * y / 18.0;
        let mut slope = y / 9.0;
        let decay = (-y).exp();
        for (position, slot) in q[1..].iter().zip(gradient[1..].iter_mut()) {
            energy += 0.5 * y + 0.5 * position * position * decay;
            slope += 0.5 - 0.5 * position * position * decay;
            *slot = position * decay;
        }
        gradient[0] = slope;
        Ok(Evaluation::Energy(energy))
    }
}

fn ess_by_coord(sample: &Sample) -> (usize, f64, f64) {
    let mut totals = Vec::with_capacity(sample.dim);
    for coord in 0..sample.dim {
        let mut total = 0.0;
        for chain in 0..sample.chains {
            let series: Vec<f64> = (0..sample.kept)
                .map(|t| sample.draws[(chain * sample.kept + t) * sample.dim + coord])
                .collect();
            total += effective_sample_size(&series).unwrap_or(f64::NAN);
        }
        totals.push(total);
    }
    let mut worst_coord = 0;
    let mut worst = f64::INFINITY;
    for (coord, total) in totals.iter().enumerate() {
        if *total < worst {
            worst = *total;
            worst_coord = coord;
        }
    }
    let mut sorted = totals;
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = sorted[sorted.len() / 2];
    (worst_coord, worst, median)
}

fn run<T, F>(name: &str, kernel_name: &str, kernel: Kernel, estimator: EstimatorKind, mut build: F)
where
    T: Target + Send,
    F: FnMut() -> T,
{
    let mut slots = Vec::with_capacity(CHAINS);
    for chain_id in 0..CHAINS {
        let mut target = build();
        let mut rng = StdRng::seed_from_u64(100 + chain_id as u64);
        let chain = Chain::from_target(&mut target, &vec![0.0; DIM], 1.0, &mut rng).unwrap();
        slots.push(Slot::new(target, chain, rng));
    }
    let plan = SamplePlan::new(kernel)
        .with_warmup_gradients(WARMUP)
        .with_draws(DRAWS)
        .with_threads(CHAINS)
        .with_estimator(estimator)
        .with_search(true);
    let started = Instant::now();
    let sample = eindir_sample::sample(&mut slots, &plan, |_| false).unwrap();
    let elapsed = started.elapsed();
    let (coord, ess_sum, ess_median) = ess_by_coord(&sample);
    let total = sample.warmup_gradients + sample.sample_gradients;
    let ns = elapsed.as_secs_f64() * 1.0e9 / total as f64;
    let mean_step = sample.step.iter().sum::<f64>() / sample.step.len() as f64;
    let per_total = total as f64 / ess_sum;
    let per_sample = sample.sample_gradients as f64 / ess_sum;
    println!(
        "{name},{kernel_name},{},{},{total},{coord},{ess_sum:.3},{ess_median:.3},{per_total:.3},{per_sample:.3},{ns:.1},{},{},{mean_step:.4},{:.3}",
        sample.warmup_gradients,
        sample.sample_gradients,
        sample.divergences,
        sample.boundaries,
        sample.metric.condition(),
    );
}

fn main() {
    let mut rng = StdRng::seed_from_u64(1);
    let noise: Vec<f64> = (0..2_000)
        .map(|_| StandardNormal.sample(&mut rng))
        .collect();
    let noise_ess = effective_sample_size(&noise).expect("white noise");
    assert!(
        noise_ess > 400.0,
        "effective sample size of white noise was {noise_ess}"
    );
    println!("# iid ess {noise_ess:.1} of 2000");
    println!(
        "target,kernel,warmup_grad,sample_grad,total_grad,worst_coord,ess_sum,ess_median,grad_per_ess,sample_grad_per_ess,ns_per_eval,divergences,boundaries,mean_step,condition"
    );

    let diagonal = EstimatorKind::DiagonalGradient;
    let dense = EstimatorKind::Dense;
    run(
        "ill",
        "hmc",
        Kernel::Hmc(HmcConfig::new(0.1, 16).unwrap().with_jitter(true)),
        diagonal,
        IllConditioned::new,
    );
    run(
        "ill",
        "ghmc",
        Kernel::Ghmc(GhmcConfig::new(0.1, 1, 0.15).unwrap()),
        diagonal,
        IllConditioned::new,
    );
    run(
        "ill",
        "nuts",
        Kernel::Nuts(NutsConfig::new(0.1, 8).unwrap()),
        diagonal,
        IllConditioned::new,
    );
    run(
        "ar1",
        "hmc",
        Kernel::Hmc(HmcConfig::new(0.1, 16).unwrap().with_jitter(true)),
        dense,
        Correlated::new,
    );
    run(
        "ar1",
        "ghmc",
        Kernel::Ghmc(GhmcConfig::new(0.1, 1, 0.15).unwrap()),
        dense,
        Correlated::new,
    );
    run(
        "ar1",
        "nuts",
        Kernel::Nuts(NutsConfig::new(0.1, 8).unwrap()),
        dense,
        Correlated::new,
    );
    run(
        "funnel",
        "hmc",
        Kernel::Hmc(HmcConfig::new(0.05, 16).unwrap().with_jitter(true)),
        diagonal,
        || Funnel,
    );
    run(
        "funnel",
        "ghmc",
        Kernel::Ghmc(GhmcConfig::new(0.05, 1, 0.15).unwrap()),
        diagonal,
        || Funnel,
    );
    run(
        "funnel",
        "nuts",
        Kernel::Nuts(NutsConfig::new(0.05, 8).unwrap()),
        diagonal,
        || Funnel,
    );
}
