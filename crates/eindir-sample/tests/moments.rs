//! GLE and BAOAB moments with unequal masses and a constraint.

use eindir_sample::constraint::Constraint;
use eindir_sample::gle::{SMART_SAMPLING_A_AU, VelocityGle};
use eindir_sample::langevin::{LangevinConfig, StepContext, baoab_diagonal};
use eindir_sample::{Evaluation, Target};
use rand::SeedableRng;
use rand::rngs::StdRng;

struct Harmonic;

impl Target for Harmonic {
    fn dim(&self) -> usize {
        2
    }

    fn evaluate(
        &mut self,
        q: &[f64],
        gradient: &mut [f64],
    ) -> Result<Evaluation, eindir_sample::Error> {
        gradient[0] = q[0];
        gradient[1] = q[1];
        Ok(Evaluation::Energy(0.5 * (q[0] * q[0] + q[1] * q[1])))
    }
}

fn mean_var(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    (mean, var)
}

fn near(name: &str, var: f64, truth: f64) {
    let relative = (var - truth).abs() / truth;
    assert!(
        relative < 0.15,
        "{name} variance {var} against {truth} (relative {relative})"
    );
}

#[test]
fn baoab_unequal_masses_match_the_boltzmann_law() {
    let masses = [1.0, 4.0];
    let kt = 2.0;
    let config = LangevinConfig::new(0.05, 1.0, kt).expect("config");
    let mut position = [0.2, -0.3];
    let mut velocity = [0.0, 0.0];
    let mut gradient = [0.0, 0.0];
    let mut image = [0.0, 0.0];
    let mut target = Harmonic;
    let mut hook = ();
    let mut rng = StdRng::seed_from_u64(0xE4AC_7517);
    for _ in 0..8_000 {
        let mut context = StepContext {
            hook: &mut hook,
            rng: &mut rng,
            target: &mut target,
            gradient: &mut gradient,
            image: &mut image,
        };
        baoab_diagonal(
            &mut position,
            &mut velocity,
            &masses,
            &config,
            None,
            &mut context,
        )
        .expect("burn");
    }
    let mut q0 = Vec::new();
    let mut q1 = Vec::new();
    let mut v0 = Vec::new();
    let mut v1 = Vec::new();
    for _ in 0..20_000 {
        let mut context = StepContext {
            hook: &mut hook,
            rng: &mut rng,
            target: &mut target,
            gradient: &mut gradient,
            image: &mut image,
        };
        baoab_diagonal(
            &mut position,
            &mut velocity,
            &masses,
            &config,
            None,
            &mut context,
        )
        .expect("step");
        q0.push(position[0]);
        q1.push(position[1]);
        v0.push(velocity[0]);
        v1.push(velocity[1]);
    }
    for (name, values) in [("q0", &q0), ("q1", &q1)] {
        let (mean, var) = mean_var(values);
        assert!(mean.abs() < 0.25, "{name} mean {mean}");
        near(name, var, kt);
    }
    near("v0", mean_var(&v0).1, kt / masses[0]);
    near("v1", mean_var(&v1).1, kt / masses[1]);
}

#[test]
fn baoab_on_a_plane_keeps_the_constraint_and_the_conditional_variance() {
    let masses = [1.0, 4.0];
    let kt = 2.0;
    let config = LangevinConfig::new(0.05, 1.0, kt).expect("config");
    let constraint = Constraint::new(2, &[1.0, 1.0], &[0.0]).expect("plane");
    let mut position = [0.3, -0.3];
    let mut velocity = [0.0, 0.0];
    let mut gradient = [0.0, 0.0];
    let mut image = [0.0, 0.0];
    let mut target = Harmonic;
    let mut hook = ();
    let mut rng = StdRng::seed_from_u64(0xE4AC_7517 + 2);
    for _ in 0..8_000 {
        let mut context = StepContext {
            hook: &mut hook,
            rng: &mut rng,
            target: &mut target,
            gradient: &mut gradient,
            image: &mut image,
        };
        baoab_diagonal(
            &mut position,
            &mut velocity,
            &masses,
            &config,
            Some(&constraint),
            &mut context,
        )
        .expect("burn");
    }
    let mut q0 = Vec::new();
    let mut residual = 0.0_f64;
    for _ in 0..20_000 {
        let mut context = StepContext {
            hook: &mut hook,
            rng: &mut rng,
            target: &mut target,
            gradient: &mut gradient,
            image: &mut image,
        };
        baoab_diagonal(
            &mut position,
            &mut velocity,
            &masses,
            &config,
            Some(&constraint),
            &mut context,
        )
        .expect("step");
        residual = residual.max((position[0] + position[1]).abs());
        q0.push(position[0]);
    }
    assert!(residual < 1.0e-8, "left the plane by {residual}");
    // q = (s, -s) and U = s^2, so the variance of q0 is kT / 2.
    let (mean, var) = mean_var(&q0);
    assert!(mean.abs() < 0.25, "plane mean {mean}");
    near("plane", var, 0.5 * kt);
}

#[test]
fn gle_unequal_masses_and_a_tangent_match_the_thermal_velocity() {
    let masses = [1.0, 4.0];
    let kt = 2.0;
    let scale = 1.0 / SMART_SAMPLING_A_AU[0][0];
    let mut gle = VelocityGle::inactive();
    gle.install_smart_sampling(scale, 2).expect("install");
    let mut velocity = [0.0, 0.0];
    let mut rng = StdRng::seed_from_u64(0xE4AC_7517 + 7);
    for _ in 0..2_000 {
        gle.apply_in_place(&mut velocity, &masses, &mut rng, kt, 0.05)
            .expect("burn");
    }
    let mut v0 = Vec::new();
    let mut v1 = Vec::new();
    for _ in 0..12_000 {
        gle.apply_in_place(&mut velocity, &masses, &mut rng, kt, 0.05)
            .expect("step");
        v0.push(velocity[0]);
        v1.push(velocity[1]);
    }
    near("v0", mean_var(&v0).1, kt / masses[0]);
    near("v1", mean_var(&v1).1, kt / masses[1]);

    let mut tangent = VelocityGle::inactive();
    tangent
        .install_smart_sampling(scale, 2)
        .expect("tangent install");
    let normal = [1.0, 1.0];
    let mut velocity = [0.4, -0.1];
    let mut kinetic = 0.0;
    let samples = 8_000.0;
    for _ in 0..2_000 {
        tangent
            .apply_on_tangent(&mut velocity, &masses, &normal, &mut rng, kt, 0.05)
            .expect("burn");
    }
    for _ in 0..8_000 {
        tangent
            .apply_on_tangent(&mut velocity, &masses, &normal, &mut rng, kt, 0.05)
            .expect("tangent");
        let dot = normal[0] * velocity[0] + normal[1] * velocity[1];
        assert!(dot.abs() < 1.0e-8, "tangent velocity left the plane {dot}");
        kinetic += masses[0] * velocity[0] * velocity[0] + masses[1] * velocity[1] * velocity[1];
    }
    // One constrained degree of freedom, so the mean of m v·v is kT.
    let mean_kinetic = kinetic / samples;
    let relative = (mean_kinetic - kt).abs() / kt;
    assert!(
        relative < 0.2,
        "tangent kinetic {mean_kinetic} against {kt}"
    );
}
