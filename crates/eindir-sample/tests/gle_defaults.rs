//! What `GlePlan::new` does before a caller overrides the drift scale.

use eindir_sample::gle::SMART_SAMPLING_A_AU;
use eindir_sample::gle_mass::{GlePlan, PHASE, covering_scale, friction_steps};
use eindir_sample::{Evaluation, Target};
use rand::SeedableRng;
use rand::rngs::StdRng;

struct Harmonic;

impl Target for Harmonic {
    fn dim(&self) -> usize {
        1
    }

    fn evaluate(
        &mut self,
        q: &[f64],
        gradient: &mut [f64],
    ) -> Result<Evaluation, eindir_sample::Error> {
        gradient[0] = q[0];
        Ok(Evaluation::Energy(0.5 * q[0] * q[0]))
    }
}

#[test]
fn the_default_scale_keeps_friction_to_a_short_run() {
    let unit = 1.0 / SMART_SAMPLING_A_AU[0][0];
    let chosen = covering_scale(0.05, PHASE).expect("covering scale");
    let at_unit = friction_steps(unit, 0.05).expect("unit scale");
    let at_default = friction_steps(chosen, 0.05).expect("default scale");
    assert!(
        at_default <= 5 * at_unit,
        "default scale needs {at_default} friction steps, unit scale needs {at_unit}"
    );
}

#[test]
fn the_default_plan_warms_a_harmonic_in_a_short_budget() {
    let plan = GlePlan::new(0.05, 1.0).expect("plan");
    let mut target = Harmonic;
    let mut rng = StdRng::seed_from_u64(7);
    let frozen = plan.warm(&[0.0], &mut target, &mut rng).expect("warm");
    assert!(
        frozen.evaluations() < 200,
        "default warm spent {} evaluations",
        frozen.evaluations()
    );
}
