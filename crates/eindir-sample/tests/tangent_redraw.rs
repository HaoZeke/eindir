//! Regression for tangent auxiliaries that are cleared on the next step.

use eindir_sample::gle::VelocityGle;
use eindir_sample::momentum::UnitNormal;

struct Counted {
    calls: usize,
}

impl UnitNormal for Counted {
    fn unit_normal(&mut self) -> f64 {
        self.calls += 1;
        0.0
    }
}

#[test]
fn tangent_auxiliaries_survive_the_next_step() {
    let mut gle = VelocityGle::inactive();
    gle.install_smart_sampling(1.0, 2).expect("install");
    let masses = [0.35, 4.2];
    let normal = [0.6, 0.8];
    let mut velocity = [0.2, -0.4];
    let mut counted = Counted { calls: 0 };
    gle.apply_on_tangent(&mut velocity, &masses, &normal, &mut counted, 0.8, 0.05)
        .expect("first");
    gle.apply_on_tangent(&mut velocity, &masses, &normal, &mut counted, 0.8, 0.05)
        .expect("second");
    // The first step draws the auxiliaries and one noise vector.
    // The second step draws only the noise.
    let tangent = 1;
    let n = 7;
    let extra = n - 1;
    let expected = extra * tangent + 2 * tangent * n;
    assert_eq!(counted.calls, expected, "redrawn auxiliaries");
}
