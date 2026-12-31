//! Dual averaging for the leapfrog step.
//!
//! Hoffman and Gelman, JMLR 15 (2014) 1593-1623, algorithms 5 and 6, and
//! the Stan reference manual under "Automatic parameter tuning". One adapter
//! belongs to one chain. A shared step is the driver's choice: it feeds this
//! recursion the mean acceptance of the group, in chain order.

use crate::error::{Error, positive};

/// Stan's target acceptance.
///
/// Hoffman and Gelman use 0.65 for fixed-length HMC on a Gaussian. Stan uses
/// 0.8 because it is more robust when the curvature varies. 0.8 is the default.
/// Beskos, Pillai, Roberts, Sanz-Serna and Stuart, Bernoulli 19 (2013), give
/// the 0.65 optimum for a fixed trajectory on a Gaussian; a caller sets it
/// with [`DualAverage::with_target`].
pub const STAN_TARGET_ACCEPT: f64 = 0.8;

/// Stan's regularisation scale `gamma`.
pub const STAN_DUAL_GAMMA: f64 = 0.05;

/// Stan's shrinkage exponent `kappa`, in `(0, 1]`.
pub const STAN_DUAL_KAPPA: f64 = 0.75;

/// Stan's iteration offset `t0`.
pub const STAN_DUAL_T0: f64 = 10.0;

/// Stan constants for one dual-average adapter.
///
/// `delta` lies in `(0, 1)`, the same interval as [`DualAverage::with_target`].
/// `gamma` is finite and nonzero, `kappa` lies in `(0, 1]`, and `t0` is
/// finite and at least zero. The weight `1 / (m + t0)` stays finite because
/// `m` starts at one, and `m^(-kappa)` stays in `(0, 1]`. A value outside
/// those ranges cannot be stored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualConstants {
    delta: f64,
    gamma: f64,
    kappa: f64,
    t0: f64,
}

impl DualConstants {
    /// Stan's `0.8`, `0.05`, `0.75` and `10`.
    #[must_use]
    pub fn stan() -> Self {
        Self {
            delta: STAN_TARGET_ACCEPT,
            gamma: STAN_DUAL_GAMMA,
            kappa: STAN_DUAL_KAPPA,
            t0: STAN_DUAL_T0,
        }
    }

    /// Checked constants.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when a constant is outside the range above.
    pub fn new(delta: f64, gamma: f64, kappa: f64, t0: f64) -> Result<Self, Error> {
        if !(delta.is_finite() && delta > 0.0 && delta < 1.0) {
            return Err(Error::Invalid(
                "the target acceptance must lie strictly between 0 and 1",
            ));
        }
        if !(gamma.is_finite() && gamma != 0.0) {
            return Err(Error::Invalid(
                "dual-average gamma must be finite and nonzero",
            ));
        }
        if !(kappa.is_finite() && kappa > 0.0 && kappa <= 1.0) {
            return Err(Error::Invalid("dual-average kappa must lie in (0, 1]"));
        }
        if !(t0.is_finite() && t0 >= 0.0) {
            return Err(Error::Invalid(
                "dual-average t0 must be finite and at least zero",
            ));
        }
        Ok(Self {
            delta,
            gamma,
            kappa,
            t0,
        })
    }

    /// Target acceptance.
    #[must_use]
    pub fn delta(self) -> f64 {
        self.delta
    }

    /// Regularisation scale.
    #[must_use]
    pub fn gamma(self) -> f64 {
        self.gamma
    }

    /// Shrinkage exponent.
    #[must_use]
    pub fn kappa(self) -> f64 {
        self.kappa
    }

    /// Iteration offset.
    #[must_use]
    pub fn t0(self) -> f64 {
        self.t0
    }
}

/// Nesterov dual averaging on `log eps`.
#[derive(Clone, Debug)]
pub struct DualAverage {
    delta: f64,
    gamma: f64,
    kappa: f64,
    t0: f64,
    mu: f64,
    s: f64,
    log_bar: f64,
    log_eps: f64,
    counter: u64,
    frozen: bool,
}

impl DualAverage {
    /// An adapter that shrinks toward `10 * eps0`, with Stan's constants.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `eps0` is not finite and positive.
    pub fn new(eps0: f64) -> Result<Self, Error> {
        let eps0 = positive(eps0, "the initial step must be finite and positive")?;
        Ok(Self {
            delta: STAN_TARGET_ACCEPT,
            gamma: STAN_DUAL_GAMMA,
            kappa: STAN_DUAL_KAPPA,
            t0: STAN_DUAL_T0,
            mu: rgsafemath_core::ln_certified(10.0 * eps0),
            s: 0.0,
            log_bar: rgsafemath_core::ln_certified(eps0),
            log_eps: rgsafemath_core::ln_certified(eps0),
            counter: 0,
            frozen: false,
        })
    }

    /// Target acceptance in `(0, 1)`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `delta` is not strictly inside `(0, 1)`.
    pub fn with_target(mut self, delta: f64) -> Result<Self, Error> {
        if delta.is_finite() && delta > 0.0 && delta < 1.0 {
            self.delta = delta;
            Ok(self)
        } else {
            Err(Error::Invalid(
                "the target acceptance must lie strictly between 0 and 1",
            ))
        }
    }

    /// The constants the next [`learn`](Self::learn) will use.
    #[must_use]
    pub fn constants(&self) -> DualConstants {
        DualConstants {
            delta: self.delta,
            gamma: self.gamma,
            kappa: self.kappa,
            t0: self.t0,
        }
    }

    /// Replace every constant at once.
    ///
    /// The value has already passed [`DualConstants::new`], so this cannot
    /// store a target the builder would reject.
    pub fn set_constants(&mut self, constants: DualConstants) {
        self.delta = constants.delta;
        self.gamma = constants.gamma;
        self.kappa = constants.kappa;
        self.t0 = constants.t0;
    }

    /// The step the chain integrates with.
    ///
    /// While adapting this is `eps_m`. Once frozen it is the shrunken average
    /// `epsbar_m`, which is the value that has converged.
    #[must_use]
    pub fn epsilon(&self) -> f64 {
        if self.frozen {
            rgsafemath_core::exp_certified(self.log_bar)
        } else {
            rgsafemath_core::exp_certified(self.log_eps)
        }
    }

    /// The shrunken average, whether or not adaptation has stopped.
    #[must_use]
    pub fn epsilon_bar(&self) -> f64 {
        rgsafemath_core::exp_certified(self.log_bar)
    }

    /// Target acceptance.
    #[must_use]
    pub fn target(&self) -> f64 {
        self.delta
    }

    /// Fold in one trajectory's acceptance statistic.
    ///
    /// A non-finite statistic is read as zero acceptance. A frozen adapter
    /// ignores the call.
    pub fn learn(&mut self, alpha: f64) {
        if self.frozen {
            return;
        }
        let acceptance = if alpha.is_finite() {
            alpha.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.counter += 1;
        let m = self.counter as f64;
        let eta = 1.0 / (m + self.t0);
        self.s = (1.0 - eta) * self.s + eta * (self.delta - acceptance);
        self.log_eps = self.mu - m.sqrt() * self.s / self.gamma;
        let w = rgsafemath_core::pow_certified(m, -self.kappa);
        self.log_bar = (1.0 - w) * self.log_bar + w * self.log_eps;
    }

    /// Stop adaptation and integrate with the shrunken average.
    ///
    /// A kernel that keeps learning is not Markov.
    pub fn freeze(&mut self) {
        self.frozen = true;
    }

    /// Whether [`freeze`](Self::freeze) has been called.
    #[must_use]
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Updates recorded so far.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.counter
    }

    /// Restart the recursion at the current step.
    ///
    /// Stan does this when the metric changes, because the step that hits the
    /// target under one metric is not the step that hits it under the next.
    pub fn restart(&mut self) {
        let eps = self.epsilon().max(f64::MIN_POSITIVE);
        self.mu = rgsafemath_core::ln_certified(10.0 * eps);
        self.s = 0.0;
        self.log_bar = rgsafemath_core::ln_certified(eps);
        self.log_eps = rgsafemath_core::ln_certified(eps);
        self.counter = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_converges_to_the_step_that_hits_the_target() {
        let want = -(0.8_f64).ln();
        let mut adapter = DualAverage::new(1.0).unwrap();
        for _ in 0..2000 {
            let alpha = (-adapter.epsilon()).exp();
            adapter.learn(alpha);
        }
        adapter.freeze();
        let got = adapter.epsilon();
        assert!(
            (got / want - 1.0).abs() < 0.05,
            "converged to {got}, wanted {want}"
        );
    }

    #[test]
    fn a_diverging_trajectory_shrinks_the_step() {
        let mut adapter = DualAverage::new(1.0).unwrap();
        for _ in 0..200 {
            adapter.learn(f64::NAN);
        }
        assert!(
            adapter.epsilon() < 0.05,
            "step stayed at {}",
            adapter.epsilon()
        );
    }

    #[test]
    fn freezing_stops_the_recursion() {
        let mut adapter = DualAverage::new(0.5).unwrap();
        for _ in 0..50 {
            adapter.learn(0.9);
        }
        adapter.freeze();
        let held = adapter.epsilon();
        assert_eq!(held, adapter.epsilon_bar());
        for _ in 0..50 {
            adapter.learn(0.1);
        }
        assert_eq!(adapter.epsilon(), held);
    }

    #[test]
    fn the_target_must_lie_between_zero_and_one() {
        let adapter = DualAverage::new(0.1).unwrap();
        assert!(adapter.clone().with_target(0.0).is_err());
        assert!(adapter.clone().with_target(1.0).is_err());
        assert!(adapter.with_target(0.65).is_ok());
    }

    #[test]
    fn a_changed_target_moves_the_next_step() {
        let mut plain = DualAverage::new(1.0).unwrap();
        let mut shifted = DualAverage::new(1.0).unwrap();
        shifted.set_constants(DualConstants::new(0.2, 0.05, 0.75, 10.0).unwrap());
        plain.learn(0.5);
        shifted.learn(0.5);
        assert!(
            shifted.epsilon() > plain.epsilon(),
            "lowering the target left the step at {} against {}",
            shifted.epsilon(),
            plain.epsilon()
        );
        assert!(DualConstants::new(f64::NAN, 0.05, 0.75, 10.0).is_err());
    }

    #[test]
    fn a_changed_gamma_moves_the_next_step() {
        let mut plain = DualAverage::new(1.0).unwrap();
        let mut stiff = DualAverage::new(1.0).unwrap();
        stiff.set_constants(DualConstants::new(0.8, 0.5, 0.75, 10.0).unwrap());
        plain.learn(0.1);
        stiff.learn(0.1);
        assert!(
            (stiff.epsilon() - plain.epsilon()).abs() > 1.0e-6,
            "gamma left both steps at {}",
            plain.epsilon()
        );
        assert!(DualConstants::new(0.8, 0.0, 0.75, 10.0).is_err());
        assert!(DualConstants::new(1.0, 0.05, 0.75, 10.0).is_err());
    }

    #[test]
    fn a_half_kappa_and_a_zero_offset_change_the_step() {
        let constants = DualConstants::new(0.8, 0.05, 0.5, 0.0).unwrap();
        assert_eq!(constants.kappa(), 0.5);
        assert_eq!(constants.t0(), 0.0);
        let mut edge = DualAverage::new(1.0).unwrap();
        let mut stan = DualAverage::new(1.0).unwrap();
        edge.set_constants(constants);
        edge.learn(0.2);
        stan.learn(0.2);
        assert!(
            (edge.epsilon() - stan.epsilon()).abs() > 1.0e-12,
            "kappa 0.5 and t0 0 left the step at {}",
            edge.epsilon()
        );
        assert!(DualConstants::new(0.8, 0.05, 0.0, 0.0).is_err());
        assert!(DualConstants::new(0.8, 0.05, 1.5, 0.0).is_err());
        assert!(DualConstants::new(0.8, 0.05, 0.75, -1.0).is_err());
    }
}
