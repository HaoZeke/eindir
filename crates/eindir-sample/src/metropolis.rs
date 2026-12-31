//! Metropolis-Hastings acceptance for a Hamiltonian proposal.
//!
//! The kernel proposes a point and accepts it with probability
//! `min(1, exp(-(H_new - H_old) / kT))`.
//! The same test is the accept/reject step of HMC and of generalized HMC
//! (Horowitz, Phys. Lett. B 268, 1991; Neal, Handbook of Markov Chain Monte
//! Carlo, 2011, ch. 5).

use rand::Rng;

use crate::error::Error;

/// Energy error, in units of `kT`, past which a trajectory is a divergence.
///
/// Stan's `max_deltaH_`, set to 1000 in `base_nuts`
/// (`stan/mcmc/hmc/nuts/base_nuts.hpp`). The test there is one-sided:
/// `(h - H0) > max_deltaH_`. [`EnergyCap::stan`] is that test.
/// A reversible integrator on a smooth target does not reach this.
/// A step that does is left out of the NUTS candidate.
pub const MAX_ENERGY_ERROR: f64 = 1000.0;

/// Which side of the energy error the divergence cap reads.
///
/// Stan's `base_nuts::build_tree` flags a divergence only when the
/// Hamiltonian increases by more than `max_deltaH_`
/// (Stan Development Team, `base_nuts.hpp`; the reference manual,
/// "HMC algorithm parameters"). Betancourt, arXiv:1701.02434 (2017),
/// treats a large energy error as the sign that the numerical trajectory
/// left the Hamiltonian flow. Hoffman and Gelman, JMLR 15 (2014), do not
/// set this number. Horowitz, Phys. Lett. B 268 (1991), defines the
/// partial refresh and the reversal, not an energy cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnergySide {
    /// `(H_new - H_old) / kT > threshold`. Stan's check.
    Increase,
    /// `|(H_new - H_old) / kT| > threshold`.
    ///
    /// A one-sided cap can accept a move whose energy error is a large
    /// decrease, when the trajectory starts far out in the tail. That move
    /// is as far off the Hamiltonian flow as a large increase, and it can
    /// strand a chain. With a shared step, one stranded chain out of four
    /// holds the mean acceptance at or below 0.75, and dual averaging toward
    /// a higher target then drives the step down without limit.
    Absolute,
}

/// Divergence cap: a threshold and which side of the energy error it reads.
///
/// A threshold of `+infinity` turns the cap off. A non-finite energy error
/// is still a divergence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyCap {
    threshold: f64,
    side: EnergySide,
}

impl EnergyCap {
    /// Stan's one-sided cap at [`MAX_ENERGY_ERROR`].
    #[must_use]
    pub fn stan() -> Self {
        Self {
            threshold: MAX_ENERGY_ERROR,
            side: EnergySide::Increase,
        }
    }

    /// A cap that accepts a positive finite threshold or `+infinity`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `threshold` is not positive, or is NaN, or is
    /// negative infinity.
    pub fn new(threshold: f64, side: EnergySide) -> Result<Self, Error> {
        if threshold.is_nan() || threshold <= 0.0 {
            return Err(Error::Invalid(
                "the energy error cap must be positive or +infinity",
            ));
        }
        Ok(Self { threshold, side })
    }

    /// Configured threshold. `+infinity` means the cap is off.
    #[must_use]
    pub fn threshold(self) -> f64 {
        self.threshold
    }

    /// Which side the cap reads.
    #[must_use]
    pub fn side(self) -> EnergySide {
        self.side
    }

    /// Whether `reduced = (H_new - H_old) / kT` is a divergence under this cap.
    #[must_use]
    pub fn exceeded(self, reduced: f64) -> bool {
        if !reduced.is_finite() {
            return true;
        }
        if self.threshold.is_infinite() {
            return false;
        }
        match self.side {
            EnergySide::Increase => reduced > self.threshold,
            EnergySide::Absolute => reduced.abs() > self.threshold,
        }
    }
}

/// Log acceptance probability `-(H_new - H_old) / kT`.
///
/// A non-finite difference or a temperature that is not positive yields
/// [`f64::NEG_INFINITY`], which [`accept`] rejects. The caller still counts
/// that proposal as a divergence when the energy itself was not finite.
#[must_use]
pub fn log_acceptance(energy_difference: f64, kt: f64) -> f64 {
    if energy_difference.is_finite() && kt.is_finite() && kt > 0.0 {
        -energy_difference / kt
    } else {
        f64::NEG_INFINITY
    }
}

/// Acceptance probability for an energy change `delta_e` at temperature `kt`.
///
/// A non-positive `delta_e`, including negative infinity, accepts. Every
/// other input is `exp_certified(-delta_e / kt)`, including a temperature
/// that is not positive.
#[must_use]
pub fn probability(delta_e: f64, kt: f64) -> f64 {
    if delta_e <= 0.0 {
        return 1.0;
    }
    let exponent = -delta_e / kt;
    rgsafemath_core::exp_certified(exponent)
}

/// `min(1, exp(log_alpha))`, or zero when `log_alpha` is not finite.
///
/// This is the acceptance statistic dual averaging consumes. It is the
/// probability, not the Bernoulli draw.
#[must_use]
pub fn acceptance_statistic(log_alpha: f64) -> f64 {
    if !log_alpha.is_finite() {
        return 0.0;
    }
    if log_alpha >= 0.0 {
        return 1.0;
    }
    rgsafemath_core::exp_certified(log_alpha)
}

/// Draw the accept/reject decision.
///
/// `log_alpha` is [`log_acceptance`]. A non-negative value accepts without
/// using `rng`, so a downhill move does not consume a random number.
pub fn accept<R: Rng + ?Sized>(log_alpha: f64, rng: &mut R) -> bool {
    if !log_alpha.is_finite() {
        return false;
    }
    if log_alpha >= 0.0 {
        return true;
    }
    rng.random::<f64>() < rgsafemath_core::exp_certified(log_alpha)
}

/// Check that a temperature can be used in the acceptance ratio.
///
/// # Errors
///
/// [`Error::Invalid`] when `kt` is not finite and positive.
pub fn check_temperature(kt: f64) -> Result<f64, Error> {
    if kt.is_finite() && kt > 0.0 {
        Ok(kt)
    } else {
        Err(Error::Invalid("kT must be finite and positive"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn a_downhill_move_is_certain() {
        let log_alpha = log_acceptance(-2.0, 1.0);
        assert!(log_alpha > 0.0);
        assert_eq!(acceptance_statistic(log_alpha), 1.0);
        let mut rng = StdRng::seed_from_u64(1);
        assert!(accept(log_alpha, &mut rng));
    }

    #[test]
    fn probability_keeps_a_downhill_infinity_and_a_bad_temperature() {
        assert_eq!(probability(f64::NEG_INFINITY, 1.0), 1.0);
        assert_eq!(probability(-1.0, 0.0), 1.0);
        assert_eq!(probability(1.0, 1.0), (-1.0f64).exp());
        assert!(probability(1.0, f64::NAN).is_nan());
        assert_eq!(probability(f64::INFINITY, 1.0), 0.0);
        let cold = probability(1.0, -1.0);
        assert!(cold > 1.0);
    }

    #[test]
    fn stan_reads_an_increase_and_infinity_is_no_cap() {
        let stan = EnergyCap::stan();
        assert!(!stan.exceeded(1000.0));
        assert!(stan.exceeded(1000.0 + f64::EPSILON * 1000.0));
        assert!(!stan.exceeded(-1.0e6));
        let absolute = EnergyCap::new(1000.0, EnergySide::Absolute).expect("absolute");
        assert!(absolute.exceeded(-1000.0 - 1.0));
        assert!(!absolute.exceeded(-1000.0));
        let open = EnergyCap::new(f64::INFINITY, EnergySide::Increase).expect("open");
        assert!(!open.exceeded(1.0e9));
        assert!(open.exceeded(f64::NAN));
        assert!(EnergyCap::new(0.0, EnergySide::Increase).is_err());
        assert!(EnergyCap::new(f64::NAN, EnergySide::Absolute).is_err());
        assert!(EnergyCap::new(f64::NEG_INFINITY, EnergySide::Increase).is_err());
    }

    #[test]
    fn a_non_finite_difference_is_rejected() {
        assert_eq!(log_acceptance(f64::NAN, 1.0), f64::NEG_INFINITY);
        assert_eq!(acceptance_statistic(f64::NAN), 0.0);
        let mut rng = StdRng::seed_from_u64(1);
        assert!(!accept(f64::NAN, &mut rng));
    }
}
