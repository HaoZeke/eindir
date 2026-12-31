//! Momentum on the whitened velocity.
//!
//! Gaussian momentum draws `v ~ N(0, kT I)`. The kinetic energy is
//! `|v|^2 / 2`, so the Hamiltonian `U(q) + |v|^2 / 2` has density
//! `exp(-(U + |v|^2 / 2) / kT)`.
//!
//! q-Gaussian momentum is the Tsallis kinetic energy used by anneal
//! (Tsallis, J. Stat. Phys. 52, 1988, doi:10.1007/BF01016429). Partial
//! refresh is defined for the Gaussian only: the Ornstein-Uhlenbeck map
//! preserves `N(0, kT I)` and no heavier tail.

use rand::Rng;
use rand_distr::{Distribution, Gamma, StandardNormal};

use crate::error::{Error, dot, positive};

/// One standard normal deviate.
///
/// The blanket implementation draws `rand_distr::StandardNormal` from any
/// [`Rng`]. A caller that already owns a stream, such as a Box-Muller pair,
/// implements this trait and passes that stream to the Ornstein-Uhlenbeck
/// step and to the colored-noise propagator.
pub trait UnitNormal {
    /// Draw one `N(0, 1)` sample.
    fn unit_normal(&mut self) -> f64;
}

impl<R: Rng + ?Sized> UnitNormal for R {
    fn unit_normal(&mut self) -> f64 {
        StandardNormal.sample(self)
    }
}

/// A caller-supplied stream of standard normals.
///
/// Pre-projected deviates go through this adapter. The Ornstein-Uhlenbeck
/// step draws only by [`UnitNormal`], so a second noise function is not needed.
pub struct FromFn<F>(pub F);

impl<F> UnitNormal for FromFn<F>
where
    F: FnMut() -> f64,
{
    fn unit_normal(&mut self) -> f64 {
        (self.0)()
    }
}

/// Which kinetic energy a kernel uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Draw {
    /// `v ~ N(0, kT I)`, `K = |v|^2 / 2`.
    Gaussian,
    /// Tsallis index `q` in `(1, 1 + 2/dim)`.
    ///
    /// `K = (kT / (q - 1)) log(1 + (q - 1) |v|^2 / (2 kT))`.
    /// As `q` approaches 1 this is `|v|^2 / 2`.
    QGaussian(f64),
}

impl Draw {
    /// Gaussian momentum.
    #[must_use]
    pub fn gaussian() -> Self {
        Self::Gaussian
    }

    /// q-Gaussian momentum with index `q > 1`.
    ///
    /// The dimension check `q < 1 + 2/dim` happens in [`sample_into`],
    /// because `dim` is a property of the chain.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `q` is not finite and greater than 1.
    pub fn q_gaussian(q: f64) -> Result<Self, Error> {
        if q.is_finite() && q > 1.0 {
            Ok(Self::QGaussian(q))
        } else {
            Err(Error::Invalid(
                "q-Gaussian momentum needs a finite index greater than 1",
            ))
        }
    }

    /// The Tsallis index, or `None` for the Gaussian.
    #[must_use]
    pub fn index(self) -> Option<f64> {
        match self {
            Self::Gaussian => None,
            Self::QGaussian(q) => Some(q),
        }
    }
}

/// Largest dimension at which `q` still gives a normalisable density.
///
/// The density integrates only for `q < 1 + 2/dim`, so
/// `dim <= floor(2/(q-1)) - 1` when `2/(q-1)` is not an integer, and one
/// less when it is.
#[must_use]
pub fn max_dimension(q: f64) -> Option<usize> {
    if !(q.is_finite() && q > 1.0) {
        return None;
    }
    let bound = 2.0 / (q - 1.0);
    let nearest = bound.round();
    let strict = if (bound - nearest).abs() <= 1e-12 * bound.abs().max(1.0) {
        nearest
    } else {
        bound.ceil()
    };
    Some((strict as usize).saturating_sub(1))
}

/// Draw a momentum into `v`.
///
/// # Errors
///
/// [`Error::Invalid`] when a q-Gaussian index is not normalisable in this
/// dimension, or when the Gamma shape is rejected by the generator.
pub fn sample_into<R: Rng + ?Sized>(
    draw: Draw,
    kt: f64,
    v: &mut [f64],
    rng: &mut R,
) -> Result<(), Error> {
    let kt = positive(kt, "kT must be finite and positive")?;
    match draw {
        Draw::Gaussian => {
            let scale = kt.sqrt();
            for slot in v.iter_mut() {
                let z: f64 = StandardNormal.sample(rng);
                *slot = scale * z;
            }
            Ok(())
        }
        Draw::QGaussian(q) => sample_q(q, kt, v, rng),
    }
}

fn sample_q<R: Rng + ?Sized>(q: f64, kt: f64, v: &mut [f64], rng: &mut R) -> Result<(), Error> {
    let dim = v.len();
    let alpha = 1.0 / (q - 1.0) - 0.5 * dim as f64;
    if !(alpha.is_finite() && alpha > 0.0) {
        return Err(Error::Invalid("q-Gaussian momentum needs q < 1 + 2/dim"));
    }
    let gamma = Gamma::new(alpha, 1.0)
        .map_err(|_| Error::Invalid("q-Gaussian momentum needs a positive Gamma shape"))?;
    let g = gamma.sample(rng).max(f64::MIN_POSITIVE);
    let scale = (kt / ((q - 1.0) * g)).sqrt();
    for slot in v.iter_mut() {
        let z: f64 = StandardNormal.sample(rng);
        *slot = scale * z;
    }
    Ok(())
}

/// Replace a fraction `alpha` of the Gaussian variance.
///
/// `v <- sqrt(1 - alpha) v + sqrt(alpha kT) z`, with `z ~ N(0, I)`.
/// `alpha = 0` leaves `v` unchanged. `alpha = 1` is a fresh draw.
/// This is the exact stationary map of the Ornstein-Uhlenbeck process
/// over an interval whose integrated friction satisfies
/// `alpha = 1 - exp(-2 gamma h)` (the refresh used by the plane sampler).
///
/// # Errors
///
/// [`Error::Invalid`] when `alpha` is outside `[0, 1]` or `kT` is not positive.
pub fn refresh<N: UnitNormal + ?Sized>(
    v: &mut [f64],
    kt: f64,
    alpha: f64,
    noise: &mut N,
) -> Result<(), Error> {
    let kt = positive(kt, "kT must be finite and positive")?;
    if !(alpha.is_finite() && (0.0..=1.0).contains(&alpha)) {
        return Err(Error::Invalid("momentum refresh must lie in [0, 1]"));
    }
    let keep = (1.0 - alpha).sqrt();
    let kick = (alpha * kt).sqrt();
    for slot in v.iter_mut() {
        *slot = keep * *slot + kick * noise.unit_normal();
    }
    Ok(())
}

/// `alpha = 1 - exp(-2 gamma h)` for a friction `gamma` and a step `h`.
///
/// # Errors
///
/// [`Error::Invalid`] when `gamma` is negative or either input is not finite.
pub fn refresh_from_friction(friction: f64, step: f64) -> Result<f64, Error> {
    if !(friction.is_finite() && friction >= 0.0 && step.is_finite() && step > 0.0) {
        return Err(Error::Invalid(
            "friction must be non-negative and the step positive",
        ));
    }
    let decay = rgsafemath_core::exp_certified(-2.0 * friction * step);
    Ok(1.0 - decay)
}

/// Kinetic energy `K(v)`.
///
/// # Errors
///
/// [`Error::NonFinite`] when the q-Gaussian argument of the logarithm is not
/// positive, which a kernel counts as a divergence.
pub fn kinetic(draw: Draw, v: &[f64], kt: f64) -> Result<f64, Error> {
    let kt = positive(kt, "kT must be finite and positive")?;
    let r2 = dot(v, v);
    match draw {
        Draw::Gaussian => Ok(0.5 * r2),
        Draw::QGaussian(q) => {
            let inside = 1.0 + 0.5 * (q - 1.0) * r2 / kt;
            if !(inside.is_finite() && inside > 0.0) {
                return Err(Error::NonFinite);
            }
            Ok((kt / (q - 1.0)) * rgsafemath_core::ln_certified(inside))
        }
    }
}

/// Write `dK/dv` into `out`.
///
/// For the Gaussian this is `v`. For the q-Gaussian it is `v` divided by
/// `1 + (q - 1) |v|^2 / (2 kT)`, which is parallel to `v`.
///
/// # Errors
///
/// [`Error::Dimension`] when the lengths differ, [`Error::NonFinite`] when
/// the q-Gaussian denominator is not finite and positive.
pub fn velocity(draw: Draw, v: &[f64], kt: f64, out: &mut [f64]) -> Result<(), Error> {
    crate::error::len_eq(v.len(), out.len())?;
    let kt = positive(kt, "kT must be finite and positive")?;
    match draw {
        Draw::Gaussian => {
            out.copy_from_slice(v);
            Ok(())
        }
        Draw::QGaussian(q) => {
            let r2 = dot(v, v);
            let denom = 1.0 + 0.5 * (q - 1.0) * r2 / kt;
            if !(denom.is_finite() && denom > 0.0) {
                return Err(Error::NonFinite);
            }
            for (slot, vi) in out.iter_mut().zip(v) {
                *slot = vi / denom;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn gaussian_kinetic_at_rest_is_zero() {
        let v = [0.0; 4];
        assert_eq!(kinetic(Draw::Gaussian, &v, 2.0).unwrap(), 0.0);
    }

    #[test]
    fn q_gaussian_matches_the_dimension_bound() {
        assert_eq!(max_dimension(1.5), Some(3));
        assert_eq!(max_dimension(1.2), Some(9));
    }

    /// `|v|^2` for `q = 1.3` in five dimensions follows a Student-t.
    ///
    /// `sample_q` draws a normal scale mixture. The Gamma shape is
    /// `1/(q - 1) - dim/2`. That mixture is a multivariate Student-t
    /// with `nu = 2/(q - 1) - dim` degrees of freedom and scale
    /// `kT / (1 - dim * (q - 1) / 2)` on each axis. At `kT = 1` the
    /// scale is 4 and `nu` is `5/3`. The threshold is the `0.999`
    /// quantile of `|v|^2`, so the exact tail is `0.001`. A normal
    /// draw of variance `kT` has no mass past this threshold in `f64`.
    /// A scale of 1 falls outside the same five-standard-error band.
    #[test]
    fn q_gaussian_tail_matches_the_student_t() {
        const Q: f64 = 1.3;
        const DIM: usize = 5;
        const KT: f64 = 1.0;
        const DRAWS: usize = 100_000;
        const THRESHOLD: f64 = 6.916_090_911_622_574e4;
        const TAIL: f64 = 0.001;
        let draw = Draw::q_gaussian(Q).expect("index");
        let mut rng = StdRng::seed_from_u64(90);
        let mut hits = 0usize;
        let mut velocity = [0.0; DIM];
        for _ in 0..DRAWS {
            sample_into(draw, KT, &mut velocity, &mut rng).expect("draw");
            let radius: f64 = velocity.iter().map(|component| component * component).sum();
            if radius > THRESHOLD {
                hits += 1;
            }
        }
        let fraction = hits as f64 / DRAWS as f64;
        let error = (TAIL * (1.0 - TAIL) / DRAWS as f64).sqrt();
        assert!(
            (fraction - TAIL).abs() <= 5.0 * error,
            "fraction {fraction} tail {TAIL} band {}",
            5.0 * error
        );
    }

    #[test]
    fn refresh_one_is_a_fresh_draw() {
        let mut rng = StdRng::seed_from_u64(3);
        let mut v = [10.0, -4.0];
        refresh(&mut v, 1.0, 1.0, &mut rng).unwrap();
        assert!(v.iter().all(|x| x.is_finite()));
        assert!(v[0].abs() < 8.0);
    }
}
