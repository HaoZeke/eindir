//! Maps from an unconstrained latent coordinate, with the log Jacobian.
//!
//! A lower bound, an upper bound, and a finite interval use the constraint
//! transforms in the Stan Reference Manual (Stan Development Team, "Variable
//! transforms"). The truncated-normal map sends a standard normal latent
//! through the truncated-normal quantile function, so the pushforward is
//! truncated normal.
//!
//! The log survival of the standard normal is
//! `log(erfcx(x / sqrt(2))) - x^2 / 2 - log(2)`, from
//! [`rgsafemath_core::erfcx_certified`]. Center and scale derivatives are
//! written with the Mills ratio `m(x) = (1 - Phi(x)) / phi(x)` and its
//! complement `1 - x m(x)`, which
//! [`rgsafemath_core::erfcx_deriv`] evaluates without subtracting the
//! asymptotic terms (Gordon, Annals of Mathematical Statistics 12, 1941).
//! The mean and variance of a truncated normal used by the tests are those
//! in Johnson, Kotz, and Balakrishnan, *Continuous Univariate Distributions*,
//! volume 1, Wiley (1994), section 13.10.

use rgsafemath_core::{
    erfcx_certified, erfcx_deriv, exp_certified, expm1_certified, fast_two_sum, ln_certified,
    ln_fast, ln1p_certified, log_add_exp_certified, log1mexp, normal_isf_certified,
    normal_quantile_certified, two_prod_fma, two_sum,
};

use crate::error::Error;

/// `0.5 * ln(pi / 2)`, so `m(x) = sqrt(pi / 2) * erfcx(x / sqrt(2))`.
const HALF_LN_PI_OVER_2: f64 = 0.225_791_352_644_727_4;
/// `0.5 * ln(2 * pi)`, the constant in `log phi`.
const HALF_LN_TWO_PI: f64 = 0.918_938_533_204_672_8;
/// `ln(sqrt(pi) / 2) = 0.5 * ln(pi) - ln(2)`.
///
/// `1 - x m(x) = -sqrt(pi) / 2 * erfcx'(x / sqrt(2))`.
const LN_SQRT_PI_OVER_2: f64 = -0.120_782_237_635_245_2;
/// `sqrt(pi / 2)`, so `m(x) = sqrt(pi / 2) * erfcx(x / sqrt(2))`.
const SQRT_PI_OVER_2: f64 = 1.253_314_137_315_500_3;
/// `sqrt(2 / pi) = 1 / sqrt(pi / 2)`.
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
/// Probabilities below this underflow to zero in binary64 once exponentiated.
const LOG_PROBABILITY_FLOOR: f64 = -690.0;

/// Image of one latent coordinate under a bound constraint.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ConstraintImage {
    /// Constrained value.
    pub value: f64,
    /// `log|dq/dz|`.
    pub log_abs_det: f64,
    /// Derivative of [`Self::log_abs_det`] with respect to the latent coordinate.
    pub log_abs_det_derivative: f64,
}

/// Lower bound, upper bound, or finite interval.
///
/// The latent coordinate is unconstrained. The formulas are the Stan
/// constraint transforms: `L + exp(z)`, `U - exp(z)`, and
/// `L + (U - L) inv_logit(z)`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ConstraintMap {
    kind: ConstraintKind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ConstraintKind {
    Lower(f64),
    Upper(f64),
    Interval { lower: f64, upper: f64 },
}

impl ConstraintMap {
    /// Map `z` onto `(bound, infinity)`.
    pub fn lower(bound: f64) -> Result<Self, Error> {
        finite_bound(bound)?;
        Ok(Self {
            kind: ConstraintKind::Lower(bound),
        })
    }

    /// Map `z` onto `(-infinity, bound)`.
    pub fn upper(bound: f64) -> Result<Self, Error> {
        finite_bound(bound)?;
        Ok(Self {
            kind: ConstraintKind::Upper(bound),
        })
    }

    /// Map `z` onto `(lower, upper)`.
    pub fn interval(lower: f64, upper: f64) -> Result<Self, Error> {
        finite_bound(lower)?;
        finite_bound(upper)?;
        if lower >= upper {
            return Err(Error::Invalid("lower bound is not below the upper bound"));
        }
        Ok(Self {
            kind: ConstraintKind::Interval { lower, upper },
        })
    }

    /// Constrained value, log absolute Jacobian, and its latent derivative.
    pub fn forward(&self, latent: f64) -> Result<ConstraintImage, Error> {
        if !latent.is_finite() {
            return Err(Error::NonFinite);
        }
        let image = match self.kind {
            ConstraintKind::Lower(bound) => {
                let value = bound + exp_certified(latent);
                // log|d(exp z)/dz| = z, and the derivative of that log is 1.
                ConstraintImage {
                    value,
                    log_abs_det: latent,
                    log_abs_det_derivative: 1.0,
                }
            }
            ConstraintKind::Upper(bound) => ConstraintImage {
                value: bound - exp_certified(latent),
                log_abs_det: latent,
                log_abs_det_derivative: 1.0,
            },
            ConstraintKind::Interval { lower, upper } => {
                let width = upper - lower;
                let log_abs_det = ln_certified(width) + latent - 2.0 * softplus(latent);
                ConstraintImage {
                    value: lower + width * sigmoid(latent),
                    log_abs_det,
                    log_abs_det_derivative: 1.0 - 2.0 * sigmoid(latent),
                }
            }
        };
        if !image.value.is_finite() || !image.log_abs_det.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(image)
    }

    /// Latent coordinate of a constrained value.
    pub fn inverse(&self, value: f64) -> Result<f64, Error> {
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
        let latent = match self.kind {
            ConstraintKind::Lower(bound) => {
                if value <= bound {
                    return Err(Error::Invalid("value is outside the support"));
                }
                ln_certified(value - bound)
            }
            ConstraintKind::Upper(bound) => {
                if value >= bound {
                    return Err(Error::Invalid("value is outside the support"));
                }
                ln_certified(bound - value)
            }
            ConstraintKind::Interval { lower, upper } => {
                if value <= lower || value >= upper {
                    return Err(Error::Invalid("value is outside the support"));
                }
                ln_certified(value - lower) - ln_certified(upper - value)
            }
        };
        if !latent.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(latent)
    }
}

/// Value and log absolute Jacobian, without parameter derivatives.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct TruncatedValue {
    /// Truncated-normal coordinate.
    pub value: f64,
    /// `log|dq/dz|`.
    pub log_abs_det: f64,
}

/// Image of a standard normal latent under a truncated normal map.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct TruncatedImage {
    /// Truncated-normal coordinate.
    pub value: f64,
    /// `log|dq/dz|`.
    pub log_abs_det: f64,
    /// `dq/dz`.
    pub d_value_d_latent: f64,
    /// `dq/d center`.
    pub d_value_d_center: f64,
    /// `dq/d scale`.
    pub d_value_d_scale: f64,
    /// Derivative of [`Self::log_abs_det`] in the latent coordinate.
    pub d_log_abs_det_d_latent: f64,
    /// Derivative of [`Self::log_abs_det`] in the center.
    pub d_log_abs_det_d_center: f64,
    /// Derivative of [`Self::log_abs_det`] in the scale.
    pub d_log_abs_det_d_scale: f64,
    /// Derivative of [`Self::value`] in a finite lower endpoint.
    ///
    /// Zero for an untruncated map, an upper truncation, and a two-sided truncation.
    pub d_value_d_lower: f64,
    /// Derivative of [`Self::log_abs_det`] in a finite lower endpoint.
    ///
    /// Zero for an untruncated map, an upper truncation, and a two-sided truncation.
    pub d_log_abs_det_d_lower: f64,
}

/// Cached normal tails of one standardized endpoint.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Endpoint {
    log_cdf: f64,
    log_sf: f64,
    /// Bits of `log_sf` below one unit in the last place.
    log_sf_lo: f64,
    /// `log m(x)` at a lower endpoint, or `log m(-x)` at an upper endpoint.
    log_mills: f64,
    /// `log(1 - x m(x))` at the same argument as [`Self::log_mills`].
    log_gap: f64,
}

/// Inverse-CDF map from a standard normal to a truncated normal.
///
/// `z` is standard normal. The constrained draw is
/// `center + scale * Phi^{-1}(Phi(alpha) + Phi(z) (Phi(beta) - Phi(alpha)))`,
/// with standardized truncation points `alpha` and `beta`. A missing endpoint
/// is an infinite one. With no endpoints the map is `center + scale * z`.
///
/// Tails that depend only on the center, the scale, and the endpoints are
/// stored on the value. [`Self::forward_value`] skips every derivative.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct TruncatedNormal {
    center: f64,
    scale: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    alpha: f64,
    beta: f64,
    log_delta: f64,
    /// Bits of `log_delta` below one unit in the last place, from the split square.
    log_delta_lo: f64,
    lower_tail: Endpoint,
    upper_tail: Endpoint,
}

impl TruncatedNormal {
    /// Untruncated normal `center + scale * z`.
    pub fn new(center: f64, scale: f64) -> Result<Self, Error> {
        Self::assemble(center, scale, None, None)
    }

    /// Left-truncated normal, support `(lower, infinity)`.
    pub fn lower(center: f64, scale: f64, lower: f64) -> Result<Self, Error> {
        finite_bound(lower)?;
        Self::assemble(center, scale, Some(lower), None)
    }

    /// Right-truncated normal, support `(-infinity, upper)`.
    pub fn upper(center: f64, scale: f64, upper: f64) -> Result<Self, Error> {
        finite_bound(upper)?;
        Self::assemble(center, scale, None, Some(upper))
    }

    /// Two-sided truncated normal, support `(lower, upper)`.
    pub fn interval(center: f64, scale: f64, lower: f64, upper: f64) -> Result<Self, Error> {
        finite_bound(lower)?;
        finite_bound(upper)?;
        if lower >= upper {
            return Err(Error::Invalid("lower bound is not below the upper bound"));
        }
        Self::assemble(center, scale, Some(lower), Some(upper))
    }

    /// Replace the center.
    pub fn with_center(self, center: f64) -> Result<Self, Error> {
        Self::assemble(center, self.scale, self.lower, self.upper)
    }

    /// Replace the scale. The scale must be finite and positive.
    pub fn with_scale(self, scale: f64) -> Result<Self, Error> {
        Self::assemble(self.center, scale, self.lower, self.upper)
    }

    /// Replace the lower endpoint. `None` removes it.
    pub fn with_lower(self, lower: Option<f64>) -> Result<Self, Error> {
        if let Some(bound) = lower {
            finite_bound(bound)?;
        }
        Self::assemble(self.center, self.scale, lower, self.upper)
    }

    /// Replace the upper endpoint. `None` removes it.
    pub fn with_upper(self, upper: Option<f64>) -> Result<Self, Error> {
        if let Some(bound) = upper {
            finite_bound(bound)?;
        }
        Self::assemble(self.center, self.scale, self.lower, upper)
    }

    /// Location of the untruncated normal.
    #[must_use]
    pub fn center(&self) -> f64 {
        self.center
    }

    /// Scale of the untruncated normal.
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Constrained value and log absolute Jacobian.
    ///
    /// Derivatives are not formed. Endpoint tails are the cached ones.
    pub fn forward_value(&self, latent: f64) -> Result<TruncatedValue, Error> {
        let placed = self.place(latent)?;
        Ok(TruncatedValue {
            value: placed.value,
            log_abs_det: placed.log_abs_det,
        })
    }

    /// Constrained value and the derivatives named on [`TruncatedImage`].
    pub fn forward(&self, latent: f64) -> Result<TruncatedImage, Error> {
        let placed = self.place(latent)?;
        if self.lower.is_none() && self.upper.is_none() {
            return Ok(untruncated(self.center, self.scale, latent));
        }
        let slopes = derivatives(self, latent, &placed)?;
        let image = TruncatedImage {
            value: placed.value,
            log_abs_det: placed.log_abs_det,
            d_value_d_latent: exp_signed(placed.log_abs_det),
            d_value_d_center: slopes.d_value_d_center,
            d_value_d_scale: slopes.d_value_d_scale,
            d_log_abs_det_d_latent: slopes.d_log_abs_det_d_latent,
            d_log_abs_det_d_center: slopes.d_log_abs_det_d_center,
            d_log_abs_det_d_scale: slopes.d_log_abs_det_d_scale,
            d_value_d_lower: slopes.d_value_d_lower,
            d_log_abs_det_d_lower: slopes.d_log_abs_det_d_lower,
        };
        if !image.d_value_d_latent.is_finite()
            || !image.d_value_d_center.is_finite()
            || !image.d_value_d_scale.is_finite()
            || !image.d_log_abs_det_d_latent.is_finite()
            || !image.d_log_abs_det_d_center.is_finite()
            || !image.d_log_abs_det_d_scale.is_finite()
            || !image.d_value_d_lower.is_finite()
            || !image.d_log_abs_det_d_lower.is_finite()
        {
            return Err(Error::NonFinite);
        }
        Ok(image)
    }

    /// Standard normal latent of a truncated-normal coordinate.
    pub fn inverse(&self, value: f64) -> Result<f64, Error> {
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
        if let Some(lower) = self.lower
            && value <= lower
        {
            return Err(Error::Invalid("value is outside the support"));
        }
        if let Some(upper) = self.upper
            && value >= upper
        {
            return Err(Error::Invalid("value is outside the support"));
        }
        if self.lower.is_none() && self.upper.is_none() {
            return Ok((value - self.center) / self.scale);
        }
        let y = (value - self.center) / self.scale;
        let log_gap_low = log_normal_interval(self.alpha, y)?;
        let log_gap_high = log_normal_interval(y, self.beta)?;
        let (latent, _) =
            quantile_from_log_tails(log_gap_low - self.log_delta, log_gap_high - self.log_delta);
        if !latent.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(latent)
    }

    fn assemble(
        center: f64,
        scale: f64,
        lower: Option<f64>,
        upper: Option<f64>,
    ) -> Result<Self, Error> {
        if !center.is_finite() {
            return Err(Error::NonFinite);
        }
        if !(scale.is_finite() && scale > 0.0) {
            return Err(Error::Invalid(
                "truncated normal scale must be finite and positive",
            ));
        }
        if let (Some(lower), Some(upper)) = (lower, upper)
            && lower >= upper
        {
            return Err(Error::Invalid("lower bound is not below the upper bound"));
        }
        let alpha = match lower {
            Some(bound) => (bound - center) / scale,
            None => f64::NEG_INFINITY,
        };
        let beta = match upper {
            Some(bound) => (bound - center) / scale,
            None => f64::INFINITY,
        };
        let (lower_tail, upper_tail, log_delta, log_delta_lo) =
            if lower.is_none() && upper.is_none() {
                (Endpoint::lower(alpha), Endpoint::upper(beta), 0.0, 0.0)
            } else if upper.is_none() {
                // One positive scaled-complement evaluation fills the lower tail and the mass.
                let (tail, mass_head, mass_lo) = Endpoint::lower_mass(alpha);
                (tail, Endpoint::upper(beta), mass_head, mass_lo)
            } else if lower.is_none() {
                let tail = Endpoint::upper(beta);
                let (mass_head, mass_lo) = log_normal_interval_split(alpha, beta)?;
                (Endpoint::lower(alpha), tail, mass_head, mass_lo)
            } else {
                let (mass_head, mass_lo) = log_normal_interval_split(alpha, beta)?;
                (
                    Endpoint::lower(alpha),
                    Endpoint::upper(beta),
                    mass_head,
                    mass_lo,
                )
            };
        Ok(Self {
            center,
            scale,
            lower,
            upper,
            alpha,
            beta,
            log_delta,
            log_delta_lo,
            lower_tail,
            upper_tail,
        })
    }

    fn place(&self, latent: f64) -> Result<Placed, Error> {
        if !latent.is_finite() {
            return Err(Error::NonFinite);
        }
        if !self.log_delta.is_finite() {
            return Err(Error::Invalid(
                "truncation interval has no probability under the normal scale",
            ));
        }
        if self.lower.is_none() && self.upper.is_none() {
            let image = untruncated(self.center, self.scale, latent);
            return Ok(Placed {
                value: image.value,
                log_abs_det: image.log_abs_det,
                y: latent,
                y_lo: 0.0,
                slope: 0.0,
                log_cdf_z: 0.0,
                log_sf_z: 0.0,
                log_sf_z_lo: 0.0,
            });
        }
        let (log_cdf_z, log_sf_z, log_sf_z_lo) = log_tails_split(latent);
        let (y, y_lo) = if self.upper.is_none() {
            refine_lower_parts(
                self.alpha,
                latent,
                self.lower_tail.log_mills,
                (self.lower_tail.log_sf, self.lower_tail.log_sf_lo),
                log_cdf_z,
                (log_sf_z, log_sf_z_lo),
            )
        } else if self.lower.is_none() {
            let (reflected, reflected_lo) = refine_lower(-self.beta, -latent);
            fast_two_sum(-reflected, -reflected_lo)
        } else {
            let log_w = log_add_exp_certified(
                log_sf_z + self.lower_tail.log_cdf,
                log_cdf_z + self.upper_tail.log_cdf,
            );
            let first_head = log_sf_z + self.lower_tail.log_sf;
            let second = log_cdf_z + self.upper_tail.log_sf;
            let (log_one_minus, log_one_lo) = if second < first_head - 40.0 {
                let (sum, err) = two_sum(log_sf_z, self.lower_tail.log_sf);
                let low = err + log_sf_z_lo + self.lower_tail.log_sf_lo;
                two_sum(sum, low)
            } else {
                (log_add_exp_certified(first_head, second), 0.0)
            };
            quantile_from_log_tails_lo(log_w, log_one_minus, log_one_lo)
        };
        let (y_head, y_err) = project_unit(y, y_lo, self.alpha, self.beta);
        let slope = self.slope(latent, y_head, y_err);
        let log_abs_det = ln_fast(self.scale) + slope;
        let (scaled, scaled_err) = two_prod_fma(self.scale, y_head);
        let (sum, sum_err) = two_sum(self.center, scaled);
        let value = clamp_closed(
            sum + sum_err + scaled_err + self.scale * y_err,
            self.lower,
            self.upper,
        );
        if !value.is_finite() || !log_abs_det.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(Placed {
            value,
            log_abs_det,
            y: y_head,
            y_lo: y_err,
            slope,
            log_cdf_z,
            log_sf_z,
            log_sf_z_lo,
        })
    }

    fn slope(&self, latent: f64, y: f64, y_lo: f64) -> f64 {
        // One sided: the Mills difference is the derivative the grid checks.
        // The mass-plus-square form is the same identity and loses a bit
        // when the bound moves.
        if self.upper.is_none() {
            return log_mills_difference(y, y_lo, latent);
        }
        if self.lower.is_none() {
            return log_mills_difference(-y, -y_lo, -latent);
        }
        let (gap, gap_lo) = half_square_difference(y, y_lo, latent, 0.0);
        let (sum, err) = two_sum(self.log_delta, gap);
        let (total, total_lo) = two_sum(sum, err + self.log_delta_lo + gap_lo);
        total + total_lo
    }
}

struct Placed {
    value: f64,
    log_abs_det: f64,
    y: f64,
    y_lo: f64,
    slope: f64,
    log_cdf_z: f64,
    log_sf_z: f64,
    log_sf_z_lo: f64,
}

struct Slopes {
    d_value_d_center: f64,
    d_value_d_scale: f64,
    d_log_abs_det_d_latent: f64,
    d_log_abs_det_d_center: f64,
    d_log_abs_det_d_scale: f64,
    d_value_d_lower: f64,
    d_log_abs_det_d_lower: f64,
}

fn derivatives(map: &TruncatedNormal, latent: f64, placed: &Placed) -> Result<Slopes, Error> {
    let d_log_abs_det_d_latent =
        log_jacobian_latent_derivative(placed.y, placed.y_lo, latent, placed.slope);
    if map.upper.is_none() {
        return Ok(lower_slopes(map, placed, d_log_abs_det_d_latent));
    }
    if map.lower.is_none() {
        return Ok(upper_slopes(map, placed, d_log_abs_det_d_latent));
    }
    Ok(two_sided_slopes(map, placed, d_log_abs_det_d_latent))
}

/// Lower truncation: `sf(y) = sf(alpha) sf(z)`, so `A = m(y) / m(alpha)`.
fn lower_slopes(map: &TruncatedNormal, placed: &Placed, d_log_latent: f64) -> Slopes {
    let delta = split_difference(placed.y, placed.y_lo, map.alpha);
    // `log(m(y) / m(alpha)) = log sf(z) + (y^2 - alpha^2) / 2`.
    // Near the endpoint the Taylor step in the cached Mills terms is steadier.
    let log_ratio = if delta.abs() < 1.0e-3 {
        mills_log_increment(
            map.alpha,
            map.lower_tail.log_mills,
            map.lower_tail.log_gap,
            delta,
        )
    } else {
        let (gap, gap_lo) = half_square_difference(placed.y, placed.y_lo, map.alpha, 0.0);
        let (sum, err) = two_sum(gap, placed.log_sf_z);
        sum + err + gap_lo + placed.log_sf_z_lo
    };
    let special = log_ratio.abs() < 1.0e-8 && placed.log_cdf_z < -8.0;
    let d_center = if special {
        exp_signed(map.lower_tail.log_gap + placed.log_cdf_z)
    } else {
        -expm1_certified(log_ratio)
    };
    let d_scale = delta + map.alpha * d_center;
    // `dx/dL = m(y) / m(alpha)`, and `d(log|J|)/dL = -d(log|J|)/d center`.
    let d_value_d_lower = if special {
        1.0 - d_center
    } else {
        exp_signed(log_ratio)
    };
    let d_log_center = lower_log_center(map, placed, d_value_d_lower);
    Slopes {
        d_value_d_center: d_center,
        d_value_d_scale: d_scale,
        d_log_abs_det_d_latent: d_log_latent,
        d_log_abs_det_d_center: d_log_center,
        d_log_abs_det_d_scale: map.scale.recip() + map.alpha * d_log_center,
        d_value_d_lower,
        d_log_abs_det_d_lower: -d_log_center,
    }
}

/// `g(y) / (m(alpha) scale) = (1/m(alpha) - y m(y) / m(alpha)) / scale`.
///
/// The two terms stay in linear space while their difference keeps four
/// decimals. Closer than that, the complement `1 - y m(y)` is formed from
/// `erfcx'`.
fn lower_log_center(map: &TruncatedNormal, placed: &Placed, d_value_d_lower: f64) -> f64 {
    let y = placed.y + placed.y_lo;
    let hazard = exp_signed(-map.lower_tail.log_mills);
    let product = y * d_value_d_lower;
    let diff = hazard - product;
    let magnitude = hazard.abs().max(product.abs());
    if magnitude == 0.0 || diff.abs() >= 1.0e-4 * magnitude {
        diff / map.scale
    } else {
        ratio_of_gap(placed.y, placed.y_lo, map.lower_tail.log_mills, map.scale)
    }
}

/// Upper truncation is the lower truncation of the reflected coordinate.
fn upper_slopes(map: &TruncatedNormal, placed: &Placed, d_log_latent: f64) -> Slopes {
    let delta = split_difference(placed.y, placed.y_lo, map.beta);
    let log_ratio = log_mills_delta(-map.beta, -delta);
    let d_center = one_minus_ratio(log_ratio, -map.beta, placed.log_sf_z);
    let d_scale = delta + map.beta * d_center;
    let d_log_center = -ratio_of_gap(-placed.y, -placed.y_lo, map.upper_tail.log_mills, map.scale);
    Slopes {
        d_value_d_center: d_center,
        d_value_d_scale: d_scale,
        d_log_abs_det_d_latent: d_log_latent,
        d_log_abs_det_d_center: d_log_center,
        d_log_abs_det_d_scale: map.scale.recip() + map.beta * d_log_center,
        d_value_d_lower: 0.0,
        d_log_abs_det_d_lower: 0.0,
    }
}

fn two_sided_slopes(map: &TruncatedNormal, placed: &Placed, d_log_latent: f64) -> Slopes {
    let log_a = placed.log_sf_z + half_cross(placed.y, placed.y_lo, map.alpha);
    let log_b = placed.log_cdf_z + half_cross(placed.y, placed.y_lo, map.beta);
    let log_r = log_add_exp_certified(log_a, log_b);
    let d_center = -expm1_certified(log_r);
    let one_minus_a = -expm1_certified(log_a);
    let weight_b = exp_signed(log_b);
    let d_scale = split_difference(placed.y, placed.y_lo, map.alpha) + map.alpha * one_minus_a
        - map.beta * weight_b;
    let phi_alpha = phi_over_mass(map.alpha, map.log_delta, map.log_delta_lo);
    let phi_beta = phi_over_mass(map.beta, map.log_delta, map.log_delta_lo);
    let density = exp_signed(log_r);
    let y = placed.y + placed.y_lo;
    let center_bracket = (phi_alpha - phi_beta) - y * density;
    let d_log_center = center_bracket / map.scale;
    let scale_bracket = 1.0 + map.alpha * phi_alpha - map.beta * phi_beta + y * (d_scale - y);
    Slopes {
        d_value_d_center: d_center,
        d_value_d_scale: d_scale,
        d_log_abs_det_d_latent: d_log_latent,
        d_log_abs_det_d_center: d_log_center,
        d_log_abs_det_d_scale: scale_bracket / map.scale,
        d_value_d_lower: 0.0,
        d_log_abs_det_d_lower: 0.0,
    }
}

impl Endpoint {
    fn lower(alpha: f64) -> Self {
        Self::lower_mass(alpha).0
    }

    /// Lower-endpoint record and the split log mass `log sf(alpha)`.
    fn lower_mass(alpha: f64) -> (Self, f64, f64) {
        if alpha == f64::NEG_INFINITY {
            return (
                Self {
                    log_cdf: f64::NEG_INFINITY,
                    log_sf: 0.0,
                    log_sf_lo: 0.0,
                    log_mills: 0.0,
                    log_gap: 0.0,
                },
                0.0,
                0.0,
            );
        }
        if alpha == 0.0 {
            return (
                Self {
                    log_cdf: -std::f64::consts::LN_2,
                    log_sf: -std::f64::consts::LN_2,
                    log_sf_lo: 0.0,
                    log_mills: HALF_LN_PI_OVER_2,
                    log_gap: 0.0,
                },
                -std::f64::consts::LN_2,
                0.0,
            );
        }
        if alpha > 0.0 {
            let t = alpha * std::f64::consts::FRAC_1_SQRT_2;
            let scaled = erfcx_certified(t);
            let (head, low) = log_sf_nonneg_from_erfcx(alpha, scaled);
            let log_sf = head + low;
            let kept = if log_sf == head { low } else { 0.0 };
            let log_mills = ln_fast(scaled) + HALF_LN_PI_OVER_2;
            let slope = erfcx_deriv(t, scaled);
            let log_gap = if slope.is_finite() && slope < 0.0 {
                ln_fast(-slope) + LN_SQRT_PI_OVER_2
            } else {
                f64::NEG_INFINITY
            };
            return (
                Self {
                    log_cdf: log1mexp(-log_sf),
                    log_sf,
                    log_sf_lo: kept,
                    log_mills,
                    log_gap,
                },
                head,
                low,
            );
        }
        // `alpha < 0`: one right-tail evaluation. `log m(alpha) = log sf(alpha) + alpha^2/2 + log sqrt(2 pi)`.
        let ax = -alpha;
        let t = ax * std::f64::consts::FRAC_1_SQRT_2;
        let scaled = erfcx_certified(t);
        let (head, low) = log_sf_nonneg_from_erfcx(ax, scaled);
        let log_cdf = head + low;
        let log_sf = log1mexp(-log_cdf);
        let log_mills = mills_from_survival(alpha, log_sf);
        let log_gap = gap_from_mills_negative(alpha, log_mills);
        (
            Self {
                log_cdf,
                log_sf,
                log_sf_lo: 0.0,
                log_mills,
                log_gap,
            },
            log_sf,
            0.0,
        )
    }

    fn upper(beta: f64) -> Self {
        if beta == f64::INFINITY {
            return Self {
                log_cdf: 0.0,
                log_sf: f64::NEG_INFINITY,
                log_sf_lo: 0.0,
                log_mills: 0.0,
                log_gap: 0.0,
            };
        }
        let (log_cdf, log_sf, log_sf_lo) = log_tails_split(beta);
        let argument = -beta;
        Self {
            log_cdf,
            log_sf,
            log_sf_lo,
            log_mills: log_mills(argument),
            log_gap: log_gap(argument),
        }
    }
}

fn untruncated(center: f64, scale: f64, latent: f64) -> TruncatedImage {
    TruncatedImage {
        value: center + scale * latent,
        log_abs_det: ln_fast(scale),
        d_value_d_latent: scale,
        d_value_d_center: 1.0,
        d_value_d_scale: latent,
        d_log_abs_det_d_latent: 0.0,
        d_log_abs_det_d_center: 0.0,
        d_log_abs_det_d_scale: scale.recip(),
        d_value_d_lower: 0.0,
        d_log_abs_det_d_lower: 0.0,
    }
}

fn finite_bound(bound: f64) -> Result<(), Error> {
    if bound.is_finite() {
        Ok(())
    } else {
        Err(Error::NonFinite)
    }
}

fn clamp_closed(value: f64, lower: Option<f64>, upper: Option<f64>) -> f64 {
    let mut value = value;
    if let Some(lower) = lower
        && value < lower
    {
        value = lower;
    }
    if let Some(upper) = upper
        && value > upper
    {
        value = upper;
    }
    value
}

fn project_unit(y: f64, y_lo: f64, alpha: f64, beta: f64) -> (f64, f64) {
    let (head, err) = two_sum(y, y_lo);
    if head < alpha {
        (alpha, 0.0)
    } else if head > beta {
        (beta, 0.0)
    } else {
        (head, err)
    }
}

/// `log Phi(x)`, `log(1 - Phi(x))`, and the low word of the survival.
fn log_tails_split(x: f64) -> (f64, f64, f64) {
    if x == f64::INFINITY {
        return (0.0, f64::NEG_INFINITY, 0.0);
    }
    if x == f64::NEG_INFINITY {
        return (f64::NEG_INFINITY, 0.0, 0.0);
    }
    if x >= 0.0 {
        let (head, low) = log_sf_nonneg_split(x);
        let log_sf = head + low;
        let kept = if log_sf == head { low } else { 0.0 };
        (log1mexp(-log_sf), log_sf, kept)
    } else {
        let (head, low) = log_sf_nonneg_split(-x);
        let log_cdf = head + low;
        (log_cdf, log1mexp(-log_cdf), 0.0)
    }
}

/// `log(1 - Phi(x))` for `x >= 0`, with the square split by an error-free product.
fn log_sf_nonneg(x: f64) -> f64 {
    let (sum, err) = log_sf_nonneg_split(x);
    sum + err
}

/// Head and tail of `log(1 - Phi(x))` from a scaled complement `erfcx(x / sqrt(2))`.
fn log_sf_nonneg_from_erfcx(x: f64, scaled: f64) -> (f64, f64) {
    let (quad, quad_err) = two_prod_fma(x, x);
    let mild = ln_fast(scaled) - std::f64::consts::LN_2 - 0.5 * quad_err;
    two_sum(mild, -0.5 * quad)
}

/// Head and tail of `log(1 - Phi(x))`. Their sum is exact for the split square.
fn log_sf_nonneg_split(x: f64) -> (f64, f64) {
    if x == 0.0 {
        return (-std::f64::consts::LN_2, 0.0);
    }
    let t = x * std::f64::consts::FRAC_1_SQRT_2;
    log_sf_nonneg_from_erfcx(x, erfcx_certified(t))
}

fn log_sf(x: f64) -> f64 {
    let (head, low) = log_sf_split(x);
    head + low
}

/// `log(1 - Phi(x))` split into a head and a low word.
fn log_sf_split(x: f64) -> (f64, f64) {
    if x >= 0.0 {
        log_sf_nonneg_split(x)
    } else if x == f64::NEG_INFINITY {
        (0.0, 0.0)
    } else {
        (log1mexp(-log_sf_nonneg(-x)), 0.0)
    }
}

fn log_cdf(x: f64) -> f64 {
    log_sf(-x)
}

/// `log(Phi(high) - Phi(low))` and the bits below its rounded value.
///
/// A far second endpoint does not change the first forty nats, so the split
/// square of the nearer tail is kept. That residual is what a slope of a few
/// tenths needs after cancelling two squares of several hundred.
fn log_normal_interval_split(low: f64, high: f64) -> Result<(f64, f64), Error> {
    let (head, low_word) = if low >= 0.0 {
        let (head, low_word) = log_sf_nonneg_split(low);
        if high.is_finite() {
            let other = log_sf(high);
            if other < head - 40.0 {
                (head, low_word)
            } else {
                (log_sub_exp(head + low_word, other), 0.0)
            }
        } else {
            (head, low_word)
        }
    } else if high <= 0.0 {
        let (head, low_word) = log_sf_nonneg_split(-high);
        if low.is_finite() {
            let other = log_sf(-low);
            if other < head - 40.0 {
                (head, low_word)
            } else {
                (log_sub_exp(head + low_word, other), 0.0)
            }
        } else {
            (head, low_word)
        }
    } else {
        (log_normal_interval(low, high)?, 0.0)
    };
    if head.is_finite() {
        Ok((head, low_word))
    } else {
        Err(Error::Invalid(
            "truncation interval has no probability under the normal scale",
        ))
    }
}

/// `log(Phi(high) - Phi(low))`. Infinite endpoints are allowed.
fn log_normal_interval(low: f64, high: f64) -> Result<f64, Error> {
    let log_gap = if low == f64::NEG_INFINITY && high == f64::INFINITY {
        0.0
    } else if low == f64::NEG_INFINITY {
        log_cdf(high)
    } else if high == f64::INFINITY {
        log_sf(low)
    } else if low >= 0.0 {
        log_sub_exp(log_sf(low), log_sf(high))
    } else if high <= 0.0 {
        log_sub_exp(log_cdf(high), log_cdf(low))
    } else {
        let gap = rgsafemath_core::normal_cdf_certified(high)
            - rgsafemath_core::normal_cdf_certified(low);
        ln_fast(gap)
    };
    if log_gap.is_finite() {
        Ok(log_gap)
    } else {
        Err(Error::Invalid(
            "truncation interval has no probability under the normal scale",
        ))
    }
}

/// `log m(x)` with `m(x) = (1 - Phi(x)) / phi(x)`.
fn log_mills(x: f64) -> f64 {
    if x == f64::INFINITY {
        return f64::NEG_INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return f64::INFINITY;
    }
    if x >= 0.0 {
        let t = x * std::f64::consts::FRAC_1_SQRT_2;
        return ln_fast(erfcx_certified(t)) + HALF_LN_PI_OVER_2;
    }
    let t = x * std::f64::consts::FRAC_1_SQRT_2;
    let scaled = erfcx_certified(t);
    if scaled.is_finite() {
        return ln_fast(scaled) + HALF_LN_PI_OVER_2;
    }
    // `m(x) = sf(x) / phi(x)` and `sf(x)` is one minus a tiny left tail.
    let (quad, quad_err) = two_prod_fma(x, x);
    let mild = log_sf(x) + HALF_LN_TWO_PI + 0.5 * quad_err;
    let (sum, err) = two_sum(mild, 0.5 * quad);
    sum + err
}

/// `log(1 - x m(x))`. The complement is positive for every finite `x`.
fn log_gap(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    if x > 0.0 {
        let t = x * std::f64::consts::FRAC_1_SQRT_2;
        let scaled = erfcx_certified(t);
        let slope = erfcx_deriv(t, scaled);
        return ln_fast(-slope) + LN_SQRT_PI_OVER_2;
    }
    // `1 - x m(x) = 1 + |x| m(x)` when `x < 0`.
    let log_term = ln_fast(-x) + log_mills(x);
    if log_term > 40.0 {
        log_term + ln1p_certified(exp_certified(-log_term))
    } else {
        log_add_exp_certified(0.0, log_term)
    }
}

/// Four terms of `log m(origin + delta) - log m(origin)` for a small step.
fn mills_log_increment(origin: f64, log_m: f64, log_g: f64, delta: f64) -> f64 {
    if delta == 0.0 {
        return 0.0;
    }
    let log_r = log_g - log_m;
    let r = exp_signed(log_r);
    let d1 = -r;
    let d2 = 1.0 - origin * r - r * r;
    let r_prime = -d2;
    let d3 = -r - origin * r_prime - 2.0 * r * r_prime;
    let r_second = r + (origin + 2.0 * r) * r_prime;
    let d4 = -r_prime - (r_prime + origin * r_second) - 2.0 * (r_prime * r_prime + r * r_second);
    delta * (d1 + delta * (d2 * 0.5 + delta * (d3 / 6.0 + delta * d4 / 24.0)))
}

/// `log m(origin + delta) - log m(origin)`.
fn log_mills_difference(y: f64, y_lo: f64, other: f64) -> f64 {
    let delta = split_difference(y, y_lo, other);
    log_mills_delta(other, delta)
}

fn log_mills_delta(origin: f64, delta: f64) -> f64 {
    if delta == 0.0 {
        return 0.0;
    }
    if delta.abs() < 1.0e-3 {
        return mills_log_increment(origin, log_mills(origin), log_gap(origin), delta);
    }
    log_mills(origin + delta) - log_mills(origin)
}

/// `1 - m(y) / m(bound)` , including a tail that is far below one ulp of `bound`.
fn one_minus_ratio(log_ratio: f64, bound: f64, log_small_tail: f64) -> f64 {
    if log_ratio.abs() < 1.0e-8 && log_small_tail < -8.0 {
        // `1 - A = g(bound) * tail` once `y` has collapsed onto the endpoint.
        return exp_signed(log_gap(bound) + log_small_tail);
    }
    -expm1_certified(log_ratio)
}

/// `g(y) / (m(bound) * scale)`, positive.
fn ratio_of_gap(y: f64, y_lo: f64, log_mills_bound: f64, scale: f64) -> f64 {
    let point = y + y_lo;
    exp_signed(log_gap(point) - log_mills_bound - ln_fast(scale))
}

fn split_difference(y: f64, y_lo: f64, bound: f64) -> f64 {
    if !bound.is_finite() {
        return y + y_lo;
    }
    let (head, err) = two_sum(y, -bound);
    head + (err + y_lo)
}

/// `0.5 * ((y + y_lo)^2 - bound^2)`.
fn half_cross(y: f64, y_lo: f64, bound: f64) -> f64 {
    if !bound.is_finite() {
        return 0.0;
    }
    let (diff, diff_err) = two_sum(y, -bound);
    let (sum, sum_err) = two_sum(y, bound);
    let (prod, prod_err) = two_prod_fma(diff, sum);
    let cross = diff * sum_err + sum * diff_err;
    let half = 0.5 * prod;
    let half_err = 0.5 * (prod_err + cross);
    let (total, total_err) = two_sum(half, y * y_lo);
    total + half_err + total_err + y_lo * diff
}

/// `0.5 * ((left + left_lo)^2 - (right + right_lo)^2)`.
fn half_square_difference(left: f64, left_lo: f64, right: f64, right_lo: f64) -> (f64, f64) {
    let (left_sq, left_err) = two_prod_fma(left, left);
    let (right_sq, right_err) = two_prod_fma(right, right);
    let (diff, diff_err) = two_sum(left_sq, -right_sq);
    let cross = 2.0 * left * left_lo - 2.0 * right * right_lo;
    let (half, half_err) = (0.5 * diff, 0.5 * (diff_err + left_err - right_err + cross));
    (half, half_err)
}

/// `phi(bound) / Delta`. `log phi` and `log Delta` are both `O(bound^2)`, and
/// their difference is accurate while each square is split by an error-free product.
fn phi_over_mass(bound: f64, log_delta: f64, log_delta_lo: f64) -> f64 {
    if !bound.is_finite() {
        return 0.0;
    }
    let (head, low) = log_phi_split(bound);
    let (diff, diff_lo) = two_sum(head, -log_delta);
    exp_signed(diff + diff_lo + low - log_delta_lo)
}

fn log_phi_split(t: f64) -> (f64, f64) {
    let (quad, err) = two_prod_fma(t, t);
    let (head, low) = two_sum(-0.5 * quad, -HALF_LN_TWO_PI);
    two_sum(head, low - 0.5 * err)
}

fn log_jacobian_latent_derivative(y: f64, y_lo: f64, latent: f64, slope: f64) -> f64 {
    // `d(log|J|)/dz = y exp(slope) - z = y expm1(slope) + (y - z)`.
    let expm1_slope = expm1_certified(slope);
    let (head, err) = two_sum(y * expm1_slope, y - latent);
    head + err + y_lo * (expm1_slope + 1.0)
}

fn hazard(x: f64) -> f64 {
    if x >= 0.0 {
        let scaled = if x == 0.0 {
            1.0
        } else {
            erfcx_certified(x * std::f64::consts::FRAC_1_SQRT_2)
        };
        if scaled.is_finite() && scaled > 0.0 {
            return SQRT_2_OVER_PI / scaled;
        }
    }
    exp_signed(-log_mills(x))
}

/// `log m(x)` from `log sf(x)`, for a left-tail argument whose complement is the stable one.
fn mills_from_survival(x: f64, log_sf_x: f64) -> f64 {
    let (quad, quad_err) = two_prod_fma(x, x);
    let mild = log_sf_x + HALF_LN_TWO_PI + 0.5 * quad_err;
    let (sum, err) = two_sum(mild, 0.5 * quad);
    sum + err
}

/// `log(1 - x m(x))` for `x < 0`, where the complement is `1 + |x| m(x)`.
fn gap_from_mills_negative(x: f64, log_mills_x: f64) -> f64 {
    let log_term = ln_fast(-x) + log_mills_x;
    if log_term > 40.0 {
        log_term + ln1p_certified(exp_certified(-log_term))
    } else {
        log_add_exp_certified(0.0, log_term)
    }
}

/// Positive root of a lower truncation, as `alpha + delta` split in two words.
fn refine_lower(alpha: f64, latent: f64) -> (f64, f64) {
    let (sf_latent, sf_latent_lo) = log_sf_split(latent);
    let (sf_alpha, sf_alpha_lo) = if alpha.is_finite() {
        log_sf_split(alpha)
    } else {
        (0.0, 0.0)
    };
    let log_mills_alpha = if alpha.is_finite() {
        log_mills(alpha)
    } else {
        0.0
    };
    refine_lower_parts(
        alpha,
        latent,
        log_mills_alpha,
        (sf_alpha, sf_alpha_lo),
        log_cdf(latent),
        (sf_latent, sf_latent_lo),
    )
}

/// Positive root of a lower truncation from tails that are already known.
fn refine_lower_parts(
    alpha: f64,
    latent: f64,
    log_mills_alpha: f64,
    sf_alpha: (f64, f64),
    log_cdf_latent: f64,
    sf_latent: (f64, f64),
) -> (f64, f64) {
    if alpha == f64::NEG_INFINITY {
        let (magnitude, low) = invert_log_sf(-(sf_latent.0 + sf_latent.1), 0.0);
        return (-magnitude, -low);
    }
    // The latent sits past the endpoint. `y - alpha` is `m(alpha) Phi(z)` to
    // leading order, and that product stays representable after `Phi(z)` itself
    // has underflowed.
    if latent <= alpha {
        let log_delta = log_mills_alpha + log_cdf_latent;
        if log_delta < -20.0 {
            let (head, err) = two_sum(alpha, exp_signed(log_delta));
            return (head, err);
        }
    }
    // sf(y) = sf(alpha) sf(z). One inverse of the summed log survival.
    let (sf_alpha, sf_alpha_lo) = sf_alpha;
    let (sf_latent, sf_latent_lo) = sf_latent;
    let (sum, err) = two_sum(sf_alpha, sf_latent);
    let (target, target_lo) = two_sum(sum, err + sf_alpha_lo + sf_latent_lo);
    if target == 0.0 {
        // Both survivals rounded to one. The nearer tail is the latent.
        return (latent, 0.0);
    }
    let log_cdf_y = if target < -40.0 {
        0.0
    } else {
        log1mexp(-(target + target_lo))
    };
    quantile_from_log_tails_lo(log_cdf_y, target, target_lo)
}

fn mills_times(residual: f64, x: f64) -> f64 {
    if residual == 0.0 || !residual.is_finite() {
        return 0.0;
    }
    if x >= 0.0 {
        let scaled = if x == 0.0 {
            1.0
        } else {
            erfcx_certified(x * std::f64::consts::FRAC_1_SQRT_2)
        };
        if scaled.is_finite() {
            let product = residual * (SQRT_PI_OVER_2 * scaled);
            if product.is_finite() {
                return product;
            }
        }
    }
    let magnitude = exp_signed(ln_fast(residual.abs()) + log_mills(x));
    if residual.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    }
}

/// `(log sf(x) - (target + target_lo)) * m(x)` for `x >= 0`, from one scaled complement.
fn tail_correction(x: f64, target: f64, target_lo: f64) -> f64 {
    if x == 0.0 {
        let (diff, diff_lo) = two_sum(-std::f64::consts::LN_2, -target);
        return (diff + diff_lo - target_lo) * SQRT_PI_OVER_2;
    }
    let scaled = erfcx_certified(x * std::f64::consts::FRAC_1_SQRT_2);
    if !scaled.is_finite() || scaled <= 0.0 {
        return mills_times(log_sf(x) - target, x);
    }
    let (sf_hi, sf_lo) = log_sf_nonneg_from_erfcx(x, scaled);
    let (diff, diff_lo) = two_sum(sf_hi, -target);
    let residual = diff + diff_lo + sf_lo - target_lo;
    let product = residual * (SQRT_PI_OVER_2 * scaled);
    if product.is_finite() {
        product
    } else {
        mills_times(residual, x)
    }
}

fn quantile_from_log_tails(log_cdf: f64, log_sf_v: f64) -> (f64, f64) {
    quantile_from_log_tails_lo(log_cdf, log_sf_v, 0.0)
}

fn quantile_from_log_tails_lo(log_cdf: f64, log_sf_v: f64, log_sf_lo: f64) -> (f64, f64) {
    let (y, low) = if log_cdf <= log_sf_v {
        if log_cdf > LOG_PROBABILITY_FLOOR {
            (normal_quantile_certified(exp_certified(log_cdf)), 0.0)
        } else {
            let (magnitude, low) = invert_log_sf(log_cdf, 0.0);
            (-magnitude, -low)
        }
    } else if log_sf_v > LOG_PROBABILITY_FLOOR {
        (normal_isf_certified(exp_certified(log_sf_v)), 0.0)
    } else {
        invert_log_sf(log_sf_v, log_sf_lo)
    };
    if low != 0.0 || !y.is_finite() {
        return (y, low);
    }
    // A moderate probability is already within 1e-12 after the certified inverse.
    // Farther out, one Newton step restores the bits the probability rounding dropped.
    if log_cdf > -40.0 && log_sf_v > -40.0 {
        return (y, 0.0);
    }
    let step = if y >= 0.0 {
        tail_correction(y, log_sf_v, log_sf_lo)
    } else {
        -tail_correction(-y, log_cdf, 0.0)
    };
    if step.is_finite() {
        let (head, err) = two_sum(y, step);
        (head, err)
    } else {
        (y, 0.0)
    }
}

/// Positive `t` with `log(1 - Phi(t)) = target + target_lo`, plus the unapplied step.
fn invert_log_sf(target: f64, target_lo: f64) -> (f64, f64) {
    if !target.is_finite() {
        return (f64::NAN, 0.0);
    }
    let mut t = (-2.0 * target).sqrt();
    if t < 1.0 || !t.is_finite() {
        t = 1.0;
    }
    let mut leftover = 0.0;
    for _ in 0..6 {
        let scaled = erfcx_certified(t * std::f64::consts::FRAC_1_SQRT_2);
        let (sf_hi, sf_lo) = log_sf_nonneg_from_erfcx(t, scaled);
        let (diff, diff_lo) = two_sum(sf_hi, -target);
        let residual = diff + diff_lo + sf_lo - target_lo;
        let mills = SQRT_PI_OVER_2 * scaled;
        let step = if mills.is_finite() && mills > 0.0 {
            residual * mills
        } else {
            residual / hazard(t)
        };
        let next = t + step;
        if !(next.is_finite() && next > 0.0) {
            break;
        }
        if next == t {
            leftover = step;
            break;
        }
        t = next;
        leftover = 0.0;
    }
    (t, leftover)
}

fn log_sub_exp(hi: f64, lo: f64) -> f64 {
    if hi < lo || hi == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if lo == f64::NEG_INFINITY || hi == lo {
        return if hi == lo { f64::NEG_INFINITY } else { hi };
    }
    hi + log1mexp(hi - lo)
}

fn exp_signed(log_magnitude: f64) -> f64 {
    if log_magnitude == f64::NEG_INFINITY || log_magnitude < -745.0 {
        return 0.0;
    }
    if log_magnitude > 709.0 {
        return f64::INFINITY;
    }
    exp_certified(log_magnitude)
}

fn softplus(z: f64) -> f64 {
    if z >= 0.0 {
        z + ln1p_certified(exp_certified(-z))
    } else {
        ln1p_certified(exp_certified(z))
    }
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        let exp_neg = exp_certified(-z);
        exp_neg.mul_add(1.0, 1.0).recip()
    } else {
        let exp_pos = exp_certified(z);
        exp_pos / exp_pos.mul_add(1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lower_bound_matches_the_exponential_map() {
        let map = ConstraintMap::lower(1.5).unwrap();
        let image = map.forward(0.0).unwrap();
        assert!((image.value - 2.5).abs() < 1e-15);
        assert_eq!(image.log_abs_det, 0.0);
        assert_eq!(image.log_abs_det_derivative, 1.0);
        let image = map.forward(-2.0).unwrap();
        assert!((image.log_abs_det + 2.0).abs() < 1e-15);
        assert!((map.inverse(image.value).unwrap() + 2.0).abs() < 1e-12);
    }

    #[test]
    fn interval_jacobian_is_largest_at_zero() {
        let map = ConstraintMap::interval(0.0, 1.0).unwrap();
        let image = map.forward(0.0).unwrap();
        assert!((image.value - 0.5).abs() < 1e-15);
        let expected = -2.0 * std::f64::consts::LN_2;
        assert!(
            (image.log_abs_det - expected).abs() < 1e-12,
            "{}",
            image.log_abs_det
        );
        assert!(image.log_abs_det_derivative.abs() < 1e-12);
        assert!((map.inverse(0.5).unwrap()).abs() < 1e-12);
    }

    #[test]
    fn an_untruncated_normal_is_affine() {
        let map = TruncatedNormal::new(-1.0, 2.0).unwrap();
        let image = map.forward(-40.0).unwrap();
        assert!((image.value - (-81.0)).abs() < 1e-12);
        assert!((image.log_abs_det - 2.0_f64.ln()).abs() < 1e-12);
        assert_eq!(image.d_value_d_latent, 2.0);
        assert_eq!(image.d_value_d_center, 1.0);
        assert_eq!(image.d_value_d_scale, -40.0);
        assert_eq!(image.d_log_abs_det_d_latent, 0.0);
        assert!((map.inverse(image.value).unwrap() + 40.0).abs() < 1e-12);
        let cheap = map.forward_value(-40.0).unwrap();
        assert_eq!(cheap.value, image.value);
        assert_eq!(cheap.log_abs_det, image.log_abs_det);
    }

    #[test]
    fn a_point_outside_the_interval_is_an_error() {
        let map = ConstraintMap::interval(-1.0, 1.0).unwrap();
        assert!(map.inverse(1.0).is_err());
        assert!(map.inverse(f64::NAN).is_err());
        assert!(TruncatedNormal::interval(0.0, 1.0, 1.0, 1.0).is_err());
        assert!(TruncatedNormal::new(0.0, 0.0).is_err());
    }

    #[test]
    fn log_survival_at_zero_is_log_one_half() {
        let log_half = log_sf(0.0);
        assert!(
            (log_half + std::f64::consts::LN_2).abs() < 1e-15,
            "{log_half}"
        );
    }

    #[test]
    fn the_image_stays_inside_the_closed_interval() {
        let map = TruncatedNormal::interval(0.2, 1.5, -3.0, 4.0).unwrap();
        for latent in [-40.0, -1.0, 0.0, 2.0, 40.0] {
            let image = map.forward(latent).unwrap();
            assert!(image.value >= -3.0 && image.value <= 4.0, "{}", image.value);
            let cheap = map.forward_value(latent).unwrap();
            assert_eq!(cheap.value, image.value);
        }
    }

    #[test]
    fn a_far_tail_derivative_keeps_its_magnitude() {
        let map = TruncatedNormal::lower(0.0, 1.0, 0.0).unwrap();
        let image = map.forward(-20.0).unwrap();
        assert!(image.value >= 0.0);
        assert!(
            image.d_value_d_center > 0.0 && image.d_value_d_center < 1.0e-80,
            "{}",
            image.d_value_d_center
        );
        assert!(image.d_log_abs_det_d_center.is_finite());
        assert!((image.d_value_d_lower - 1.0).abs() < 1.0e-12);
        assert!(image.d_log_abs_det_d_lower.is_finite());
    }

    /// Lower-endpoint slopes for a one-sided truncation.
    ///
    /// Expected values were computed with mpmath at 50 decimal places and copied
    /// below. The script is not run by the test.
    ///
    /// ```text
    /// from mpmath import mp, log, exp, sqrt, pi, erfinv, ncdf, mpf
    /// mp.dps = 50
    /// def phi(t):
    ///     return exp(-t*t/2) / sqrt(2*pi)
    /// def sf(t):
    ///     return ncdf(-t)
    /// def isf(p):
    ///     return sqrt(2) * erfinv(1 - 2*p)
    /// def pack(z, center, scale, lower):
    ///     z, center, scale, lower = map(mpf, (z, center, scale, lower))
    ///     a = (lower - center) / scale
    ///     y = isf(exp(log(sf(a)) + log(sf(z))))
    ///     value = center + scale * y
    ///     log_j = log(scale) + log(sf(a)) - 0.5*z*z + 0.5*y*y
    ///     dy_da = phi(a) * sf(z) / phi(y)
    ///     dj_dl = (-phi(a)/sf(a) + y * dy_da) / scale
    ///     return value, log_j, dy_da, dj_dl
    /// ```
    #[test]
    fn lower_endpoint_slopes_match_mpmath() {
        type EndpointRow = (f64, f64, f64, f64, f64, f64, f64, f64);
        let rows: [EndpointRow; 12] = [
            (
                -1.5,
                0.0,
                0.8,
                -0.5,
                -0.385_329_725_693_365_77,
                -1.541_370_869_884_507_2,
                0.862_037_299_120_580_1,
                -1.077_859_648_770_801_2,
            ),
            (
                -1.5,
                0.0,
                0.8,
                0.25,
                0.303_678_446_035_864_14,
                -2.250_730_605_406_568_3,
                0.955_114_320_852_995_6,
                -0.805_414_793_250_933_2,
            ),
            (
                -1.5,
                0.4,
                1.5,
                -0.5,
                -0.290_083_067_393_598_8,
                -0.934_263_388_345_274_9,
                0.866_478_502_183_605_1,
                -0.571_850_154_461_734_9,
            ),
            (
                0.0,
                0.0,
                1.0,
                0.0,
                0.674_489_750_196_081_7,
                -0.465_678_969_000_158_9,
                0.627_708_765_677_340_1,
                -0.374_501_432_245_265_4,
            ),
            (
                0.0,
                0.4,
                0.8,
                0.25,
                0.849_306_873_842_754_7,
                -0.619_916_403_449_345_3,
                0.575_216_285_878_037_7,
                -0.449_269_233_272_455_55,
            ),
            (
                1.25,
                0.0,
                1.5,
                -0.5,
                2.252_189_220_734_284_6,
                0.290_256_302_962_985_4,
                0.308_513_108_024_759,
                -0.090_180_231_488_451_14,
            ),
            (
                1.25,
                0.4,
                0.8,
                0.25,
                1.639_261_604_069_994,
                -0.359_062_765_605_762_67,
                0.344_595_498_353_991_45,
                -0.185_839_016_312_822_68,
            ),
            (
                -0.5,
                0.2,
                1.2,
                -1.0,
                -0.047_672_454_383_084_21,
                -0.094_133_040_055_835_24,
                0.428_421_723_555_322_2,
                -0.313_352_933_965_966_6,
            ),
            (
                2.0,
                -0.3,
                0.6,
                -0.1,
                1.134_506_597_919_890_3,
                -0.648_520_624_717_862_6,
                0.375_059_130_386_941_6,
                -0.207_981_706_258_371_17,
            ),
            (
                -6.0,
                0.0,
                1.0,
                0.0,
                1.236_504_243_226_553_7e-9,
                -18.693_147_180_559_944,
                0.999_999_999_013_412_4,
                -0.797_884_559_566_361_1,
            ),
            (
                -2.0,
                0.3,
                1.7,
                -4.0,
                -2.939_996_679_743_366,
                0.341_089_225_580_998_36,
                0.245_174_568_473_474_88,
                -0.284_497_405_879_712_1,
            ),
            (
                0.5,
                -1.0,
                2.0,
                -0.25,
                1.461_909_340_046_661_4,
                0.286_833_832_636_635_14,
                0.613_484_940_639_396_4,
                -0.147_884_981_315_062_92,
            ),
        ];
        for (z, center, scale, lower, value, log_j, d_value, d_log) in rows {
            let image = TruncatedNormal::lower(center, scale, lower)
                .unwrap()
                .forward(z)
                .unwrap();
            for (got, reference) in [
                (image.value, value),
                (image.log_abs_det, log_j),
                (image.d_value_d_lower, d_value),
                (image.d_log_abs_det_d_lower, d_log),
            ] {
                let bound = reference.abs().max(1.0e-12);
                assert!(
                    (got - reference).abs() <= 1.0e-10 * bound,
                    "z={z} center={center} scale={scale} lower={lower} got {got:.16e} reference {reference:.16e}"
                );
            }
        }
        let plain = TruncatedNormal::new(0.2, 1.3)
            .unwrap()
            .forward(0.4)
            .unwrap();
        assert_eq!(plain.d_value_d_lower, 0.0);
        assert_eq!(plain.d_log_abs_det_d_lower, 0.0);
        let upper = TruncatedNormal::upper(0.0, 1.0, 1.0)
            .unwrap()
            .forward(0.0)
            .unwrap();
        assert_eq!(upper.d_value_d_lower, 0.0);
        assert_eq!(upper.d_log_abs_det_d_lower, 0.0);
        let both = TruncatedNormal::interval(0.0, 1.0, -1.0, 2.0)
            .unwrap()
            .forward(0.3)
            .unwrap();
        assert_eq!(both.d_value_d_lower, 0.0);
        assert_eq!(both.d_log_abs_det_d_lower, 0.0);
    }
}
