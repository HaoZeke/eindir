//! Failures that stop a run.
//!
//! A point outside the support and a non-finite energy are not errors.
//! Kernels count those as a rejected proposal. [`Error`] is reserved for a
//! mistake the caller has to correct, or for a failure that makes the draw
//! meaningless.

/// Why a call stopped.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A slice has a length other than the one the call requires.
    #[error("expected length {expected}, found {got}")]
    Dimension {
        /// Length the call required.
        expected: usize,
        /// Length that was passed.
        got: usize,
    },
    /// The point a chain was asked to start from is outside the support.
    #[error("the start is outside the support")]
    StartOutside,
    /// A start, a temperature or a metric entry is not finite.
    #[error("a value is not finite")]
    NonFinite,
    /// The target reported that its evaluation budget is spent.
    #[error("the evaluation budget is spent")]
    Exhausted,
    /// A diagnostic or a chain was given a series with no draws.
    #[error("the series is empty")]
    EmptySeries,
    /// A direction has no component in the tangent the step can move.
    #[error("the direction has no tangent component")]
    NoTangent,
    /// Directions that were required to be orthonormal are not.
    #[error("the directions are not orthonormal")]
    NonOrthonormal,
    /// The target stopped the run. The source is the target's own error.
    #[error("the target stopped the run")]
    Target(#[source] Box<dyn std::error::Error + Send + Sync>),
    /// A setting has no valid interpretation.
    #[error("{0}")]
    Invalid(&'static str),
    /// The series is too short to resolve its slow autocorrelation.
    ///
    /// `tau_int` is the integrated autocorrelation time and `n_eff` is
    /// `n_samples / (2 * tau_int)`.
    #[error(
        "unresolved correlation time: tau_int = {tau_int:.2} gives n_eff = {n_eff:.2} over {n_samples} samples (need at least {min_effective_samples:.1} effective samples; {reason}); record more samples until the blocking curve plateaus, or set a batch size"
    )]
    UnresolvedCorrelation {
        /// Integrated autocorrelation time.
        tau_int: f64,
        /// Effective sample size.
        n_eff: f64,
        /// Observations in the series.
        n_samples: usize,
        /// Effective samples required before a standard error is reported.
        min_effective_samples: f64,
        /// Why the correlation-time test refused the series.
        reason: &'static str,
    },
}

impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Dimension { expected, got },
                Self::Dimension {
                    expected: other_expected,
                    got: other_got,
                },
            ) => expected == other_expected && got == other_got,
            (Self::StartOutside, Self::StartOutside)
            | (Self::NonFinite, Self::NonFinite)
            | (Self::Exhausted, Self::Exhausted)
            | (Self::EmptySeries, Self::EmptySeries)
            | (Self::NoTangent, Self::NoTangent)
            | (Self::NonOrthonormal, Self::NonOrthonormal) => true,
            (Self::Target(left), Self::Target(right)) => left.to_string() == right.to_string(),
            (Self::Invalid(left), Self::Invalid(right)) => left == right,
            (
                Self::UnresolvedCorrelation {
                    tau_int,
                    n_eff,
                    n_samples,
                    min_effective_samples,
                    reason,
                },
                Self::UnresolvedCorrelation {
                    tau_int: other_tau,
                    n_eff: other_eff,
                    n_samples: other_samples,
                    min_effective_samples: other_min,
                    reason: other_reason,
                },
            ) => {
                tau_int == other_tau
                    && n_eff == other_eff
                    && n_samples == other_samples
                    && min_effective_samples == other_min
                    && reason == other_reason
            }
            _ => false,
        }
    }
}

impl Error {
    /// Box a target's own error so the driver can return it.
    pub fn target<E>(err: E) -> Self
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        Self::Target(Box::new(err))
    }

    /// The error a target returned, when this is [`Error::Target`].
    ///
    /// Downcast the reference. Matching the display text drops the type.
    #[must_use]
    pub fn caller(&self) -> Option<&(dyn std::error::Error + Send + Sync + 'static)> {
        match self {
            Self::Target(err) => Some(err.as_ref()),
            _ => None,
        }
    }
}

/// Reject `got` unless it equals `expected`.
pub(crate) fn len_eq(expected: usize, got: usize) -> Result<(), Error> {
    if expected == got {
        Ok(())
    } else {
        Err(Error::Dimension { expected, got })
    }
}

/// A positive finite number, or [`Error::Invalid`].
pub(crate) fn positive(value: f64, what: &'static str) -> Result<f64, Error> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(Error::Invalid(what))
    }
}

/// Every entry finite.
pub(crate) fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite())
}

/// True when the slices share an element.
pub(crate) fn overlaps(left: &[f64], right: &[f64]) -> bool {
    if left.is_empty() || right.is_empty() {
        return false;
    }
    let a0 = left.as_ptr().addr();
    let b0 = right.as_ptr().addr();
    let a1 = a0 + core::mem::size_of_val(left);
    let b1 = b0 + core::mem::size_of_val(right);
    a0 < b1 && b0 < a1
}

/// `y += a x`.
pub(crate) fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// Compensated dot product.
pub(crate) fn dot(x: &[f64], y: &[f64]) -> f64 {
    rgsafemath_core::dot2(x, y)
}
