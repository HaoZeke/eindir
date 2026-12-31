//! Mass matrix as a factor of its inverse.
//!
//! The sampler moves `dq/dt = L v` and `dv/dt = -L^T grad U`, with
//! `M^{-1} = L L^T`. `v` stays standard: only `L` knows the mass.
//! A diagonal factor, a diagonal plus orthonormal modes, and a dense
//! Cholesky factor are the three shapes. The mode form is the plane
//! sampler's `L = I + sum (s_i - 1) e_i e_i^T`.
//!
//! Constructors from a covariance set `M` to that covariance, which is the
//! HMC mass (Neal, Handbook of Markov Chain Monte Carlo, 2011, ch. 5).
//! Constructors from a precision or a Hessian of `U` set `M^{-1}` to that
//! matrix, which for a Gaussian target is the same choice.
//! [`Metric::harmonic`] is the other convention: it equalises harmonic
//! frequencies the way the plane sampler does, so a mode of curvature
//! `lambda` is scaled by `sqrt(lambda_ref / lambda)`.

use rgsafemath_core::{SpdFactor, StorageOrder};

use crate::error::{Error, all_finite, axpy, dot, len_eq, overlaps};

/// Largest condition number a factor is allowed to carry.
///
/// A condition number of `1e6` spends six digits of `f64` on the factor.
/// Past that, a leapfrog step fails the energy test because of the factor
/// rather than because of the step. Learned metrics clamp to this cap.
/// [`Metric::diagonal_plus_modes`] and [`Metric::dense_plus_modes`] use
/// [`MASS_CONDITION_CAP`] so a model Hessian can stay above this value.
pub const CONDITION_CAP: f64 = 1.0e6;

/// Condition cap for a mass that already carries rigid modes.
pub const MASS_CONDITION_CAP: f64 = 1.0e12;

/// Pseudo-observations in Stan's variance shrinkage.
///
/// Stan's `var_adaptation.hpp` uses `(n / (n + 5)) s^2 + 1e-3 (5 / (n + 5))`.
pub const VARIANCE_PRIOR_COUNT: f64 = 5.0;

/// Variance the shrinkage pulls a short window toward.
///
/// The `1e-3` of Stan's `var_adaptation.hpp`.
pub const VARIANCE_PRIOR: f64 = 1.0e-3;

/// Absolute tolerance on `G - I` when a caller claims a basis is orthonormal.
///
/// This is the Gram-matrix tolerance of the plane sampler's metric constructor.
pub const ORTHONORMAL_TOL: f64 = 1.0e-8;

/// How a metric is estimated during warmup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EstimatorKind {
    /// `sqrt(var q_i / var grad_i)` stored as `L_ii`, so `M^{-1}` matches it.
    ///
    /// For a Gaussian target the ratio equals the marginal variance. It is the
    /// diagonal used by nutpie (Seyboldt; Carlson and Carpenter discuss the
    /// same gradient information). Stan's inverse metric is this variance.
    DiagonalGradient,
    /// Sample covariance, factored as a dense Cholesky of that covariance.
    Dense,
    /// Sample covariance kept as a diagonal background plus `rank` modes.
    LowRank {
        /// Number of modes kept above the diagonal background.
        rank: usize,
    },
}

#[derive(Clone, Debug)]
enum Shape {
    /// `L x = D x + sum beta_k (mode_k · x) mode_k`.
    Symmetric {
        diagonal: Vec<f64>,
        modes: Vec<f64>,
        beta: Vec<f64>,
    },
    /// `L = diag(scale) F` with `F = I + sum (g_k - 1) mode_k mode_k^T`.
    ///
    /// `g_k = 1/sqrt(1+lambda_k)` is stored in `gain`. The inverse update
    /// `lambda_k / (1 + sqrt(1+lambda_k))` is stored in `inverse`, so a solve
    /// does not recover it from `g_k - 1`. The modes are Euclidean-orthonormal.
    Scaled {
        scale: Vec<f64>,
        modes: Vec<f64>,
        gain: Vec<f64>,
        inverse: Vec<f64>,
    },
    /// Lower Cholesky of `M^{-1}`, row major.
    Lower(Vec<f64>),
}

/// A frozen mass matrix.
#[derive(Clone, Debug)]
pub struct Metric {
    dim: usize,
    shape: Shape,
    condition: f64,
    identity: bool,
}

impl Metric {
    /// `L = I`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `dim` is zero.
    pub fn identity(dim: usize) -> Result<Self, Error> {
        let mut metric = Self::from_diagonal(&vec![1.0; dim])?;
        metric.identity = true;
        Ok(metric)
    }

    /// Diagonal physical mass, `L_ii = m_i^{-1/2}`, with no condition clamp.
    ///
    /// [`Self::diagonal`] and [`Self::from_variance`] clamp the ratio.
    /// A mass the caller already chose stays at that value, including when
    /// the ratio is past [`CONDITION_CAP`]. A diagonal of ones is the
    /// identity flag, so the Langevin step takes the identity path.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when a mass is not finite and positive, or the
    /// diagonal is empty.
    pub fn physical(masses: &[f64]) -> Result<Self, Error> {
        if masses.is_empty() || !masses.iter().all(|mass| mass.is_finite() && *mass > 0.0) {
            return Err(Error::Invalid(
                "a physical mass must be finite and positive",
            ));
        }
        let diagonal: Vec<f64> = masses.iter().map(|mass| 1.0 / mass.sqrt()).collect();
        let condition = symmetric_condition(&diagonal, &[], &[])?;
        let identity = masses.iter().all(|mass| (*mass - 1.0).abs() <= 1e-15);
        Ok(Self {
            dim: masses.len(),
            shape: Shape::Symmetric {
                diagonal,
                modes: Vec::new(),
                beta: Vec::new(),
            },
            condition,
            identity,
        })
    }

    /// Whether [`Self::identity`] built this metric.
    ///
    /// A diagonal of ones is the same factor and is not this flag. The
    /// Langevin identity path uses the flag so that diagonal stays on the
    /// general step.
    pub fn is_identity(&self) -> bool {
        self.identity
    }

    /// Diagonal `L`. `scale[i]` is `L_ii`, so the mass is `1 / scale[i]^2`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when a scale is not finite and positive, or the
    /// dimension is zero.
    pub fn diagonal(scale: &[f64]) -> Result<Self, Error> {
        Self::from_diagonal(scale)
    }

    /// Diagonal inverse mass from marginal variances. `L_ii = sqrt(variance_i)`.
    ///
    /// `M^{-1}` is the variance, which is Neal's mass matrix for a Gaussian
    /// (the mass is the precision) and Stan's inverse metric. The variances
    /// are clamped so the condition number is at most [`CONDITION_CAP`].
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when a variance is not finite and positive.
    pub fn from_variance(variance: &[f64]) -> Result<Self, Error> {
        if variance.is_empty() {
            return Err(Error::Invalid("a metric needs a positive dimension"));
        }
        let mut mass = variance.to_vec();
        cap_around_median(&mut mass)?;
        let scale: Vec<f64> = mass.iter().map(|v| v.sqrt()).collect();
        Self::from_diagonal(&scale)
    }

    /// `L = I + sum (s_i - 1) e_i e_i^T` over orthonormal rows of `modes`.
    ///
    /// `modes` is row major, one mode per row, and `scales[k] > 0` is the
    /// factor applied to mode `k`. Directions outside the span keep unit mass.
    /// This is the plane sampler's `SamplingMetric::from_modes`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when the modes are not orthonormal, a scale is not
    /// positive, or the lengths disagree.
    pub fn from_modes(dim: usize, modes: &[f64], scales: &[f64]) -> Result<Self, Error> {
        if dim == 0 || scales.len().saturating_mul(dim) != modes.len() {
            return Err(Error::Invalid("metric modes do not match the dimension"));
        }
        if !scales.iter().all(|s| s.is_finite() && *s > 0.0) || !all_finite(modes) {
            return Err(Error::Invalid("metric scales must be finite and positive"));
        }
        if !scales.is_empty() && !orthonormal(modes, scales.len(), dim) {
            return Err(Error::NonOrthonormal);
        }
        let beta: Vec<f64> = scales.iter().map(|s| s - 1.0).collect();
        Self::symmetric(vec![1.0; dim], modes.to_vec(), beta)
    }

    /// Equalise harmonic periods of a Hessian of `U`.
    ///
    /// A mode of curvature `lambda` is scaled by
    /// `sqrt(lambda_max / max(lambda, lambda_max / stretch^2))`.
    /// No mode is lengthened by more than `stretch`. A non-positive curvature
    /// takes that largest scale. `stretch` is at least 1.
    /// This is the plane sampler's `SamplingMetric::harmonic`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `hessian` is not a finite square matrix, the
    /// largest curvature is not positive, or `stretch` is below 1.
    pub fn harmonic(hessian: &[f64], dim: usize, stretch: f64) -> Result<Self, Error> {
        if !(stretch.is_finite() && stretch >= 1.0) {
            return Err(Error::Invalid(
                "the largest stretch of a metric must be at least 1",
            ));
        }
        let (values, vectors) = sym_eig(hessian, dim)?;
        let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !(top.is_finite() && top > 0.0) {
            return Err(Error::Invalid(
                "a harmonic metric needs a positive curvature",
            ));
        }
        let floor = top / (stretch * stretch);
        let largest = stretch;
        let scales: Vec<f64> = values
            .iter()
            .map(|&lambda| {
                if lambda > 0.0 {
                    (top / lambda.max(floor)).sqrt()
                } else {
                    largest
                }
            })
            .collect();
        // Eigenvectors are columns. `from_modes` reads rows.
        let mut rows = vec![0.0; dim * dim];
        for col in 0..dim {
            for row in 0..dim {
                rows[col * dim + row] = vectors[row * dim + col];
            }
        }
        Self::from_modes(dim, &rows, &scales)
    }

    /// Dense metric from a covariance. `L` is its Cholesky factor, so
    /// `M^{-1}` is the covariance and the mass matrix is the precision.
    ///
    /// On a Gaussian `U = (1/2) q^T H q` this gives `d^2 q / dt^2 = -q`
    /// when the covariance is `H^{-1}`.
    ///
    /// A ridge is added until the factor's condition estimate is at most
    /// [`CONDITION_CAP`].
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `covariance` is not a finite square matrix or
    /// no ridge makes it positive definite within the cap.
    pub fn from_covariance(covariance: &[f64], dim: usize) -> Result<Self, Error> {
        let factor = factor_capped(covariance, dim)?;
        Self::from_lower(factor.lower(StorageOrder::RowMajor), dim)
    }

    /// Dense metric from a precision or a Hessian of `U`.
    ///
    /// The matrix is inverted and then factored, so `M^{-1}` is the
    /// covariance `H^{-1}`. For a Gaussian this matches [`from_covariance`](Self::from_covariance).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when the matrix is not finite and positive definite
    /// inside [`CONDITION_CAP`].
    pub fn from_precision(precision: &[f64], dim: usize) -> Result<Self, Error> {
        let factor = factor_capped(precision, dim)?;
        let covariance = factor
            .inverse()
            .map_err(|_| Error::Invalid("the precision inverse is not finite"))?;
        let chol = SpdFactor::factor(covariance, dim, StorageOrder::RowMajor)
            .map_err(|_| Error::Invalid("the covariance factor failed"))?;
        Self::from_lower(chol.lower(StorageOrder::RowMajor), dim)
    }

    /// Mass `M = diag(diagonal_mass) + sum_k coefficients[k] mode_k mode_k^T`.
    ///
    /// `modes` is row-major, one orthonormal row per coefficient. The factor
    /// satisfies `M^{-1} = L L^T` and is stored as a diagonal times a rank
    /// update, so a product costs `O(dim * rank)` and the constructor does
    /// not form a dense matrix. A Hessian whose condition sits above
    /// [`CONDITION_CAP`] and at most `1e12` is kept. A ridge that is still
    /// required sets [`condition`](Self::condition) to that cap, which is the
    /// signal that the added mass was clipped.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when a mass is not finite and positive, a
    /// coefficient is negative, the rows are not orthonormal, or a mode
    /// makes the mass indefinite.
    pub fn diagonal_plus_modes(
        diagonal_mass: &[f64],
        modes: &[f64],
        coefficients: &[f64],
    ) -> Result<Self, Error> {
        let dim = diagonal_mass.len();
        if dim == 0 || !diagonal_mass.iter().all(|m| m.is_finite() && *m > 0.0) {
            return Err(Error::Invalid(
                "a diagonal mass needs finite positive entries",
            ));
        }
        let rank = coefficients.len();
        if modes.len() != rank * dim {
            return Err(Error::Invalid("metric modes do not match the dimension"));
        }
        if !coefficients.iter().all(|c| c.is_finite() && *c >= 0.0) || !all_finite(modes) {
            return Err(Error::Invalid(
                "a mode coefficient must be finite and non-negative",
            ));
        }
        if rank > 0 && !orthonormal(modes, rank, dim) {
            return Err(Error::NonOrthonormal);
        }
        let mut lo = f64::INFINITY;
        let mut hi = 0.0_f64;
        for mass in diagonal_mass {
            lo = lo.min(*mass);
            hi = hi.max(*mass);
        }
        let mut peak = 0.0_f64;
        for coefficient in coefficients {
            peak = peak.max(*coefficient);
        }
        // Orthonormal modes make `||U C U^T||` the largest coefficient, so
        // `lambda_max(M)` is at most `max(D) + max(C)` and `lambda_min` is
        // at least `min(D)`.
        let shift = mass_ridge(lo, hi, peak);
        let mut diagonal = diagonal_mass.to_vec();
        if shift > 0.0 {
            for value in &mut diagonal {
                *value += shift;
            }
            lo += shift;
            hi += shift;
        }
        let shape = scaled_factor(&diagonal, modes, coefficients)?;
        let bound = (hi + peak) / lo;
        let condition = if shift > 0.0 {
            MASS_CONDITION_CAP
        } else {
            bound.min(MASS_CONDITION_CAP)
        };
        Ok(Self {
            dim,
            shape,
            condition,
            identity: false,
        })
    }

    /// Mass `M = mass + sum_k coefficients[k] mode_k mode_k^T`.
    ///
    /// `mass` is row-major. The factor and the cap match
    /// [`diagonal_plus_modes`](Self::diagonal_plus_modes).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `mass` is not a finite square matrix, a
    /// coefficient is negative, the rows are not orthonormal, or the sum is
    /// not positive definite inside `1e12`.
    pub fn dense_plus_modes(
        mass: &[f64],
        dim: usize,
        modes: &[f64],
        coefficients: &[f64],
    ) -> Result<Self, Error> {
        if dim == 0 || mass.len() != dim * dim || !all_finite(mass) {
            return Err(Error::Invalid("a dense mass must be finite and square"));
        }
        let mut sum = mass.to_vec();
        add_modes(&mut sum, dim, modes, coefficients)?;
        Self::from_mass(&sum, dim)
    }

    /// Dimension of the configurations `L` acts on.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Condition number the constructor recorded, clamped at the cap.
    ///
    /// [`CONDITION_CAP`] is the usual ceiling. A factor wider than that cap
    /// is still stored, and this method reports the cap rather than the true
    /// ratio. [`MASS_CONDITION_CAP`] is the ceiling for a caller Hessian plus
    /// modes. A ridge that was required reports the cap that was applied.
    #[must_use]
    pub fn condition(&self) -> f64 {
        self.condition
    }

    /// Raise the smallest diagonal scales so the condition is at most `cap`.
    ///
    /// A metric that is not a pure diagonal is returned unchanged. `cap`
    /// is the condition of `M^{-1}`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when a rebuilt diagonal is not positive.
    pub fn with_condition_cap(&self, cap: f64) -> Result<Self, Error> {
        let diagonal = match &self.shape {
            Shape::Symmetric {
                diagonal,
                modes,
                beta,
            } if modes.is_empty() && beta.is_empty() => diagonal.as_slice(),
            _ => return Ok(self.clone()),
        };
        let capped = cap.is_finite() && cap >= 1.0;
        if !capped {
            return Ok(self.clone());
        }
        let mut hi = 0.0_f64;
        for value in diagonal {
            if value.is_finite() {
                hi = hi.max(*value);
            }
        }
        if hi == 0.0 {
            return Self::identity(self.dim);
        }
        let floor = hi / cap.sqrt();
        let scale: Vec<f64> = diagonal
            .iter()
            .map(|value| {
                if value.is_finite() && *value > floor {
                    *value
                } else {
                    floor
                }
            })
            .collect();
        Self::from_diagonal(&scale)
    }

    /// Write `L x` into `out`.
    ///
    /// `out` and `x` must not overlap.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] on a length mismatch, [`Error::Invalid`] when the
    /// buffers overlap.
    pub fn apply(&self, x: &[f64], out: &mut [f64]) -> Result<(), Error> {
        self.multiply(x, out, false)
    }

    /// Write `L^T x` into `out`.
    ///
    /// The symmetric shapes have `L = L^T`.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] on a length mismatch, [`Error::Invalid`] when the
    /// buffers overlap.
    pub fn apply_transpose(&self, x: &[f64], out: &mut [f64]) -> Result<(), Error> {
        self.multiply(x, out, true)
    }

    /// Write `L^{-1} position` into `out`.
    ///
    /// This is the whitened coordinate. A diagonal factor divides by `L_ii`.
    /// A Cholesky factor is solved by forward substitution. A factor with
    /// extra modes is solved by conjugate gradients.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] on a length mismatch, [`Error::Invalid`] when the
    /// buffers overlap or the factor cannot be solved.
    pub fn whiten(&self, position: &[f64], out: &mut [f64]) -> Result<(), Error> {
        len_eq(self.dim, position.len())?;
        len_eq(self.dim, out.len())?;
        if overlaps(position, out) {
            return Err(Error::Invalid("metric buffers must not overlap"));
        }
        match &self.shape {
            Shape::Symmetric { diagonal, beta, .. } if beta.is_empty() => {
                for (slot, (value, scale)) in out.iter_mut().zip(position.iter().zip(diagonal)) {
                    *slot = value / scale;
                }
                Ok(())
            }
            Shape::Symmetric { .. } => self.solve_modes(position, out),
            Shape::Scaled {
                scale,
                modes,
                inverse,
                ..
            } => {
                rank_update(
                    scale,
                    modes,
                    inverse,
                    position,
                    out,
                    RankOp {
                        scale_first: true,
                        divide: true,
                        factor: false,
                    },
                );
                Ok(())
            }
            Shape::Lower(lower) => {
                forward_substitute(lower, self.dim, position, out);
                Ok(())
            }
        }
    }

    /// Write `L^{-T} x` into `out`.
    ///
    /// This recovers a mass-space vector from a whitened one. A symmetric
    /// factor has `L = L^T`, so the solve is [`whiten`](Self::whiten). A
    /// Cholesky factor is solved by back substitution.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] on a length mismatch, [`Error::Invalid`] when the
    /// buffers overlap or the factor cannot be solved.
    pub fn apply_inverse_transpose(&self, x: &[f64], out: &mut [f64]) -> Result<(), Error> {
        len_eq(self.dim, x.len())?;
        len_eq(self.dim, out.len())?;
        if overlaps(x, out) {
            return Err(Error::Invalid("metric buffers must not overlap"));
        }
        match &self.shape {
            Shape::Symmetric { .. } => self.whiten(x, out),
            Shape::Scaled {
                scale,
                modes,
                inverse,
                ..
            } => {
                rank_update(
                    scale,
                    modes,
                    inverse,
                    x,
                    out,
                    RankOp {
                        scale_first: false,
                        divide: true,
                        factor: false,
                    },
                );
                Ok(())
            }
            Shape::Lower(lower) => {
                back_substitute(lower, self.dim, x, out);
                Ok(())
            }
        }
    }

    fn solve_modes(&self, position: &[f64], out: &mut [f64]) -> Result<(), Error> {
        let n = self.dim;
        let mut z = vec![0.0; n];
        let mut residual = position.to_vec();
        let mut direction = residual.clone();
        let mut image = vec![0.0; n];
        let mut residual_sq = dot(&residual, &residual);
        let tol = 1.0e-16 * residual_sq.max(1.0);
        for _ in 0..n {
            if residual_sq <= tol {
                break;
            }
            self.multiply(&direction, &mut image, false)?;
            let curvature = dot(&direction, &image);
            if !(curvature.is_finite() && curvature > 0.0) {
                return Err(Error::Invalid("the metric factor could not be solved"));
            }
            let alpha = residual_sq / curvature;
            axpy(&mut z, alpha, &direction);
            axpy(&mut residual, -alpha, &image);
            let next = dot(&residual, &residual);
            if !next.is_finite() {
                return Err(Error::Invalid("the metric factor could not be solved"));
            }
            let beta = next / residual_sq;
            for (step, remain) in direction.iter_mut().zip(&residual) {
                *step = remain + beta * *step;
            }
            residual_sq = next;
        }
        if residual_sq > 1.0e-8 * dot(position, position).max(1.0) {
            return Err(Error::Invalid("the metric factor could not be solved"));
        }
        out.copy_from_slice(&z);
        Ok(())
    }

    fn multiply(&self, x: &[f64], out: &mut [f64], transpose: bool) -> Result<(), Error> {
        len_eq(self.dim, x.len())?;
        len_eq(self.dim, out.len())?;
        if overlaps(x, out) {
            return Err(Error::Invalid("metric buffers must not overlap"));
        }
        #[cfg(test)]
        note_product();
        match &self.shape {
            Shape::Symmetric {
                diagonal,
                modes,
                beta,
            } => {
                for (slot, (xi, di)) in out.iter_mut().zip(x.iter().zip(diagonal)) {
                    *slot = di * xi;
                }
                let rank = beta.len();
                for k in 0..rank {
                    let mode = &modes[k * self.dim..(k + 1) * self.dim];
                    let coef = beta[k] * dot(mode, x);
                    for (slot, mi) in out.iter_mut().zip(mode) {
                        *slot += coef * mi;
                    }
                }
            }
            Shape::Scaled {
                scale, modes, gain, ..
            } => {
                rank_update(
                    scale,
                    modes,
                    gain,
                    x,
                    out,
                    RankOp {
                        scale_first: transpose,
                        divide: false,
                        factor: true,
                    },
                );
            }
            Shape::Lower(lower) => {
                let n = self.dim;
                if transpose {
                    // (L^T x)_i = sum_{j >= i} L_{j i} x_j. L is stored by rows.
                    out.fill(0.0);
                    for j in 0..n {
                        let xj = x[j];
                        for i in 0..=j {
                            out[i] += lower[j * n + i] * xj;
                        }
                    }
                } else {
                    for i in 0..n {
                        let mut sum = 0.0;
                        for j in 0..=i {
                            sum += lower[i * n + j] * x[j];
                        }
                        out[i] = sum;
                    }
                }
            }
        }
        Ok(())
    }

    fn from_diagonal(scale: &[f64]) -> Result<Self, Error> {
        if scale.is_empty() || !scale.iter().all(|s| s.is_finite() && *s > 0.0) {
            return Err(Error::Invalid(
                "a diagonal metric needs finite positive scales",
            ));
        }
        let mut mass: Vec<f64> = scale.iter().map(|s| 1.0 / (s * s)).collect();
        cap_around_median(&mut mass)?;
        let diagonal: Vec<f64> = mass.iter().map(|m| 1.0 / m.sqrt()).collect();
        Self::symmetric(diagonal, Vec::new(), Vec::new())
    }

    fn from_lower(lower: Vec<f64>, dim: usize) -> Result<Self, Error> {
        if dim == 0 || lower.len() != dim * dim {
            return Err(Error::Invalid("the Cholesky factor has the wrong length"));
        }
        let mut lo = f64::INFINITY;
        let mut hi = 0.0_f64;
        for i in 0..dim {
            let pivot = lower[i * dim + i];
            if !(pivot.is_finite() && pivot > 0.0) {
                return Err(Error::Invalid("a Cholesky pivot is not positive"));
            }
            let eig = pivot * pivot;
            lo = lo.min(eig);
            hi = hi.max(eig);
        }
        // The pivot squares bound nothing tight, but a zero pivot is already
        // rejected. The condition recorded for a dense factor is the ratio of
        // those pivot squares, a lower bound on the diagonal spread.
        let condition = if lo.is_finite() && lo > 0.0 {
            (hi / lo).min(CONDITION_CAP)
        } else {
            1.0
        };
        Ok(Self {
            dim,
            shape: Shape::Lower(lower),
            condition,
            identity: false,
        })
    }

    fn from_mass(mass: &[f64], dim: usize) -> Result<Self, Error> {
        let (factor, clipped) = factor_until(mass, dim, MASS_CONDITION_CAP)?;
        let covariance = factor
            .inverse()
            .map_err(|_| Error::Invalid("the mass inverse is not finite"))?;
        let chol = SpdFactor::factor(&covariance, dim, StorageOrder::RowMajor)
            .map_err(|_| Error::Invalid("the covariance factor failed"))?;
        let mut metric = Self::from_lower(chol.lower(StorageOrder::RowMajor), dim)?;
        metric.condition = if clipped {
            MASS_CONDITION_CAP
        } else {
            factor.cond_one_norm().min(MASS_CONDITION_CAP)
        };
        Ok(metric)
    }

    fn symmetric(diagonal: Vec<f64>, modes: Vec<f64>, beta: Vec<f64>) -> Result<Self, Error> {
        let dim = diagonal.len();
        if dim == 0 {
            return Err(Error::Invalid("a metric needs a positive dimension"));
        }
        let rank = beta.len();
        if modes.len() != rank * dim {
            return Err(Error::Invalid("metric modes do not match the dimension"));
        }
        let condition = symmetric_condition(&diagonal, &modes, &beta)?;
        Ok(Self {
            dim,
            shape: Shape::Symmetric {
                diagonal,
                modes,
                beta,
            },
            condition,
            identity: false,
        })
    }
}

fn symmetric_condition(diagonal: &[f64], modes: &[f64], beta: &[f64]) -> Result<f64, Error> {
    let dim = diagonal.len();
    let constant = diagonal
        .iter()
        .all(|d| (*d - diagonal[0]).abs() <= 1e-12 * d.abs().max(1.0));
    if beta.is_empty() || constant {
        let mut evals = Vec::with_capacity(dim);
        let background = diagonal[0];
        if beta.is_empty() {
            evals.extend_from_slice(diagonal);
        } else {
            evals.extend(beta.iter().map(|b| background + b));
            evals.resize(dim, background);
        }
        return condition_of(&evals);
    }
    if dim > 256 {
        return Err(Error::Invalid(
            "a non-constant diagonal plus modes is limited to 256 coordinates",
        ));
    }
    let mut dense = vec![0.0; dim * dim];
    for i in 0..dim {
        dense[i * dim + i] = diagonal[i];
    }
    for (k, bk) in beta.iter().enumerate() {
        let mode = &modes[k * dim..(k + 1) * dim];
        for i in 0..dim {
            for j in 0..dim {
                dense[i * dim + j] += bk * mode[i] * mode[j];
            }
        }
    }
    let (evals, _) = sym_eig(&dense, dim)?;
    condition_of(&evals)
}

fn condition_of(evals: &[f64]) -> Result<f64, Error> {
    let mut lo = f64::INFINITY;
    let mut hi = 0.0_f64;
    for &lam in evals {
        if !(lam.is_finite() && lam > 0.0) {
            return Err(Error::Invalid("a metric factor is not positive definite"));
        }
        let mass = lam * lam;
        lo = lo.min(mass);
        hi = hi.max(mass);
    }
    if !lo.is_finite() || lo == 0.0 {
        return Err(Error::Invalid("a metric factor is not positive definite"));
    }
    Ok((hi / lo).min(CONDITION_CAP))
}

fn cap_around_median(mass: &mut [f64]) -> Result<(), Error> {
    if mass.is_empty() || !mass.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err(Error::Invalid("variances must be finite and positive"));
    }
    let mut sorted = mass.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    let median = if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    };
    let lo = median / CONDITION_CAP.sqrt();
    let hi = median * CONDITION_CAP.sqrt();
    for value in mass.iter_mut() {
        *value = value.clamp(lo, hi);
    }
    Ok(())
}

fn floor_scales(scale: &mut [f64], fraction: f64) {
    if scale.is_empty() {
        return;
    }
    let mut sorted = scale.to_vec();
    sorted.sort_by(|left, right| left.total_cmp(right));
    let mid = sorted.len() / 2;
    let median = if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    };
    let floor = fraction * median;
    if !(floor.is_finite() && floor > 0.0) {
        return;
    }
    for value in scale.iter_mut() {
        if *value < floor {
            *value = floor;
        }
    }
}

impl Metric {
    fn diagonal_scales(&self) -> Option<&[f64]> {
        match &self.shape {
            Shape::Symmetric {
                diagonal,
                modes,
                beta,
            } if modes.is_empty() && beta.is_empty() => Some(diagonal),
            _ => None,
        }
    }
}

/// Smallest non-negative ridge that keeps `(max(D) + max(C)) / min(D)` inside
/// [`MASS_CONDITION_CAP`]. Zero when the bound already fits.
///
/// The caller has already required a positive finite `lo`, a finite `hi`, and
/// a non-negative finite `peak`. When the bound is past the cap the numerator
/// is positive, and the cap is greater than one, so the shift is finite.
fn mass_ridge(lo: f64, hi: f64, peak: f64) -> f64 {
    if (hi + peak) / lo <= MASS_CONDITION_CAP {
        0.0
    } else {
        (hi + peak - MASS_CONDITION_CAP * lo) / (MASS_CONDITION_CAP - 1.0)
    }
}

/// Eigenvalues below this fraction of the reduced curvature are dropped.
///
/// The reduced matrix is `C^{1/2} G C^{1/2}`. An eigenvalue smaller than
/// [`EIGEN_DROP_REL`] times that matrix's scale is zero next to it, and the
/// factor would divide by its square root.
const EIGEN_DROP_REL: f64 = 1.0e-12;

/// `L = diag(scale) F` with `F` the product of rank-one gains `g_k`.
///
/// One symmetric eigendecomposition of `C^{1/2} G C^{1/2}`, where
/// `G = U^T D^{-1} U` and `s = D^{-1/2}`. The stored directions are
/// `W = diag(s) U C^{1/2} V diag(lambda^{-1/2})`. Along direction `k`,
/// `g_k = 1/sqrt(1+lambda_k)` and the inverse update is
/// `lambda_k / (1 + sqrt(1+lambda_k))`.
fn scaled_factor(diagonal: &[f64], modes: &[f64], coefficients: &[f64]) -> Result<Shape, Error> {
    let dim = diagonal.len();
    let mut kept_modes = Vec::new();
    let mut kept_coef = Vec::new();
    for (index, coefficient) in coefficients.iter().copied().enumerate() {
        if coefficient == 0.0 {
            continue;
        }
        kept_coef.push(coefficient);
        kept_modes.extend_from_slice(&modes[index * dim..(index + 1) * dim]);
    }
    let rank = kept_coef.len();
    let scale: Vec<f64> = diagonal.iter().map(|mass| 1.0 / mass.sqrt()).collect();
    if !scale.iter().all(|value| value.is_finite() && *value > 0.0) {
        return Err(Error::Invalid(
            "a diagonal mass needs finite positive entries",
        ));
    }
    if rank == 0 {
        return Ok(Shape::Symmetric {
            diagonal: scale,
            modes: Vec::new(),
            beta: Vec::new(),
        });
    }
    let mut gram = vec![0.0; rank * rank];
    for a in 0..rank {
        let left = &kept_modes[a * dim..(a + 1) * dim];
        for b in 0..=a {
            let right = &kept_modes[b * dim..(b + 1) * dim];
            let mut inner = 0.0;
            for i in 0..dim {
                inner += left[i] * right[i] / diagonal[i];
            }
            gram[a * rank + b] = inner;
            gram[b * rank + a] = inner;
        }
    }
    let mut curvature = vec![0.0; rank * rank];
    for a in 0..rank {
        let root = kept_coef[a].sqrt();
        for b in 0..rank {
            curvature[a * rank + b] = root * gram[a * rank + b] * kept_coef[b].sqrt();
        }
    }
    let spread = curvature
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let (evals, evecs) = sym_eig(&curvature, rank)?;
    let mut factor_modes = Vec::new();
    let mut gain = Vec::new();
    let mut inverse = Vec::new();
    for column in 0..rank {
        let lambda = evals[column];
        if lambda.abs() <= EIGEN_DROP_REL * spread {
            continue;
        }
        if !(lambda.is_finite() && lambda > 0.0) {
            return Err(Error::Invalid("a mode made the mass indefinite"));
        }
        let root = lambda.sqrt();
        let root_one = (1.0 + lambda).sqrt();
        let forward = 1.0 / root_one;
        let backward = lambda / (1.0 + root_one);
        if !(forward.is_finite() && backward.is_finite() && forward > 0.0) {
            return Err(Error::Invalid("a mode made the mass indefinite"));
        }
        let mut mode = vec![0.0; dim];
        for i in 0..dim {
            let mut sum = 0.0;
            for a in 0..rank {
                let weight = kept_coef[a].sqrt() * evecs[a * rank + column];
                sum += scale[i] * kept_modes[a * dim + i] * weight;
            }
            mode[i] = sum / root;
        }
        factor_modes.extend(mode);
        gain.push(forward);
        inverse.push(backward);
    }
    if gain.is_empty() {
        return Ok(Shape::Symmetric {
            diagonal: scale,
            modes: Vec::new(),
            beta: Vec::new(),
        });
    }
    Ok(Shape::Scaled {
        scale,
        modes: factor_modes,
        gain,
        inverse,
    })
}

/// One rank-structured product.
///
/// `factor` means `gain` is `g = 1/sqrt(1+lambda)`. The parallel part of `x`
/// is removed and replaced by `g` times itself. Writing `x + (g - 1) (w·x) w`
/// in one subtraction loses about `eps * sqrt(lambda)` along the mode.
/// Otherwise `gain` is the inverse update and is added.
struct RankOp {
    scale_first: bool,
    divide: bool,
    factor: bool,
}

fn rank_update(scale: &[f64], modes: &[f64], gain: &[f64], x: &[f64], out: &mut [f64], op: RankOp) {
    let dim = scale.len();
    let RankOp {
        scale_first,
        divide,
        factor,
    } = op;
    if scale_first {
        if divide {
            for (slot, (xi, si)) in out.iter_mut().zip(x.iter().zip(scale)) {
                *slot = xi / si;
            }
        } else {
            for (slot, (xi, si)) in out.iter_mut().zip(x.iter().zip(scale)) {
                *slot = si * xi;
            }
        }
    } else {
        out.copy_from_slice(x);
    }
    for (k, g) in gain.iter().copied().enumerate() {
        let mode = &modes[k * dim..(k + 1) * dim];
        let mut proj = 0.0;
        if scale_first {
            if divide {
                for i in 0..dim {
                    proj += mode[i] * x[i] / scale[i];
                }
            } else {
                for i in 0..dim {
                    proj += mode[i] * scale[i] * x[i];
                }
            }
        } else {
            proj = dot(mode, x);
        }
        if factor {
            for (slot, mi) in out.iter_mut().zip(mode) {
                *slot -= proj * mi;
            }
            let scaled = g * proj;
            for (slot, mi) in out.iter_mut().zip(mode) {
                *slot += scaled * mi;
            }
        } else {
            let coef = g * proj;
            for (slot, mi) in out.iter_mut().zip(mode) {
                *slot += coef * mi;
            }
        }
    }
    if !scale_first {
        if divide {
            for (slot, si) in out.iter_mut().zip(scale) {
                *slot /= si;
            }
        } else {
            for (slot, si) in out.iter_mut().zip(scale) {
                *slot *= si;
            }
        }
    }
}

fn orthonormal(modes: &[f64], rank: usize, dim: usize) -> bool {
    for i in 0..rank {
        for j in 0..=i {
            let left = &modes[i * dim..(i + 1) * dim];
            let right = &modes[j * dim..(j + 1) * dim];
            let gram = dot(left, right);
            let target = if i == j { 1.0 } else { 0.0 };
            if (gram - target).abs() > ORTHONORMAL_TOL {
                return false;
            }
        }
    }
    true
}

fn add_modes(
    mass: &mut [f64],
    dim: usize,
    modes: &[f64],
    coefficients: &[f64],
) -> Result<(), Error> {
    let rank = coefficients.len();
    if modes.len() != rank * dim {
        return Err(Error::Invalid("metric modes do not match the dimension"));
    }
    if rank > 0 && !orthonormal(modes, rank, dim) {
        return Err(Error::NonOrthonormal);
    }
    for (k, coefficient) in coefficients.iter().copied().enumerate() {
        if !(coefficient.is_finite() && coefficient >= 0.0) {
            return Err(Error::Invalid(
                "a mode coefficient must be finite and non-negative",
            ));
        }
        let mode = &modes[k * dim..(k + 1) * dim];
        for i in 0..dim {
            for j in 0..dim {
                mass[i * dim + j] += coefficient * mode[i] * mode[j];
            }
        }
    }
    Ok(())
}

fn factor_until(matrix: &[f64], dim: usize, cap: f64) -> Result<(SpdFactor, bool), Error> {
    if dim == 0 || matrix.len() != dim * dim || !all_finite(matrix) {
        return Err(Error::Invalid("a metric matrix must be finite and square"));
    }
    let mut sym = matrix.to_vec();
    for i in 0..dim {
        for j in 0..i {
            let mean = 0.5 * (sym[i * dim + j] + sym[j * dim + i]);
            sym[i * dim + j] = mean;
            sym[j * dim + i] = mean;
        }
    }
    let trace: f64 = (0..dim).map(|i| sym[i * dim + i]).sum();
    let scale = (trace / dim as f64).abs().max(1e-12);
    let mut shift = 0.0;
    for _ in 0..32 {
        match SpdFactor::factor_with_shift(&sym, dim, StorageOrder::RowMajor, shift) {
            Ok(factor) => {
                let cond = factor.cond_one_norm();
                if cond.is_finite() && cond <= cap {
                    return Ok((factor, shift > 0.0));
                }
                let ratio = if cond.is_finite() {
                    (cond / cap).max(2.0)
                } else {
                    10.0
                };
                shift = if shift == 0.0 {
                    scale / cap
                } else {
                    shift * ratio
                };
            }
            Err(rgsafemath_core::SpdFactorError::Pivot { .. }) => {
                shift = if shift == 0.0 {
                    scale * 1e-8
                } else {
                    shift * 10.0
                };
            }
            Err(_) => return Err(Error::Invalid("the metric matrix is not finite")),
        }
        if shift > scale * cap {
            break;
        }
    }
    Err(Error::Invalid(
        "no ridge puts the metric inside the condition cap",
    ))
}

fn factor_capped(matrix: &[f64], dim: usize) -> Result<SpdFactor, Error> {
    if dim == 0 || matrix.len() != dim * dim || !all_finite(matrix) {
        return Err(Error::Invalid("a metric matrix must be finite and square"));
    }
    let mut sym = matrix.to_vec();
    for i in 0..dim {
        for j in 0..i {
            let mean = 0.5 * (sym[i * dim + j] + sym[j * dim + i]);
            sym[i * dim + j] = mean;
            sym[j * dim + i] = mean;
        }
    }
    let trace: f64 = (0..dim).map(|i| sym[i * dim + i]).sum();
    let scale = (trace / dim as f64).abs().max(1e-12);
    let mut shift = 0.0;
    for _ in 0..32 {
        match SpdFactor::factor_with_shift(&sym, dim, StorageOrder::RowMajor, shift) {
            Ok(factor) => {
                let cond = factor.cond_one_norm();
                if cond.is_finite() && cond <= CONDITION_CAP {
                    return Ok(factor);
                }
                let ratio = if cond.is_finite() {
                    (cond / CONDITION_CAP).max(2.0)
                } else {
                    10.0
                };
                shift = if shift == 0.0 {
                    scale / CONDITION_CAP
                } else {
                    shift * ratio
                };
            }
            Err(rgsafemath_core::SpdFactorError::Pivot { .. }) => {
                shift = if shift == 0.0 {
                    scale * 1e-8
                } else {
                    shift * 10.0
                };
            }
            Err(_) => return Err(Error::Invalid("the metric matrix is not finite")),
        }
        if shift > scale * CONDITION_CAP {
            break;
        }
    }
    Err(Error::Invalid(
        "no ridge puts the metric inside the condition cap",
    ))
}

/// Eigenvalues and column eigenvectors of a real symmetric matrix.
///
/// Cyclic Jacobi (Golub and Van Loan, Matrix Computations). The input is
/// row major. This is a construction-time factorisation, not a step of the
/// integrator.
fn sym_eig(matrix: &[f64], dim: usize) -> Result<(Vec<f64>, Vec<f64>), Error> {
    if dim == 0 || matrix.len() != dim * dim || !all_finite(matrix) {
        return Err(Error::Invalid(
            "an eigenproblem needs a finite square matrix",
        ));
    }
    let mut a = matrix.to_vec();
    for i in 0..dim {
        for j in 0..i {
            let mean = 0.5 * (a[i * dim + j] + a[j * dim + i]);
            a[i * dim + j] = mean;
            a[j * dim + i] = mean;
        }
    }
    let mut vectors = vec![0.0; dim * dim];
    for i in 0..dim {
        vectors[i * dim + i] = 1.0;
    }
    let scale = a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
    let tol = 1e-15 * scale;
    for _ in 0..64 {
        let mut off = 0.0_f64;
        for p in 0..dim {
            for q in (p + 1)..dim {
                let apq = a[p * dim + q];
                off = off.max(apq.abs());
                if apq.abs() <= tol {
                    continue;
                }
                let app = a[p * dim + p];
                let aqq = a[q * dim + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * dim + p] = app - t * apq;
                a[q * dim + q] = aqq + t * apq;
                a[p * dim + q] = 0.0;
                a[q * dim + p] = 0.0;
                for k in 0..dim {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * dim + p];
                    let akq = a[k * dim + q];
                    let nkp = c * akp - s * akq;
                    let nkq = s * akp + c * akq;
                    a[k * dim + p] = nkp;
                    a[p * dim + k] = nkp;
                    a[k * dim + q] = nkq;
                    a[q * dim + k] = nkq;
                }
                for k in 0..dim {
                    let vip = vectors[k * dim + p];
                    let viq = vectors[k * dim + q];
                    vectors[k * dim + p] = c * vip - s * viq;
                    vectors[k * dim + q] = s * vip + c * viq;
                }
            }
        }
        if off <= tol {
            break;
        }
    }
    let evals: Vec<f64> = (0..dim).map(|i| a[i * dim + i]).collect();
    Ok((evals, vectors))
}

/// Running estimate of a metric, pooled over the chains that call [`observe`](Estimator::observe).
#[derive(Clone, Debug)]
pub struct Estimator {
    kind: EstimatorKind,
    dim: usize,
    count: u64,
    mean_q: Vec<f64>,
    m2_q: Vec<f64>,
    mean_g: Vec<f64>,
    m2_g: Vec<f64>,
    /// Lower triangle of the second-moment matrix, including the diagonal.
    cov: Vec<f64>,
    /// Scratch for one Welford update. Kept on the estimator so a draw does not allocate.
    delta: Vec<f64>,
    /// Shrinkage center for a position variance, one entry per coordinate.
    prior_q: Vec<f64>,
    /// Shrinkage center for a gradient variance, one entry per coordinate.
    prior_g: Vec<f64>,
    /// Pseudo-count used by the diagonal shrinkage.
    prior_count: f64,
    /// Opt-in floor on a learned diagonal scale, as a fraction of the median.
    scale_floor: Option<f64>,
}

impl Estimator {
    /// An empty estimate for `dim` coordinates.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `dim` is zero or a low-rank estimate asks for
    /// rank zero.
    pub fn new(kind: EstimatorKind, dim: usize) -> Result<Self, Error> {
        if dim == 0 {
            return Err(Error::Invalid("a metric estimate needs a dimension"));
        }
        if let EstimatorKind::LowRank { rank } = kind
            && (rank == 0 || rank > dim)
        {
            return Err(Error::Invalid(
                "a low-rank metric needs a rank between 1 and the dimension",
            ));
        }
        let triangle = dim * (dim + 1) / 2;
        Ok(Self {
            kind,
            dim,
            count: 0,
            mean_q: vec![0.0; dim],
            m2_q: vec![0.0; dim],
            mean_g: vec![0.0; dim],
            m2_g: vec![0.0; dim],
            cov: vec![0.0; triangle],
            delta: vec![0.0; dim],
            prior_q: vec![VARIANCE_PRIOR; dim],
            prior_g: vec![VARIANCE_PRIOR; dim],
            prior_count: VARIANCE_PRIOR_COUNT,
            scale_floor: None,
        })
    }

    /// Lift learned diagonal scales after the condition cap.
    ///
    /// The floor is a fraction of the median scale. It is applied to a pure
    /// diagonal after the variance cap, then the diagonal constructor caps again.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `fraction` is outside `(0, 1]`.
    pub fn with_scale_floor(mut self, fraction: f64) -> Result<Self, Error> {
        if !(fraction.is_finite() && fraction > 0.0 && fraction <= 1.0) {
            return Err(Error::Invalid("the scale floor must lie in (0, 1]"));
        }
        self.scale_floor = Some(fraction);
        Ok(self)
    }

    /// Pull both diagonal variances toward `center` with `count` pseudo-observations.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `count` is negative or `center` is not finite
    /// and positive.
    pub fn with_shrink(mut self, count: f64, center: f64) -> Result<Self, Error> {
        if !(count.is_finite() && count >= 0.0 && center.is_finite() && center > 0.0) {
            return Err(Error::Invalid(
                "shrinkage needs a non-negative count and a positive center",
            ));
        }
        self.prior_count = count;
        self.prior_q.fill(center);
        self.prior_g.fill(center);
        Ok(self)
    }

    /// Shrink toward `scale[i]^2` times [`VARIANCE_PRIOR`], not toward the unit floor.
    ///
    /// The gradient prior is the unit floor divided by that square, so the
    /// ratio of position variance to gradient variance still has the units of a variance.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] when `scale` has the wrong length, and
    /// [`Error::Invalid`] when a scale is not finite and positive.
    pub fn with_scale(mut self, scale: &[f64]) -> Result<Self, Error> {
        len_eq(self.dim, scale.len())?;
        for (i, length) in scale.iter().enumerate() {
            if !(length.is_finite() && *length > 0.0) {
                return Err(Error::Invalid(
                    "a variance scale must be finite and positive",
                ));
            }
            let square = length * length;
            self.prior_q[i] = VARIANCE_PRIOR * square;
            self.prior_g[i] = VARIANCE_PRIOR / square;
        }
        Ok(self)
    }

    /// Fold one draw and its gradient into the estimate.
    ///
    /// Welford's update, so the window does not store the draws.
    /// A non-finite entry is ignored rather than poisoning the window.
    pub fn observe(&mut self, q: &[f64], gradient: &[f64]) {
        if q.len() != self.dim || gradient.len() != self.dim {
            return;
        }
        if !all_finite(q) || !all_finite(gradient) {
            return;
        }
        self.count += 1;
        let n = self.count as f64;
        match self.kind {
            EstimatorKind::DiagonalGradient => {
                for (i, (position, slope)) in q.iter().zip(gradient).enumerate() {
                    let dq = position - self.mean_q[i];
                    self.mean_q[i] += dq / n;
                    self.m2_q[i] += dq * (position - self.mean_q[i]);
                    let dg = slope - self.mean_g[i];
                    self.mean_g[i] += dg / n;
                    self.m2_g[i] += dg * (slope - self.mean_g[i]);
                }
            }
            EstimatorKind::Dense | EstimatorKind::LowRank { .. } => {
                for (i, position) in q.iter().enumerate() {
                    self.delta[i] = position - self.mean_q[i];
                    self.mean_q[i] += self.delta[i] / n;
                }
                let mut index = 0;
                for (i, position) in q.iter().enumerate() {
                    let di = position - self.mean_q[i];
                    for j in 0..=i {
                        let dj = self.delta[j];
                        self.cov[index] += dj * di;
                        index += 1;
                    }
                }
            }
        }
    }

    /// Draws folded in since the last [`reset`](Self::reset).
    #[must_use]
    pub fn samples(&self) -> u64 {
        self.count
    }

    /// The metric this window supports, or the identity when fewer than two
    /// draws have been seen.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when the factorisation fails.
    pub fn metric(&self) -> Result<Metric, Error> {
        if self.count < 2 {
            return Metric::identity(self.dim);
        }
        match self.kind {
            EstimatorKind::DiagonalGradient => {
                let n = self.count as f64;
                let mut factor = vec![0.0; self.dim];
                for (i, slot) in factor.iter_mut().enumerate() {
                    let var_q = shrink(self.m2_q[i], n, self.prior_q[i], self.prior_count);
                    let var_g = shrink(self.m2_g[i], n, self.prior_g[i], self.prior_count);
                    *slot = (var_q / var_g).sqrt().sqrt();
                }
                let mass: Vec<f64> = factor.iter().map(|scale| scale * scale).collect();
                let metric = Metric::from_variance(&mass)?;
                match (self.scale_floor, metric.diagonal_scales()) {
                    (Some(fraction), Some(scales)) => {
                        let mut lifted = scales.to_vec();
                        floor_scales(&mut lifted, fraction);
                        Metric::diagonal(&lifted)
                    }
                    _ => Ok(metric),
                }
            }
            EstimatorKind::Dense => {
                let cov = self.shrunk_covariance();
                Metric::from_covariance(&cov, self.dim)
            }
            EstimatorKind::LowRank { rank } => self.low_rank(rank),
        }
    }

    /// Forget the draws. The kind and the dimension stay.
    pub fn reset(&mut self) {
        self.count = 0;
        self.mean_q.fill(0.0);
        self.m2_q.fill(0.0);
        self.mean_g.fill(0.0);
        self.m2_g.fill(0.0);
        self.cov.fill(0.0);
        self.delta.fill(0.0);
    }

    fn shrunk_covariance(&self) -> Vec<f64> {
        let n = self.count as f64;
        let count = self.prior_count;
        let weight = n / (n + count);
        let share = count / (n + count);
        let mut out = vec![0.0; self.dim * self.dim];
        let mut index = 0;
        for i in 0..self.dim {
            for j in 0..=i {
                let sample = self.cov[index] / (n - 1.0);
                let value = if i == j {
                    weight * sample + self.prior_q[i] * share
                } else {
                    weight * sample
                };
                out[i * self.dim + j] = value;
                out[j * self.dim + i] = value;
                index += 1;
            }
        }
        out
    }

    fn low_rank(&self, rank: usize) -> Result<Metric, Error> {
        let cov = self.shrunk_covariance();
        let (mut evals, vectors) = sym_eig(&cov, self.dim)?;
        for value in &mut evals {
            if *value < VARIANCE_PRIOR {
                *value = VARIANCE_PRIOR;
            }
        }
        cap_eigenvalues(&mut evals);
        let mut order: Vec<usize> = (0..self.dim).collect();
        order.sort_by(|&i, &j| {
            evals[j]
                .partial_cmp(&evals[i])
                .unwrap_or(core::cmp::Ordering::Equal)
        });
        let mut sorted = evals.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let background = sorted[self.dim / 2].max(VARIANCE_PRIOR);
        let mut modes = vec![0.0; rank * self.dim];
        let mut scales = vec![0.0; rank];
        for (slot, &index) in order.iter().take(rank).enumerate() {
            scales[slot] = evals[index].max(VARIANCE_PRIOR).sqrt();
            // Store the deviation from the background scale. `from_modes`
            // uses a unit background, so build L directly.
            for row in 0..self.dim {
                modes[slot * self.dim + row] = vectors[row * self.dim + index];
            }
        }
        let background_scale = background.sqrt();
        let beta: Vec<f64> = scales.iter().map(|s| s - background_scale).collect();
        // Orthonormal columns of a symmetric eigenproblem can fail the
        // tolerance by a few ulps. Re-orthonormalise before binding.
        gram_schmidt(&mut modes, rank, self.dim);
        Metric::symmetric(vec![background_scale; self.dim], modes, beta)
    }
}

fn forward_substitute(lower: &[f64], dim: usize, position: &[f64], out: &mut [f64]) {
    for i in 0..dim {
        let mut sum = position[i];
        for j in 0..i {
            sum -= lower[i * dim + j] * out[j];
        }
        out[i] = sum / lower[i * dim + i];
    }
}

fn back_substitute(lower: &[f64], dim: usize, position: &[f64], out: &mut [f64]) {
    for i in (0..dim).rev() {
        let mut sum = position[i];
        for j in (i + 1)..dim {
            sum -= lower[j * dim + i] * out[j];
        }
        out[i] = sum / lower[i * dim + i];
    }
}

fn shrink(m2: f64, n: f64, prior: f64, count: f64) -> f64 {
    let sample = if n > 1.0 { m2 / (n - 1.0) } else { 0.0 };
    (n / (n + count)) * sample + prior * (count / (n + count))
}

fn cap_eigenvalues(evals: &mut [f64]) {
    let hi = evals
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(VARIANCE_PRIOR);
    let lo = hi / CONDITION_CAP;
    for value in evals.iter_mut() {
        if !value.is_finite() || *value < lo {
            *value = lo;
        }
    }
}

/// Modified Gram-Schmidt. Rows that collapse are left as they were; a metric
/// constructor then rejects them. Construction only.
fn gram_schmidt(modes: &mut [f64], rank: usize, dim: usize) {
    for i in 0..rank {
        for j in 0..i {
            let left = {
                let (head, tail) = modes.split_at_mut(i * dim);
                let previous = &head[j * dim..(j + 1) * dim];
                let row = &mut tail[..dim];
                let coef = dot(previous, row);
                (coef, previous.to_vec())
            };
            let row = &mut modes[i * dim..(i + 1) * dim];
            for (slot, prev) in row.iter_mut().zip(&left.1) {
                *slot -= left.0 * prev;
            }
        }
        let row = &mut modes[i * dim..(i + 1) * dim];
        let norm = dot(row, row).sqrt();
        if norm > ORTHONORMAL_TOL {
            for slot in row.iter_mut() {
                *slot /= norm;
            }
        }
    }
}

#[cfg(test)]
use std::cell::Cell;

#[cfg(test)]
thread_local! {
    static PRODUCTS: Cell<u64> = const { Cell::new(0) };
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
fn note_product() {
    if COUNTING.with(Cell::get) {
        PRODUCTS.with(|count| count.set(count.get() + 1));
    }
}

/// Count metric products on this thread while `body` runs.
#[cfg(test)]
pub(crate) fn count_products(body: impl FnOnce()) -> u64 {
    PRODUCTS.with(|count| count.set(0));
    COUNTING.with(|flag| flag.set(true));
    body();
    COUNTING.with(|flag| flag.set(false));
    PRODUCTS.with(Cell::get)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mode_scale_matches_the_plane_sampler() {
        let modes = [1.0, 0.0];
        let metric = Metric::from_modes(2, &modes, &[2.0]).unwrap();
        let mut out = [0.0; 2];
        metric.apply(&[1.0, 1.0], &mut out).unwrap();
        assert!((out[0] - 2.0).abs() < 1e-12);
        assert!((out[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn from_modes_keeps_a_wide_scale_and_records_the_cap() {
        // Squared scale ratio 1e8. `condition_of` clamps the record, so
        // `symmetric` does not refuse. The factor itself stays 1e4.
        let modes = [1.0, 0.0, 0.0, 1.0];
        let metric = Metric::from_modes(2, &modes, &[1.0, 1.0e4]).unwrap();
        assert_eq!(metric.condition(), CONDITION_CAP);
        let mut out = [0.0; 2];
        metric.apply(&[0.0, 1.0], &mut out).unwrap();
        assert!(out[0].abs() < 1e-12);
        assert!((out[1] - 1.0e4).abs() < 1e-6);
    }

    #[test]
    fn harmonic_scales_share_the_stiff_period() {
        let hessian = [4.0, 0.0, 0.0, 1.0];
        let metric = Metric::harmonic(&hessian, 2, 2.0).unwrap();
        let mut image = [0.0; 2];
        metric.apply(&[1.0, 0.0], &mut image).unwrap();
        let sx = dot(&image, &image).sqrt();
        metric.apply(&[0.0, 1.0], &mut image).unwrap();
        let sy = dot(&image, &image).sqrt();
        assert!((sx - 1.0).abs() < 1e-8, "stiff scale {sx}");
        assert!((sy - 2.0).abs() < 1e-8, "soft scale {sy}");
    }

    #[test]
    fn covariance_and_precision_agree_on_a_diagonal() {
        let cov = [1.0, 0.0, 0.0, 4.0];
        let prec = [1.0, 0.0, 0.0, 0.25];
        let from_cov = Metric::from_covariance(&cov, 2).unwrap();
        let from_prec = Metric::from_precision(&prec, 2).unwrap();
        let mut a = [0.0; 2];
        let mut b = [0.0; 2];
        from_cov.apply(&[1.0, 1.0], &mut a).unwrap();
        from_prec.apply(&[1.0, 1.0], &mut b).unwrap();
        assert!((a[0] - b[0]).abs() < 1e-8);
        assert!((a[1] - b[1]).abs() < 1e-8);
        // L = chol(covariance) = diag(1, 2). M^{-1} is the covariance.
        assert!((a[0] - 1.0).abs() < 1e-8);
        assert!((a[1] - 2.0).abs() < 1e-8);
    }

    #[test]
    fn a_rigid_mode_adds_mass_and_keeps_a_wide_condition() {
        let metric = Metric::diagonal_plus_modes(&[1.0, 1.0], &[1.0, 0.0], &[3.0]).unwrap();
        let mut image = [0.0; 2];
        metric.apply(&[2.0, 3.0], &mut image).unwrap();
        assert!((image[0] - 1.0).abs() < 1e-8, "L x {:?}", image);
        assert!((image[1] - 3.0).abs() < 1e-8, "L x {:?}", image);
        let stiff = Metric::diagonal_plus_modes(&[1.0, 1.0], &[1.0, 0.0], &[1.0e8]).unwrap();
        assert!(stiff.condition() > CONDITION_CAP);
        assert!(stiff.condition() < MASS_CONDITION_CAP);
        let dense = [2.0, 0.0, 0.0, 2.0];
        let both = Metric::dense_plus_modes(&dense, 2, &[0.0, 1.0], &[2.0]).unwrap();
        both.apply(&[1.0, 2.0], &mut image).unwrap();
        // M = diag(2, 4), L = diag(1/sqrt(2), 0.5).
        assert!((image[0] - 2.0_f64.powf(-0.5)).abs() < 1e-8, "{:?}", image);
        assert!((image[1] - 1.0).abs() < 1e-8, "{:?}", image);
    }

    #[test]
    fn a_triangular_factor_transposes() {
        // chol([[4, 2], [2, 10]]) = [[2, 0], [1, 3]].
        let cov = [4.0, 2.0, 2.0, 10.0];
        let metric = Metric::from_covariance(&cov, 2).unwrap();
        let mut image = [0.0; 2];
        metric.apply(&[1.0, 1.0], &mut image).unwrap();
        assert!((image[0] - 2.0).abs() < 1e-8, "Lx {:?}", image);
        assert!((image[1] - 4.0).abs() < 1e-8, "Lx {:?}", image);
        metric.apply_transpose(&[1.0, 1.0], &mut image).unwrap();
        assert!((image[0] - 3.0).abs() < 1e-8, "L^T x {:?}", image);
        assert!((image[1] - 3.0).abs() < 1e-8, "L^T x {:?}", image);
    }

    #[test]
    fn jacobi_splits_a_known_pair() {
        let matrix = [2.0, 1.0, 1.0, 2.0];
        let (mut evals, _) = sym_eig(&matrix, 2).unwrap();
        evals.sort_by(|a, b| a.total_cmp(b));
        assert!((evals[0] - 1.0).abs() < 1e-8);
        assert!((evals[1] - 3.0).abs() < 1e-8);
    }

    #[test]
    fn a_quiet_coordinate_keeps_its_own_scale() {
        let mut estimator = Estimator::new(EstimatorKind::DiagonalGradient, 3).unwrap();
        for step in 0..40 {
            let sign = if step % 2 == 0 { -1.0 } else { 1.0 };
            estimator.observe(&[sign, sign, 0.0], &[sign, sign, 10.0 * sign]);
        }
        let metric = estimator.metric().unwrap();
        let mut image = [0.0; 3];
        let mut scales = [0.0; 3];
        for i in 0..3 {
            let mut axis = [0.0; 3];
            axis[i] = 1.0;
            metric.apply(&axis, &mut image).unwrap();
            scales[i] = image[i];
        }
        let mut sorted = scales;
        sorted.sort_by(|left, right| left.total_cmp(right));
        let median = sorted[1];
        assert!(
            scales[2] < 0.2 * median,
            "scales {scales:?} median {median}"
        );
        assert!(
            scales[2] < scales[0],
            "the quiet axis should stay the smallest"
        );
    }

    #[test]
    fn the_variance_floor_follows_the_coordinate_scale() {
        let mut unit = Estimator::new(EstimatorKind::Dense, 1).unwrap();
        let mut wide = Estimator::new(EstimatorKind::Dense, 1)
            .unwrap()
            .with_scale(&[100.0])
            .unwrap();
        for _ in 0..2 {
            unit.observe(&[0.0], &[0.0]);
            wide.observe(&[0.0], &[0.0]);
        }
        let unit_var = unit.shrunk_covariance()[0];
        let wide_var = wide.shrunk_covariance()[0];
        assert!((unit_var - 1.0e-3 * 5.0 / 7.0).abs() < 1.0e-12);
        assert!((wide_var / unit_var - 10_000.0).abs() < 1.0e-6);
    }

    #[test]
    fn whitening_inverts_a_diagonal_factor() {
        let metric = Metric::diagonal(&[2.0, 0.5]).unwrap();
        let mut z = [0.0; 2];
        metric.whiten(&[2.0, 0.5], &mut z).unwrap();
        assert!((z[0] - 1.0).abs() < 1e-12);
        assert!((z[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn inverse_transpose_undoes_the_transpose() {
        let metric = Metric::identity(3).unwrap();
        let x = [1.0, -2.0, 0.5];
        let mut y = [0.0; 3];
        metric.apply_inverse_transpose(&x, &mut y).unwrap();
        assert!((y[0] - x[0]).abs() < 1e-15);
        assert!((y[1] - x[1]).abs() < 1e-15);
        assert!((y[2] - x[2]).abs() < 1e-15);
        let cov = [4.0, 2.0, 2.0, 10.0];
        let dense = Metric::from_covariance(&cov, 2).unwrap();
        let v = [3.0, -1.0];
        let mut image = [0.0; 2];
        let mut back = [0.0; 2];
        dense.apply_transpose(&v, &mut image).unwrap();
        dense.apply_inverse_transpose(&image, &mut back).unwrap();
        assert!((back[0] - v[0]).abs() < 1e-10, "{back:?}");
        assert!((back[1] - v[1]).abs() < 1e-10, "{back:?}");
    }

    #[test]
    fn the_floor_uses_the_middle_scale() {
        let mut odd = vec![4.0, 0.1, 1.0];
        super::floor_scales(&mut odd, 0.2);
        assert!((odd[1] - 0.2).abs() < 1e-12);
        assert!((odd[0] - 4.0).abs() < 1e-12);
        assert!((odd[2] - 1.0).abs() < 1e-12);
        let mut even = vec![0.1, 4.0];
        super::floor_scales(&mut even, 0.2);
        assert!((even[0] - 0.41).abs() < 1e-12);
        assert!((even[1] - 4.0).abs() < 1e-12);
    }

    #[test]
    fn a_low_rank_mass_matches_the_mode_gain() {
        // Axis-aligned modes: M e_k = (d_k + c_k) e_k, so M^{-1} e_k is e_k over that sum.
        let diagonal = [1.0, 4.0, 0.25, 9.0];
        let modes = [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0,
        ];
        let trials = [
            [1.0e-3, 1.0e-3],
            [1.0, 25.0],
            [1.0e8, 1.0e-3],
            [1.0e4, 1.0e6],
        ];
        for coefficients in trials {
            let structured = Metric::diagonal_plus_modes(&diagonal, &modes, &coefficients).unwrap();
            let mut image = [0.0; 4];
            let mut got = [0.0; 4];
            for k in 0..4 {
                let mut probe = [0.0; 4];
                probe[k] = 1.0;
                let expect = if k < 2 {
                    1.0 / (diagonal[k] + coefficients[k])
                } else {
                    1.0 / diagonal[k]
                };
                structured.apply_transpose(&probe, &mut image).unwrap();
                structured.apply(&image, &mut got).unwrap();
                for (i, value) in got.iter().enumerate() {
                    if i == k {
                        let err = (value - expect).abs() / expect;
                        assert!(
                            err <= 1.0e-8,
                            "c {coefficients:?} axis {k} {value} vs {expect}"
                        );
                    } else {
                        assert!(value.abs() <= 1.0e-8, "c {coefficients:?} leak {got:?}");
                    }
                }
            }
        }
    }

    fn orthonormal_pair(dim: usize) -> Vec<f64> {
        let mut modes = vec![0.0; 2 * dim];
        let scale = (dim as f64).sqrt();
        for i in 0..dim {
            modes[i] = 1.0 / scale;
            modes[dim + i] = if i % 2 == 0 { 1.0 } else { -1.0 } / scale;
        }
        modes
    }

    fn dense_apply(matrix: &[f64], dim: usize, x: &[f64], out: &mut [f64]) {
        for (i, slot) in out.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (j, component) in x.iter().enumerate() {
                sum += matrix[i * dim + j] * component;
            }
            *slot = sum;
        }
    }

    fn solve_dense(matrix: &[f64], dim: usize, rhs: &[f64]) -> Vec<f64> {
        let mut a = matrix.to_vec();
        let mut solved = rhs.to_vec();
        for col in 0..dim {
            let mut pivot = col;
            let mut best = a[col * dim + col].abs();
            for row in (col + 1)..dim {
                let value = a[row * dim + col].abs();
                if value > best {
                    best = value;
                    pivot = row;
                }
            }
            if pivot != col {
                for j in 0..dim {
                    a.swap(col * dim + j, pivot * dim + j);
                }
                solved.swap(col, pivot);
            }
            let diag = a[col * dim + col];
            for row in (col + 1)..dim {
                let factor = a[row * dim + col] / diag;
                for j in col..dim {
                    let update = factor * a[col * dim + j];
                    a[row * dim + j] -= update;
                }
                solved[row] -= factor * solved[col];
            }
        }
        for row in (0..dim).rev() {
            let mut sum = solved[row];
            for col in (row + 1)..dim {
                sum -= a[row * dim + col] * solved[col];
            }
            solved[row] = sum / a[row * dim + row];
        }
        solved
    }

    fn relative_gap(got: &[f64], expect: &[f64]) -> f64 {
        let mut num = 0.0;
        let mut den = 0.0;
        for (left, right) in got.iter().zip(expect) {
            let delta = left - right;
            num += delta * delta;
            den += right * right;
        }
        (num / den.max(1.0e-300)).sqrt()
    }

    #[test]
    fn mixed_modes_match_a_dense_mass_and_its_inverse() {
        let diagonal = [0.3, 1.0, 4.0, 12.0, 40.0, 90.0];
        let dim = diagonal.len();
        let modes = orthonormal_pair(dim);
        let trials = [
            [1.0e-3, 2.0e-3],
            [1.0, 0.3],
            [1.0e4, 25.0],
            [1.0e8, 1.0e-3],
            [1.0e10, 0.3 * 1.0e10],
        ];
        let probes = [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.2, -0.4, 0.6, -0.1, 0.3, 0.5],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ];
        for coefficients in trials {
            let structured = Metric::diagonal_plus_modes(&diagonal, &modes, &coefficients).unwrap();
            let mut mass = vec![0.0; dim * dim];
            for i in 0..dim {
                mass[i * dim + i] = diagonal[i];
            }
            for (k, coefficient) in coefficients.iter().copied().enumerate() {
                let mode = &modes[k * dim..(k + 1) * dim];
                for i in 0..dim {
                    for j in 0..dim {
                        mass[i * dim + j] += coefficient * mode[i] * mode[j];
                    }
                }
            }
            let limit = if coefficients[0] >= 1.0e8 {
                5.0e-6
            } else {
                1.0e-9
            };
            for probe in probes {
                let mut image = [0.0; 6];
                let mut got = [0.0; 6];
                structured.apply_transpose(&probe, &mut image).unwrap();
                structured.apply(&image, &mut got).unwrap();
                let expect = solve_dense(&mass, dim, &probe);
                let forward = relative_gap(&got, &expect);
                assert!(
                    forward <= limit,
                    "forward c {coefficients:?} gap {forward} got {got:?} expect {expect:?}"
                );
                let mut whitened = [0.0; 6];
                let mut back = [0.0; 6];
                structured.whiten(&probe, &mut whitened).unwrap();
                structured
                    .apply_inverse_transpose(&whitened, &mut back)
                    .unwrap();
                let mut mass_probe = [0.0; 6];
                dense_apply(&mass, dim, &probe, &mut mass_probe);
                let inverse = relative_gap(&back, &mass_probe);
                assert!(inverse <= limit, "inverse c {coefficients:?} gap {inverse}");
            }
            let mut on_mode = [0.0; 6];
            on_mode.copy_from_slice(&modes[..dim]);
            let mut whitened = [0.0; 6];
            let mut back = [0.0; 6];
            structured.whiten(&on_mode, &mut whitened).unwrap();
            structured
                .apply_inverse_transpose(&whitened, &mut back)
                .unwrap();
            let mut mass_mode = [0.0; 6];
            dense_apply(&mass, dim, &on_mode, &mut mass_mode);
            let on_mode_gap = relative_gap(&back, &mass_mode);
            assert!(
                on_mode_gap <= limit,
                "inverse on a mixed mode c {coefficients:?} gap {on_mode_gap}"
            );
        }
    }
}
