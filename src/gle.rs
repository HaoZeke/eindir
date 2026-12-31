//! Generalized Langevin equation (GLE) colored-noise thermostat, in the
//! Markovian extended-phase-space form of Ceriotti, Bussi and Parrinello.
//!
//! The arithmetic lives in `eindir-sample`. This module keeps the signatures
//! `eindir-core` has published: ndarray matrices, `GleThermostat::step` on an
//! `(ns + 1) x dim` view, and the fitted optimal-sampling drift. The historical
//! propagator is the 20-term exponential with 10 squarings. `eindir-sample`
//! also offers a scaled exponential and the in-place smart-sampling update.

use ndarray::{Array2, ArrayViewMut2};
use rand::Rng;

pub use eindir_sample::gle::OPTIMAL_SAMPLING_NS;

/// Matrix exponential by Taylor series with scaling and squaring.
///
/// `exp(M) = (exp(M / 2^k))^{2^k}` with the inner exponential a truncated Taylor
/// series evaluated by Horner. Matches i-PI's `matrix_exp`. The historical call
/// is `n_taylor = 20`, `n_square = 10`. That fixed squaring count is not enough
/// once the 1-norm is several thousand. `eindir_sample::gle::GlePropagator::from_drift`
/// scales until the 1-norm is at most one half.
///
/// # Panics
///
/// When `m` is not square or is 0 by 0, or when `n_square` exceeds `i32::MAX`.
pub fn matrix_exp(m: &Array2<f64>, n_taylor: usize, n_square: usize) -> Array2<f64> {
    let n = m.nrows();
    assert_eq!(n, m.ncols(), "matrix_exp needs a square matrix");
    let raw = to_row_major(m);
    let mut out = vec![0.0; n * n];
    eindir_sample::gle::matrix_exp(&raw, n, n_taylor, n_square, &mut out)
        .unwrap_or_else(|err| panic!("{err}"));
    Array2::from_shape_vec((n, n), out).expect("invariant: exponential buffer is square")
}

/// Stabilised LDL^T square root: returns lower-triangular `S` with `S S^T = M`
/// for a symmetric positive-semidefinite `M`, zeroing any negative pivot.
///
/// # Panics
///
/// When `m` is not square or is 0 by 0.
pub fn ldl_sqrt(m: &Array2<f64>) -> Array2<f64> {
    let n = m.nrows();
    assert_eq!(n, m.ncols(), "ldl_sqrt needs a square matrix");
    let raw = to_row_major(m);
    let mut out = vec![0.0; n * n];
    eindir_sample::gle::ldl_sqrt(&raw, n, &mut out).unwrap_or_else(|err| panic!("{err}"));
    Array2::from_shape_vec((n, n), out).expect("invariant: factor buffer is square")
}

/// A GLE thermostat with precomputed drift and noise factors for one timestep.
pub struct GleThermostat {
    /// Number of auxiliary momenta (matrix dimension is `ns + 1`).
    pub ns: usize,
    inner: eindir_sample::gle::GlePropagator,
}

impl GleThermostat {
    /// Build from an explicit drift `a` and covariance `c` at timestep `dt`
    /// (Boltzmann constant `kb`, in reduced units `kb = 1`). `a` and `c` are
    /// `(ns+1) x (ns+1)`.
    ///
    /// The exponential uses 20 Taylor terms and 10 squarings, as before.
    ///
    /// # Panics
    ///
    /// When `a` is not square or is 0 by 0, `c` has another shape, or `dt`,
    /// `kb`, a drift entry or a covariance entry is not finite.
    pub fn new(a: &Array2<f64>, c: &Array2<f64>, dt: f64, kb: f64) -> Self {
        let n = a.nrows();
        assert_eq!(n, a.ncols(), "drift matrix must be square");
        assert_eq!(c.shape(), a.shape(), "covariance must match drift shape");
        let drift = to_row_major(a);
        let covariance = to_row_major(c);
        let inner =
            eindir_sample::gle::GlePropagator::from_drift_fixed(&drift, &covariance, n, dt, kb)
                .unwrap_or_else(|err| panic!("{err}"));
        Self { ns: n - 1, inner }
    }

    /// Canonical thermostat: `C = temperature * I`, leaving the Boltzmann
    /// momentum law invariant for any valid drift `a`.
    ///
    /// # Panics
    ///
    /// As [`GleThermostat::new`], which includes a temperature that is not finite.
    pub fn canonical(a: &Array2<f64>, dt: f64, temperature: f64, kb: f64) -> Self {
        let n = a.nrows();
        let c = Array2::<f64>::eye(n) * temperature;
        Self::new(a, &c, dt, kb)
    }

    /// Advance the auxiliary state one timestep in place. `s` is `(ns+1) x dim`;
    /// row 0 holds the physical (mass-scaled) momentum of each coordinate, rows
    /// `1..=ns` the auxiliary momenta. Applies `s <- T s + S xi`.
    ///
    /// # Panics
    ///
    /// When `s` does not have `ns + 1` rows, or when the public field `ns`
    /// no longer matches the thermostat.
    pub fn step<R: Rng + ?Sized>(&self, s: &mut ArrayViewMut2<f64>, rng: &mut R) {
        let dim = s.ncols();
        let n = self.ns + 1;
        assert_eq!(s.nrows(), n, "GLE state has the wrong number of rows");
        let mut state = vec![0.0; n * dim];
        for i in 0..n {
            for j in 0..dim {
                state[i * dim + j] = s[[i, j]];
            }
        }
        self.inner
            .step_row_major(&mut state, dim, rng)
            .unwrap_or_else(|err| panic!("{err}"));
        for i in 0..n {
            for j in 0..dim {
                s[[i, j]] = state[i * dim + j];
            }
        }
    }

    /// Draw an auxiliary state from its stationary covariance `C` (mass-scaled
    /// physical momentum in row 0), used to initialise a chain at equilibrium.
    ///
    /// # Panics
    ///
    /// When `c` is not `(ns + 1) x (ns + 1)` or `kb` is not finite.
    pub fn sample_stationary<R: Rng + ?Sized>(
        &self,
        c: &Array2<f64>,
        dim: usize,
        kb: f64,
        rng: &mut R,
    ) -> Array2<f64> {
        let n = self.ns + 1;
        assert_eq!(c.nrows(), n, "covariance must match the thermostat order");
        assert_eq!(c.ncols(), n, "covariance must be square");
        let covariance = to_row_major(c);
        let mut out = vec![0.0; n * dim];
        eindir_sample::gle::sample_stationary(&covariance, n, dim, kb, rng, &mut out)
            .unwrap_or_else(|err| panic!("{err}"));
        Array2::from_shape_vec((n, dim), out)
            .expect("invariant: stationary buffer matches the shape")
    }
}

/// Build the fitted optimal-sampling drift, scaled to characteristic frequency
/// `omega0` (the band becomes `[omega0, 100 omega0]`).
///
/// The drift has units of frequency, so the whole fitted reference scales
/// linearly: `A(omega0) = omega0 * A_ref`. Each bath is a damped-oscillator
/// block with eigenvalues `-Gamma +/- i Omega` skew-coupled to the physical
/// momentum; the oscillator and coupling terms are skew, so `A + A^T` is
/// diagonal and non-negative and the fluctuation-dissipation relation
/// `A C + C A^T = B B^T` holds for `C = I` (canonical sampling).
///
/// # Panics
///
/// When `omega0` is not finite and positive.
pub fn optimal_sampling_drift(omega0: f64) -> Array2<f64> {
    assert!(omega0 > 0.0, "omega0 must be positive");
    let n = OPTIMAL_SAMPLING_NS + 1;
    let raw = eindir_sample::gle::optimal_sampling_drift_vec(omega0)
        .unwrap_or_else(|err| panic!("{err}"));
    Array2::from_shape_vec((n, n), raw).expect("invariant: drift buffer matches the shape")
}

fn to_row_major(m: &Array2<f64>) -> Vec<f64> {
    let (rows, cols) = m.dim();
    let mut raw = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            raw[i * cols + j] = m[[i, j]];
        }
    }
    raw
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;
    use ndarray::Array1;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn matrix_exp_diagonal_and_zero() {
        let z = Array2::<f64>::zeros((3, 3));
        let e0 = matrix_exp(&z, 20, 10);
        assert!(
            (&e0 - &Array2::<f64>::eye(3))
                .iter()
                .all(|v| v.abs() < 1e-12)
        );
        let d = Array2::from_diag(&Array1::from_vec(vec![0.5, -1.0, 2.0]));
        let ed = matrix_exp(&d, 20, 10);
        for (i, val) in [0.5f64.exp(), (-1.0f64).exp(), 2.0f64.exp()]
            .iter()
            .enumerate()
        {
            assert!((ed[[i, i]] - val).abs() < 1e-10, "exp diag {i}");
        }
    }

    #[test]
    fn ldl_sqrt_reconstructs() {
        let m = ndarray::array![[4.0, 2.0, 0.5], [2.0, 3.0, 1.0], [0.5, 1.0, 2.0]];
        let s = ldl_sqrt(&m);
        let rebuilt = s.dot(&s.t());
        assert!((&rebuilt - &m).iter().all(|v| v.abs() < 1e-10));
    }

    #[test]
    fn optimal_drift_satisfies_fluctuation_dissipation() {
        let a = optimal_sampling_drift(1.0);
        let sym = &a + &a.t();
        for i in 0..sym.nrows() {
            assert!(sym[[i, i]] >= -1e-12, "diagonal {i} negative");
            for j in 0..sym.ncols() {
                if i != j {
                    assert!(
                        sym[[i, j]].abs() < 1e-12,
                        "off-diagonal not skew at {i},{j}"
                    );
                }
            }
        }
    }

    #[test]
    fn canonical_thermostat_preserves_covariance() {
        let a = optimal_sampling_drift(1.0);
        let dt = 0.01;
        let temp = 1.0;
        let gle = GleThermostat::canonical(&a, dt, temp, 1.0);
        let c = Array2::<f64>::eye(a.nrows()) * temp;
        let mut rng = StdRng::seed_from_u64(0);
        let trials = 40000;
        let mut var0 = 0.0;
        for _ in 0..trials {
            let mut s = gle.sample_stationary(&c, 1, 1.0, &mut rng);
            gle.step(&mut s.view_mut(), &mut rng);
            var0 += s[[0, 0]] * s[[0, 0]];
        }
        var0 /= trials as f64;
        assert!(
            (var0 - temp).abs() < 0.05,
            "momentum variance drifted: {var0}"
        );
    }
}
