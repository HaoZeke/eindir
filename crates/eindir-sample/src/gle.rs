//! Generalized Langevin colored-noise propagator.
//!
//! The Markovian extended-phase-space form is the one in Ceriotti, Bussi and
//! Parrinello, J. Chem. Theory Comput. 6, 1170 (2010), as implemented by
//! i-PI's `ThermoGLE`. A physical momentum is stacked with auxiliary momenta.
//! `T = exp(-dt A)` advances the stack and the noise factor `S` satisfies
//! `S S^T = k_B (C - T C T^T)`. For canonical sampling `C = temperature I`,
//! so the physical momentum keeps the Boltzmann variance `k_B temperature`
//! for any stable drift `A`.
//!
//! [`crate::gle::matrix_exp`] and [`crate::gle::ldl_sqrt`] are the eindir
//! implementations of i-PI's Taylor scaling-and-squaring and stabilised
//! LDL^T square root, moved here unchanged.
//! [`crate::gle::GlePropagator::canonical`] chooses the number of squarings
//! from the 1-norm. The historical call with 10 squarings is
//! [`crate::gle::matrix_exp`] itself. It loses the exponential once
//! `||-dt A||_1` is several thousand. See the tests.
//!
//! [`crate::gle::VelocityGle`] is the in-place update rgflux's engine can call: one stack
//! per coordinate, a per-coordinate mass, and the same update on the tangent
//! of one Cartesian constraint. The published 7 by 7 smart-sampling drift is
//! the GLE4MD matrix copied in rgflux from the atomistic cookbook
//! (<https://atomistic-cookbook.org/examples/thermostats/thermostats.html>).
//! It is stored in atomic units. The caller multiplies by the factor that
//! converts those units into the engine's time unit. This crate does not
//! convert units.
//!
//! Noise draws go through [`crate::momentum::UnitNormal`]. The default
//! implementation is [`rand_distr::StandardNormal`], which is what
//! `eindir_core::gle` already used. A caller with its own stream, such as
//! rgflux's Box-Muller pair, implements the trait and keeps that stream.

use crate::error::Error;
use crate::momentum::UnitNormal;
use rgsafemath_core::Sum2;

type Result<T> = core::result::Result<T, Error>;

/// Matrix order of the published smart-sampling drift, physical momentum plus auxiliaries.
pub const SMART_SAMPLING_ORDER: usize = 7;

/// Taylor terms in [`matrix_exp`].
///
/// i-PI's `matrix_exp`, and the eindir function this one replaces, both use 20.
pub const MATRIX_EXP_TAYLOR: usize = 20;

/// Squarings hard-coded by the historical eindir thermostat constructor.
///
/// Enough while `||M||_1 / 2^10` stays small. [`GlePropagator::canonical`]
/// does not use this fixed count.
pub const MATRIX_EXP_SQUARES: usize = 10;

/// Scaled 1-norm at which the Taylor series is evaluated.
///
/// The propagator in rgflux scales until the 1-norm is at most one half, so
/// that a short Taylor polynomial is accurate. Higham, Functions of Matrices,
/// Society for Industrial and Applied Mathematics, 2008, chapter 10, is the
/// scaling-and-squaring method.
pub const MATRIX_EXP_SCALED_NORM: f64 = 0.5;

/// Drift `A` in atomic units for the published 2 ps smart-sampling GLE.
///
/// Row-major. Copied from the cookbook matrix that rgflux stores as
/// `SMART_SAMPLING_A_AU`. The generator's target was the most efficient
/// sampling on a 2 ps window (GLE4MD, <https://gle4md.org>).
pub const SMART_SAMPLING_A_AU: [[f64; SMART_SAMPLING_ORDER]; SMART_SAMPLING_ORDER] = [
    [
        8.191023526179e-4,
        8.328506066524e-3,
        1.657771834013e-3,
        9.736989925341e-4,
        2.841803794895e-4,
        -3.176846864198e-5,
        -2.967010478210e-4,
    ],
    [
        -8.389856546341e-4,
        2.405526974742e-2,
        -1.507872374848e-2,
        2.589784240185e-3,
        1.516783633362e-3,
        -5.958833418565e-4,
        4.198422349789e-4,
    ],
    [
        7.798710586406e-4,
        1.507872374848e-2,
        8.569039501219e-3,
        6.001000899602e-3,
        1.062029383877e-3,
        1.093939147968e-3,
        -2.661575532976e-3,
    ],
    [
        -9.676783161546e-4,
        -2.589784240185e-3,
        -6.001000899602e-3,
        2.680459336535e-5,
        -5.214694469742e-5,
        4.231304910751e-4,
        -2.104894919743e-5,
    ],
    [
        -2.841997149166e-4,
        -1.516783633362e-3,
        -1.062029383877e-3,
        5.214694469742e-5,
        1.433903506353e-9,
        -4.241574212449e-5,
        7.910178912362e-5,
    ],
    [
        3.333208286893e-5,
        5.958833418565e-4,
        -1.093939147968e-3,
        -4.231304910751e-4,
        4.241574212449e-5,
        2.385554468441e-8,
        -3.139255482869e-5,
    ],
    [
        2.967533789056e-4,
        -4.198422349789e-4,
        2.661575532976e-3,
        2.104894919743e-5,
        -7.910178912362e-5,
        3.139255482869e-5,
        2.432567259684e-11,
    ],
];

/// Fitted optimal-sampling baths `(Omega, Gamma, coupling)` on the band `[1, 100]`.
///
/// Six damped-oscillator pairs, moved from `eindir_core`. The frequencies were
/// fit to raise the worst normalised sampling efficiency on that band. The
/// companion fit is reproduced by `anneal/experiments/colored_noise_sampling.py`.
const OPTIMAL_SAMPLING_REF: [(f64, f64, f64); 6] = [
    (4.008052, 90.290099, 0.833024),
    (93.560269, 37.509324, 40.162773),
    (49.838463, 16.822080, 13.008423),
    (0.664421, 281.450678, 6.977272),
    (148.046748, 79.296860, 0.552854),
    (5.859307, 323.666216, 0.567559),
];

/// `(0, 0)` entry of the reference drift, the anchor friction at `omega0 = 1`.
const OPTIMAL_SAMPLING_REF_ANCHOR: f64 = 0.664421;

/// Auxiliary momenta in [`optimal_sampling_drift`].
pub const OPTIMAL_SAMPLING_NS: usize = 2 * OPTIMAL_SAMPLING_REF.len();

/// `exp(M)` by Taylor series with a caller-chosen number of squarings.
///
/// `out` is row-major of order `n`. This is the eindir algorithm: scale by
/// `2^n_square`, Horner-evaluate `n_taylor` terms, then square `n_square` times.
///
/// # Errors
///
/// Shape errors, a zero order, or a squaring count that does not fit in `i32`.
pub fn matrix_exp(
    m: &[f64],
    n: usize,
    n_taylor: usize,
    n_square: usize,
    out: &mut [f64],
) -> Result<()> {
    check_square(m, n, "matrix exponential")?;
    check_square(out, n, "matrix exponential output")?;
    let squares = i32::try_from(n_square).map_err(|_| Error::Invalid("too many squarings"))?;
    let mut tc = vec![0.0; n_taylor + 1];
    tc[0] = 1.0;
    for i in 0..n_taylor {
        tc[i + 1] = tc[i] / (f64::from(u32::try_from(i).unwrap_or(u32::MAX)) + 1.0);
    }
    let scale = 2f64.powi(squares);
    let mut sm = vec![0.0; n * n];
    for (scaled, value) in sm.iter_mut().zip(m) {
        *scaled = value / scale;
    }
    let mut em = vec![0.0; n * n];
    let mut acc = vec![0.0; n * n];
    for i in 0..n {
        em[at(n, i, i)] = tc[n_taylor];
    }
    for i in (0..n_taylor).rev() {
        matmul(&sm, &em, n, &mut acc);
        em.copy_from_slice(&acc);
        for k in 0..n {
            em[at(n, k, k)] += tc[i];
        }
    }
    for _ in 0..n_square {
        matmul(&em, &em, n, &mut acc);
        em.copy_from_slice(&acc);
    }
    out.copy_from_slice(&em);
    Ok(())
}

/// How many squarings bring the 1-norm down to [`MATRIX_EXP_SCALED_NORM`].
///
/// # Errors
///
/// The norm is non-finite, or 64 squarings are not enough.
pub fn squarings_for_norm(norm: f64) -> Result<usize> {
    if !norm.is_finite() || norm < 0.0 {
        return Err(Error::Invalid("matrix 1-norm"));
    }
    let mut squares = 0usize;
    let mut scaled = norm;
    while scaled > MATRIX_EXP_SCALED_NORM {
        if squares >= 64 {
            return Err(Error::Invalid("matrix exponential did not scale"));
        }
        scaled *= 0.5;
        squares += 1;
    }
    Ok(squares)
}

/// Row-sum 1-norm of a row-major square matrix.
///
/// # Errors
///
/// The slice is not `n * n`, or `n` is zero.
pub fn one_norm(m: &[f64], n: usize) -> Result<f64> {
    check_square(m, n, "1-norm")?;
    let mut norm = 0.0;
    for row in 0..n {
        let mut sum = 0.0;
        for col in 0..n {
            sum += m[at(n, row, col)].abs();
        }
        if sum > norm {
            norm = sum;
        }
    }
    Ok(norm)
}

/// Lower-triangular `S` with `S S^T = M` for symmetric positive-semidefinite `M`.
///
/// A negative pivot is replaced by zero, which is i-PI's `stab_cholesky`.
/// A zero pivot contributes a zero column of `S`, so the garbage that a skipped
/// division would leave in `L` does not enter `S`.
///
/// # Errors
///
/// Shape errors or a zero order.
pub fn ldl_sqrt(m: &[f64], n: usize, out: &mut [f64]) -> Result<()> {
    check_square(m, n, "LDL square root")?;
    check_square(out, n, "LDL square root output")?;
    let mut l = vec![0.0; n * n];
    let mut d = vec![0.0; n];
    for i in 0..n {
        l[at(n, i, i)] = 1.0;
        for j in 0..i {
            let mut v = Sum2::new();
            v.add(m[at(n, i, j)]);
            for k in 0..j {
                v.add(-(l[at(n, i, k)] * l[at(n, j, k)] * d[k]));
            }
            let mut val = v.value();
            if d[j] != 0.0 {
                val /= d[j];
            }
            l[at(n, i, j)] = val;
        }
        let mut dii = Sum2::new();
        dii.add(m[at(n, i, i)]);
        for k in 0..i {
            dii.add(-(l[at(n, i, k)] * l[at(n, i, k)] * d[k]));
        }
        d[i] = dii.value();
    }
    out.fill(0.0);
    for j in 0..n {
        let root = if d[j] > 0.0 { d[j].sqrt() } else { 0.0 };
        for i in j..n {
            out[at(n, i, j)] = l[at(n, i, j)] * root;
        }
    }
    Ok(())
}

/// Precomputed `T` and `S` for one timestep.
#[derive(Clone, Debug)]
pub struct GlePropagator {
    n: usize,
    transition: Vec<f64>,
    noise: Vec<f64>,
}

/// Noise and next-state buffers for [`GlePropagator::step_buffered`].
pub struct GleWorkspace {
    /// Standard normals, length `order * dim`.
    pub noise: Vec<f64>,
    /// Next state, length `order * dim`.
    pub next: Vec<f64>,
}

impl GleWorkspace {
    /// Two buffers of length `order * dim`.
    #[must_use]
    pub fn new(order: usize, dim: usize) -> Self {
        let need = order.saturating_mul(dim);
        Self {
            noise: vec![0.0; need],
            next: vec![0.0; need],
        }
    }
}

impl GlePropagator {
    /// Matrix order `ns + 1`.
    #[must_use]
    pub fn order(&self) -> usize {
        self.n
    }

    /// Number of auxiliary momenta.
    #[must_use]
    pub fn auxiliaries(&self) -> usize {
        self.n - 1
    }

    /// Row-major `T = exp(-dt A)`.
    #[must_use]
    pub fn transition(&self) -> &[f64] {
        &self.transition
    }

    /// Row-major noise factor `S`.
    #[must_use]
    pub fn noise_root(&self) -> &[f64] {
        &self.noise
    }

    /// Propagator with the historical 20-term, 10-squaring exponential.
    ///
    /// This is what `eindir_core::gle::GleThermostat::new` computes.
    ///
    /// # Errors
    ///
    /// The matrices disagree in shape, or a required value is non-finite.
    pub fn from_drift_fixed(
        drift: &[f64],
        covariance: &[f64],
        n: usize,
        dt: f64,
        kb: f64,
    ) -> Result<Self> {
        Self::from_drift_counted(
            drift,
            covariance,
            n,
            dt,
            kb,
            MATRIX_EXP_TAYLOR,
            MATRIX_EXP_SQUARES,
        )
    }

    /// Propagator whose exponential is scaled to [`MATRIX_EXP_SCALED_NORM`].
    ///
    /// # Errors
    ///
    /// See [`Self::from_drift_fixed`].
    pub fn from_drift(
        drift: &[f64],
        covariance: &[f64],
        n: usize,
        dt: f64,
        kb: f64,
    ) -> Result<Self> {
        check_square(drift, n, "GLE drift")?;
        let mut scaled = vec![0.0; n * n];
        for (slot, value) in scaled.iter_mut().zip(drift) {
            *slot = -dt * value;
        }
        let squares = squarings_for_norm(one_norm(&scaled, n)?)?;
        Self::from_drift_counted(drift, covariance, n, dt, kb, MATRIX_EXP_TAYLOR, squares)
    }

    /// Canonical covariance `C = temperature I`.
    ///
    /// The exponential is the scaled one from [`Self::from_drift`].
    ///
    /// # Errors
    ///
    /// See [`Self::from_drift`]. `temperature` and `kb` must be finite and non-negative.
    pub fn canonical(drift: &[f64], n: usize, dt: f64, temperature: f64, kb: f64) -> Result<Self> {
        if !temperature.is_finite() || temperature < 0.0 || !kb.is_finite() || kb < 0.0 {
            return Err(Error::Invalid(
                "canonical GLE temperature and kB must be finite and non-negative",
            ));
        }
        let mut covariance = vec![0.0; n * n];
        for i in 0..n {
            covariance[at(n, i, i)] = temperature;
        }
        Self::from_drift(drift, &covariance, n, dt, kb)
    }

    /// Same as [`Self::canonical`] but with the historical fixed exponential.
    ///
    /// # Errors
    ///
    /// See [`Self::canonical`].
    pub fn canonical_fixed(
        drift: &[f64],
        n: usize,
        dt: f64,
        temperature: f64,
        kb: f64,
    ) -> Result<Self> {
        if !temperature.is_finite() || temperature < 0.0 || !kb.is_finite() || kb < 0.0 {
            return Err(Error::Invalid(
                "canonical GLE temperature and kB must be finite and non-negative",
            ));
        }
        let mut covariance = vec![0.0; n * n];
        for i in 0..n {
            covariance[at(n, i, i)] = temperature;
        }
        Self::from_drift_fixed(drift, &covariance, n, dt, kb)
    }

    fn from_drift_counted(
        drift: &[f64],
        covariance: &[f64],
        n: usize,
        dt: f64,
        kb: f64,
        n_taylor: usize,
        n_square: usize,
    ) -> Result<Self> {
        check_square(drift, n, "GLE drift")?;
        check_square(covariance, n, "GLE covariance")?;
        if !dt.is_finite() || !kb.is_finite() {
            return Err(Error::Invalid("GLE timestep or kB"));
        }
        if drift.iter().any(|value| !value.is_finite()) {
            return Err(Error::Invalid("GLE drift"));
        }
        if covariance.iter().any(|value| !value.is_finite()) {
            return Err(Error::Invalid("GLE covariance"));
        }
        let mut scaled = vec![0.0; n * n];
        for (slot, value) in scaled.iter_mut().zip(drift) {
            *slot = -dt * value;
        }
        let mut transition = vec![0.0; n * n];
        matrix_exp(&scaled, n, n_taylor, n_square, &mut transition)?;
        let noise = noise_root(&transition, covariance, n, kb)?;
        Ok(Self {
            n,
            transition,
            noise,
        })
    }

    /// Advance a row-major state of shape `(order, dim)`.
    ///
    /// Standard normals are drawn in that same row-major order, which is the
    /// order `eindir_core::gle::GleThermostat::step` uses.
    ///
    /// # Errors
    ///
    /// `state` is not `order * dim`.
    pub fn step_row_major<N: UnitNormal + ?Sized>(
        &self,
        state: &mut [f64],
        dim: usize,
        rng: &mut N,
    ) -> Result<()> {
        let n = self.n;
        let need = n
            .checked_mul(dim)
            .ok_or(Error::Invalid("GLE state overflow"))?;
        if state.len() != need {
            return Err(Error::Dimension {
                expected: need,
                got: state.len(),
            });
        }
        let mut work = GleWorkspace::new(n, dim);
        self.step_buffered(state, dim, rng, &mut work)
    }

    /// One step into caller buffers.
    ///
    /// `work.noise` and `work.next` must each hold `order * dim` entries.
    /// The propagator does not allocate.
    ///
    /// # Errors
    ///
    /// [`Error`] when the state length or a buffer length is wrong.
    pub fn step_buffered<N: UnitNormal + ?Sized>(
        &self,
        state: &mut [f64],
        dim: usize,
        rng: &mut N,
        work: &mut GleWorkspace,
    ) -> Result<()> {
        let n = self.order();
        let need = n * dim;
        if state.len() != need || work.noise.len() != need || work.next.len() != need {
            return Err(Error::Dimension {
                expected: need,
                got: state.len(),
            });
        }
        for value in &mut work.noise {
            *value = rng.unit_normal();
        }
        apply_affine(
            &self.transition,
            &self.noise,
            state,
            &work.noise,
            n,
            dim,
            &mut work.next,
        );
        state.copy_from_slice(&work.next);
        Ok(())
    }
}

/// Draw `S xi` with `S S^T = k_B C`, into a row-major `(n, dim)` buffer.
///
/// This is the stationary draw of the extended momentum. Normals are consumed
/// in row-major order.
///
/// # Errors
///
/// Shape errors, or a non-finite covariance.
pub fn sample_stationary<N: UnitNormal + ?Sized>(
    covariance: &[f64],
    n: usize,
    dim: usize,
    kb: f64,
    rng: &mut N,
    out: &mut [f64],
) -> Result<()> {
    check_square(covariance, n, "stationary covariance")?;
    if !kb.is_finite() {
        return Err(Error::Invalid("kB"));
    }
    let need = n
        .checked_mul(dim)
        .ok_or(Error::Invalid("stationary draw overflow"))?;
    if out.len() != need {
        return Err(Error::Dimension {
            expected: need,
            got: out.len(),
        });
    }
    let mut scaled = vec![0.0; n * n];
    for (slot, value) in scaled.iter_mut().zip(covariance) {
        *slot = value * kb;
    }
    let mut root = vec![0.0; n * n];
    ldl_sqrt(&scaled, n, &mut root)?;
    let mut xi = vec![0.0; need];
    for value in &mut xi {
        *value = rng.unit_normal();
    }
    for i in 0..n {
        for j in 0..dim {
            let mut acc = 0.0;
            for k in 0..n {
                acc += root[at(n, i, k)] * xi[k * dim + j];
            }
            out[i * dim + j] = acc;
        }
    }
    Ok(())
}

/// Fitted optimal-sampling drift scaled to characteristic frequency `omega0`.
///
/// The band is `[omega0, 100 omega0]`. `A(omega0) = omega0 A_ref`. Each bath is
/// a damped oscillator, skew-coupled to the physical momentum, so `A + A^T` is
/// diagonal and non-negative and the fluctuation-dissipation relation holds
/// for `C = I`.
///
/// # Errors
///
/// `omega0` is not finite and positive, or `out` is not `(ns + 1)^2`.
pub fn optimal_sampling_drift(omega0: f64, out: &mut [f64]) -> Result<()> {
    let n = OPTIMAL_SAMPLING_NS + 1;
    check_square(out, n, "optimal-sampling drift")?;
    if !omega0.is_finite() || omega0 <= 0.0 {
        return Err(Error::Invalid("omega0 must be finite and positive"));
    }
    out.fill(0.0);
    out[at(n, 0, 0)] = OPTIMAL_SAMPLING_REF_ANCHOR * omega0;
    for (k, &(omega_k, gamma_k, c_k)) in OPTIMAL_SAMPLING_REF.iter().enumerate() {
        let i1 = 1 + 2 * k;
        let i2 = 2 + 2 * k;
        out[at(n, i1, i1)] = gamma_k * omega0;
        out[at(n, i2, i2)] = gamma_k * omega0;
        out[at(n, i1, i2)] = -omega_k * omega0;
        out[at(n, i2, i1)] = omega_k * omega0;
        out[at(n, 0, i1)] = c_k * omega0;
        out[at(n, i1, 0)] = -c_k * omega0;
    }
    Ok(())
}

/// Allocate the drift from [`optimal_sampling_drift`].
///
/// # Errors
///
/// See [`optimal_sampling_drift`].
pub fn optimal_sampling_drift_vec(omega0: f64) -> Result<Vec<f64>> {
    let n = OPTIMAL_SAMPLING_NS + 1;
    let mut out = vec![0.0; n * n];
    optimal_sampling_drift(omega0, &mut out)?;
    Ok(out)
}

/// In-place GLE velocity update with one auxiliary stack per degree of freedom.
///
/// Inactive until [`Self::install_drift`] or [`Self::install_smart_sampling`].
/// The propagator is rebuilt when `dt` or `kT` changes and is reused otherwise,
/// so a step does not allocate after the first call at a given size.
#[derive(Clone, Debug)]
pub struct VelocityGle {
    n: usize,
    drift: Vec<f64>,
    active: bool,
    cached_dt: Option<f64>,
    cached_kbt: Option<f64>,
    basis_key: Option<u64>,
    propagator: Option<GlePropagator>,
    /// Copies of `T` and `S` taken when the cache is filled, so a step can
    /// move them aside without allocating.
    cached_transition: Vec<f64>,
    cached_diffusion: Vec<f64>,
    auxiliaries: Vec<f64>,
    auxiliaries_ready: bool,
    noise: Vec<f64>,
    stack: Vec<f64>,
    next_stack: Vec<f64>,
    axis: Vec<f64>,
    mode: Vec<f64>,
    reflected: Vec<f64>,
    householder: Vec<f64>,
}

impl VelocityGle {
    /// A thermostat that leaves velocities untouched.
    #[must_use]
    pub fn inactive() -> Self {
        Self {
            n: 0,
            drift: Vec::new(),
            active: false,
            cached_dt: None,
            cached_kbt: None,
            basis_key: None,
            propagator: None,
            cached_transition: Vec::new(),
            cached_diffusion: Vec::new(),
            auxiliaries: Vec::new(),
            auxiliaries_ready: false,
            noise: Vec::new(),
            stack: Vec::new(),
            next_stack: Vec::new(),
            axis: Vec::new(),
            mode: Vec::new(),
            reflected: Vec::new(),
            householder: Vec::new(),
        }
    }

    /// Whether a colored-noise step is installed.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Matrix order, or zero when inactive.
    #[must_use]
    pub fn order(&self) -> usize {
        self.n
    }

    /// The cached propagator, if a step has built it.
    #[must_use]
    pub fn propagator(&self) -> Option<&GlePropagator> {
        self.propagator.as_ref()
    }

    /// Forget the auxiliary momenta so the next step redraws them.
    pub fn invalidate(&mut self) {
        self.auxiliaries_ready = false;
    }

    /// Install a drift of order `n` and drop the cached propagator.
    ///
    /// `dof` is the number of Cartesian velocities the next in-place step sees.
    ///
    /// # Errors
    ///
    /// The drift is not `n * n`, `n < 2`, or an entry is non-finite.
    pub fn install_drift(&mut self, drift: &[f64], n: usize, dof: usize) -> Result<()> {
        check_square(drift, n, "GLE drift")?;
        if n < 2 {
            return Err(Error::Invalid(
                "GLE drift needs a physical momentum and one auxiliary",
            ));
        }
        if drift.iter().any(|value| !value.is_finite()) {
            return Err(Error::Invalid("GLE drift"));
        }
        self.active = true;
        self.n = n;
        self.drift.clear();
        self.drift.extend_from_slice(drift);
        self.cached_dt = None;
        self.cached_kbt = None;
        self.basis_key = None;
        self.propagator = None;
        self.cached_transition.clear();
        self.cached_diffusion.clear();
        self.auxiliaries_ready = false;
        self.resize_cartesian(dof);
        Ok(())
    }

    /// Install [`SMART_SAMPLING_A_AU`] multiplied by `scale`.
    ///
    /// `scale = 1` keeps atomic units. An engine multiplies by the number of
    /// atomic time units in one of its time units.
    ///
    /// # Errors
    ///
    /// `scale` is not finite and positive. See [`Self::install_drift`].
    pub fn install_smart_sampling(&mut self, scale: f64, dof: usize) -> Result<()> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Error::Invalid(
                "smart-sampling scale must be finite and positive",
            ));
        }
        let n = SMART_SAMPLING_ORDER;
        let mut drift = vec![0.0; n * n];
        for row in 0..n {
            for col in 0..n {
                drift[at(n, row, col)] = SMART_SAMPLING_A_AU[row][col] * scale;
            }
        }
        self.install_drift(&drift, n, dof)
    }

    /// One velocity update. `velocities[i]` is Cartesian and has mass `masses[i]`.
    ///
    /// The stack's physical component is `velocity * sqrt(mass)`. Auxiliaries
    /// are stored mass-weighted, with stationary variance `kT`.
    ///
    /// # Errors
    ///
    /// Lengths differ, a mass is not finite and positive, `dt` is not finite
    /// and positive, or `kT` is not finite and non-negative.
    pub fn apply_in_place<N: UnitNormal + ?Sized>(
        &mut self,
        velocities: &mut [f64],
        masses: &[f64],
        rng: &mut N,
        kbt: f64,
        dt: f64,
    ) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        self.prepare_cartesian(velocities, masses, kbt, dt)?;
        if self.basis_key.is_some() {
            self.basis_key = None;
            self.auxiliaries_ready = false;
        }
        self.ensure_propagator(dt, kbt)?;
        if !self.auxiliaries_ready {
            self.draw_auxiliaries(rng, kbt);
        }
        let n = self.n;
        for i in 0..velocities.len() {
            for value in &mut self.noise[i * n..(i + 1) * n] {
                *value = rng.unit_normal();
            }
        }
        let transition = std::mem::take(&mut self.cached_transition);
        let diffusion = std::mem::take(&mut self.cached_diffusion);
        let updated = self.apply_cartesian_stacks(velocities, masses, &transition, &diffusion);
        self.cached_transition = transition;
        self.cached_diffusion = diffusion;
        updated
    }

    /// GLE on the mass-weighted tangent of one Cartesian normal.
    ///
    /// The constrained momentum is zero and has no auxiliary stack. Free
    /// momenta are Householder coordinates orthogonal to `M^{-1/2} n`, each
    /// with variance `kT`. On return, `n · velocity = 0`.
    ///
    /// A change of the mass-weighted axis drops the auxiliary stack. The same
    /// normal with different masses is a different axis. Checking the
    /// velocities and masses does not resize that stack, so a repeated axis
    /// keeps the auxiliary momenta.
    ///
    /// # Errors
    ///
    /// See [`Self::apply_in_place`]. The normal must be finite and not orthogonal
    /// to every finite positive mass.
    pub fn apply_on_tangent<N: UnitNormal + ?Sized>(
        &mut self,
        velocities: &mut [f64],
        masses: &[f64],
        normal: &[f64],
        rng: &mut N,
        kbt: f64,
        dt: f64,
    ) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        if normal.len() != masses.len() {
            return Err(Error::Dimension {
                expected: masses.len(),
                got: normal.len(),
            });
        }
        Self::validate_cartesian(velocities, masses, kbt, dt)?;
        let dof = velocities.len();
        if dof == 0 {
            return Err(Error::Invalid("GLE tangent velocities are empty"));
        }
        self.resize_tangent(dof);
        mass_weighted_axis(normal, masses, &mut self.axis)?;
        let key = normal_key(&self.axis);
        if dof == 1 {
            velocities[0] = 0.0;
            self.auxiliaries.clear();
            self.auxiliaries_ready = false;
            self.basis_key = None;
            return Ok(());
        }
        let tangent = dof - 1;
        let extra = self.n - 1;
        let width = tangent * extra;
        if self.basis_key != Some(key) || self.auxiliaries.len() != width {
            self.basis_key = Some(key);
            self.auxiliaries.resize(width, 0.0);
            self.auxiliaries_ready = false;
        }
        self.ensure_propagator(dt, kbt)?;
        if !self.auxiliaries_ready {
            self.draw_auxiliaries(rng, kbt);
        }
        for i in 0..dof {
            self.mode[i] = velocities[i] * masses[i].sqrt();
        }
        let mut parallel = 0.0;
        for i in 0..dof {
            parallel += self.axis[i] * self.mode[i];
        }
        for i in 0..dof {
            self.mode[i] -= parallel * self.axis[i];
        }
        let scale = householder_into(&self.axis, &mut self.householder)?;
        apply_householder(&self.householder, scale, &self.mode, &mut self.reflected);
        self.mode.copy_from_slice(&self.reflected);
        let n = self.n;
        if self.noise.len() != tangent * n {
            self.noise.resize(tangent * n, 0.0);
        }
        for value in &mut self.noise {
            *value = rng.unit_normal();
        }
        let transition = std::mem::take(&mut self.cached_transition);
        let diffusion = std::mem::take(&mut self.cached_diffusion);
        let updated =
            self.apply_tangent_stacks(tangent, &scale, &transition, &diffusion, velocities, masses);
        self.cached_transition = transition;
        self.cached_diffusion = diffusion;
        updated
    }

    fn apply_tangent_stacks(
        &mut self,
        tangent: usize,
        scale: &f64,
        transition: &[f64],
        diffusion: &[f64],
        velocities: &mut [f64],
        masses: &[f64],
    ) -> Result<()> {
        let n = self.n;
        let extra = n - 1;
        let scale = *scale;
        for a in 0..tangent {
            self.stack[0] = self.mode[a + 1];
            for component in 0..extra {
                self.stack[component + 1] = self.auxiliaries[a * extra + component];
            }
            affine_stack(
                transition,
                diffusion,
                &self.stack,
                &self.noise[a * n..(a + 1) * n],
                n,
                &mut self.next_stack,
            )?;
            self.mode[a + 1] = self.next_stack[0];
            for component in 0..extra {
                self.auxiliaries[a * extra + component] = self.next_stack[component + 1];
            }
        }
        self.mode[0] = 0.0;
        apply_householder(&self.householder, scale, &self.mode, &mut self.reflected);
        for i in 0..velocities.len() {
            let updated = self.reflected[i] / masses[i].sqrt();
            if !updated.is_finite() {
                return Err(Error::Invalid("GLE tangent velocity"));
            }
            velocities[i] = updated;
        }
        Ok(())
    }

    fn apply_cartesian_stacks(
        &mut self,
        velocities: &mut [f64],
        masses: &[f64],
        transition: &[f64],
        diffusion: &[f64],
    ) -> Result<()> {
        let n = self.n;
        let extra = n - 1;
        for i in 0..velocities.len() {
            let root = masses[i].sqrt();
            self.stack[0] = velocities[i] * root;
            for component in 0..extra {
                self.stack[component + 1] = self.auxiliaries[i * extra + component];
            }
            affine_stack(
                transition,
                diffusion,
                &self.stack,
                &self.noise[i * n..(i + 1) * n],
                n,
                &mut self.next_stack,
            )?;
            let updated = self.next_stack[0] / root;
            if !updated.is_finite() {
                return Err(Error::Invalid("GLE velocity"));
            }
            velocities[i] = updated;
            for component in 0..extra {
                self.auxiliaries[i * extra + component] = self.next_stack[component + 1];
            }
        }
        Ok(())
    }

    /// Check a Cartesian velocity and its masses. Does not resize buffers.
    fn validate_cartesian(velocities: &[f64], masses: &[f64], kbt: f64, dt: f64) -> Result<()> {
        if velocities.len() != masses.len() {
            return Err(Error::Dimension {
                expected: masses.len(),
                got: velocities.len(),
            });
        }
        if !dt.is_finite() || dt <= 0.0 || !kbt.is_finite() || kbt < 0.0 {
            return Err(Error::Invalid(
                "GLE step requires a positive timestep and non-negative kT",
            ));
        }
        for (velocity, mass) in velocities.iter().zip(masses) {
            if !velocity.is_finite() {
                return Err(Error::Invalid("GLE velocity"));
            }
            if !mass.is_finite() || *mass <= 0.0 {
                return Err(Error::Invalid("GLE mass must be finite and positive"));
            }
        }
        Ok(())
    }

    fn prepare_cartesian(
        &mut self,
        velocities: &[f64],
        masses: &[f64],
        kbt: f64,
        dt: f64,
    ) -> Result<()> {
        Self::validate_cartesian(velocities, masses, kbt, dt)?;
        self.resize_cartesian(velocities.len());
        Ok(())
    }

    fn resize_cartesian(&mut self, dof: usize) {
        let n = self.n;
        let extra = n.saturating_sub(1);
        let width = dof.saturating_mul(extra);
        if self.auxiliaries.len() != width {
            self.auxiliaries.resize(width, 0.0);
            self.auxiliaries_ready = false;
        }
        let noise = dof.saturating_mul(n);
        if self.noise.len() != noise {
            self.noise.resize(noise, 0.0);
        }
        if self.stack.len() != n {
            self.stack.resize(n, 0.0);
            self.next_stack.resize(n, 0.0);
        }
    }

    fn resize_tangent(&mut self, dof: usize) {
        if self.axis.len() != dof {
            self.axis.resize(dof, 0.0);
            self.mode.resize(dof, 0.0);
            self.reflected.resize(dof, 0.0);
            self.householder.resize(dof, 0.0);
        }
        if self.stack.len() != self.n {
            self.stack.resize(self.n, 0.0);
            self.next_stack.resize(self.n, 0.0);
        }
    }

    fn draw_auxiliaries<N: UnitNormal + ?Sized>(&mut self, rng: &mut N, kbt: f64) {
        let width = kbt.sqrt();
        for slot in &mut self.auxiliaries {
            *slot = width * rng.unit_normal();
        }
        self.auxiliaries_ready = true;
    }

    fn ensure_propagator(&mut self, dt: f64, kbt: f64) -> Result<()> {
        if self.cached_dt == Some(dt) && self.cached_kbt == Some(kbt) && self.propagator.is_some() {
            return Ok(());
        }
        let prop = GlePropagator::canonical(&self.drift, self.n, dt, kbt, 1.0)?;
        if prop.transition.iter().any(|value| !value.is_finite())
            || prop.noise.iter().any(|value| !value.is_finite())
        {
            return Err(Error::Invalid("GLE propagator"));
        }
        if self.cached_transition.len() != prop.transition.len() {
            self.cached_transition.resize(prop.transition.len(), 0.0);
            self.cached_diffusion.resize(prop.noise.len(), 0.0);
        }
        self.cached_transition.copy_from_slice(&prop.transition);
        self.cached_diffusion.copy_from_slice(&prop.noise);
        self.propagator = Some(prop);
        self.cached_dt = Some(dt);
        self.cached_kbt = Some(kbt);
        Ok(())
    }

    /// Copy the auxiliary momenta and whether they are already thermal.
    pub(crate) fn copy_auxiliaries(&self, into: &mut Vec<f64>) -> bool {
        into.clear();
        into.extend_from_slice(&self.auxiliaries);
        self.auxiliaries_ready
    }

    /// Put back a copy from [`Self::copy_auxiliaries`].
    ///
    /// Reinstalling the drift drops this flag, and the next step then draws
    /// a fresh `N(0, kT)` stack. That draw is the exact auxiliary marginal:
    /// the canonical covariance is `kT` on the diagonal, so the auxiliaries
    /// are independent of the mass-weighted momentum.
    pub(crate) fn restore_auxiliaries(&mut self, values: &[f64], ready: bool) {
        self.auxiliaries.clear();
        self.auxiliaries.extend_from_slice(values);
        self.auxiliaries_ready = ready;
    }

    /// Auxiliary momenta, one stack per degree of freedom.
    #[cfg(test)]
    pub(crate) fn test_auxiliaries(&self) -> &[f64] {
        &self.auxiliaries
    }

    /// Replace the auxiliary momenta. `ready` skips the thermal redraw.
    #[cfg(test)]
    pub(crate) fn test_set_auxiliaries(&mut self, values: &[f64], ready: bool) {
        self.restore_auxiliaries(values, ready);
    }
}

fn noise_root(transition: &[f64], covariance: &[f64], n: usize, kb: f64) -> Result<Vec<f64>> {
    let mut tc = vec![0.0; n * n];
    let mut tct = vec![0.0; n * n];
    let mut tt = vec![0.0; n * n];
    matmul(transition, covariance, n, &mut tc);
    transpose(transition, n, &mut tt);
    matmul(&tc, &tt, n, &mut tct);
    let mut sst = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let value = kb * (covariance[at(n, i, j)] - tct[at(n, i, j)]);
            sst[at(n, i, j)] = value;
        }
    }
    for i in 0..n {
        for j in i..n {
            let mean = 0.5 * (sst[at(n, i, j)] + sst[at(n, j, i)]);
            sst[at(n, i, j)] = mean;
            sst[at(n, j, i)] = mean;
        }
    }
    let mut root = vec![0.0; n * n];
    ldl_sqrt(&sst, n, &mut root)?;
    Ok(root)
}

fn apply_affine(
    transition: &[f64],
    noise: &[f64],
    state: &[f64],
    xi: &[f64],
    n: usize,
    dim: usize,
    next: &mut [f64],
) {
    for i in 0..n {
        for j in 0..dim {
            let mut acc = 0.0;
            for k in 0..n {
                acc += transition[at(n, i, k)] * state[k * dim + j];
                acc += noise[at(n, i, k)] * xi[k * dim + j];
            }
            next[i * dim + j] = acc;
        }
    }
}

fn affine_stack(
    transition: &[f64],
    diffusion: &[f64],
    stack: &[f64],
    noise: &[f64],
    n: usize,
    next: &mut [f64],
) -> Result<()> {
    if stack.len() != n || noise.len() != n || next.len() != n {
        return Err(Error::Dimension {
            expected: n,
            got: stack.len().min(noise.len()).min(next.len()),
        });
    }
    for i in 0..n {
        let mut acc = 0.0;
        for k in 0..n {
            acc += transition[at(n, i, k)] * stack[k];
            acc += diffusion[at(n, i, k)] * noise[k];
        }
        if !acc.is_finite() {
            return Err(Error::Invalid("GLE momentum"));
        }
        next[i] = acc;
    }
    Ok(())
}

fn mass_weighted_axis(normal: &[f64], masses: &[f64], axis: &mut [f64]) -> Result<()> {
    if axis.len() != normal.len() {
        return Err(Error::Dimension {
            expected: normal.len(),
            got: axis.len(),
        });
    }
    let mut norm_sq = 0.0;
    for i in 0..normal.len() {
        let root = masses[i].sqrt();
        if !(root.is_finite() && root > 0.0 && normal[i].is_finite()) {
            return Err(Error::Invalid(
                "GLE tangent axis needs a finite normal and positive masses",
            ));
        }
        axis[i] = normal[i] / root;
        norm_sq += axis[i] * axis[i];
    }
    let norm = norm_sq.sqrt();
    if !(norm.is_finite() && norm > 0.0) {
        return Err(Error::Invalid("GLE constraint normal vanished"));
    }
    for component in axis.iter_mut() {
        *component /= norm;
    }
    Ok(())
}

/// Householder vector whose reflector maps a unit axis to `-sign(axis_0) e_0`.
///
/// `axis` is unit length, as [`mass_weighted_axis`] returns it. Adding
/// `sign(axis_0)` is then the stable reflector `x + sign(x_0) ||x|| e_0`.
fn householder_into(axis: &[f64], vector: &mut [f64]) -> Result<f64> {
    if vector.len() != axis.len() || axis.is_empty() {
        return Err(Error::Invalid("GLE Householder axis is empty"));
    }
    vector.copy_from_slice(axis);
    let sign = if axis[0] >= 0.0 { 1.0 } else { -1.0 };
    vector[0] += sign;
    let mut norm_sq = 0.0;
    for component in &*vector {
        norm_sq += component * component;
    }
    if !(norm_sq.is_finite() && norm_sq > 0.0) {
        return Err(Error::Invalid("GLE tangent reflector vanished"));
    }
    Ok(2.0 / norm_sq)
}

fn apply_householder(vector: &[f64], scale: f64, input: &[f64], output: &mut [f64]) {
    let mut projection = 0.0;
    for (component, value) in vector.iter().zip(input) {
        projection += component * value;
    }
    let coeff = scale * projection;
    for ((slot, value), component) in output.iter_mut().zip(input).zip(vector) {
        *slot = value - coeff * component;
    }
}

fn normal_key(values: &[f64]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in values {
        hash = hash
            .wrapping_mul(0x100_0000_01b3)
            .wrapping_add(value.to_bits());
    }
    hash
}

fn check_square(matrix: &[f64], n: usize, _what: &'static str) -> Result<()> {
    if n == 0 {
        return Err(Error::Invalid("matrix order is zero"));
    }
    let need = n
        .checked_mul(n)
        .ok_or(Error::Invalid("matrix dimension overflow"))?;
    if matrix.len() != need {
        return Err(Error::Dimension {
            expected: need,
            got: matrix.len(),
        });
    }
    Ok(())
}

fn at(n: usize, row: usize, col: usize) -> usize {
    row * n + col
}

fn matmul(left: &[f64], right: &[f64], n: usize, out: &mut [f64]) {
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for k in 0..n {
                sum += left[at(n, i, k)] * right[at(n, k, j)];
            }
            out[at(n, i, j)] = sum;
        }
    }
}

fn transpose(matrix: &[f64], n: usize, out: &mut [f64]) {
    for i in 0..n {
        for j in 0..n {
            out[at(n, j, i)] = matrix[at(n, i, j)];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::StandardNormal;

    fn max_abs_diff(left: &[f64], right: &[f64]) -> f64 {
        left.iter()
            .zip(right)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn matrix_exp_matches_a_diagonal_closed_form() {
        let n = 3;
        let zero = vec![0.0; n * n];
        let mut out = vec![0.0; n * n];
        matrix_exp(&zero, n, 20, 10, &mut out).unwrap();
        for i in 0..n {
            for j in 0..n {
                let expect = if i == j { 1.0 } else { 0.0 };
                assert!((out[at(n, i, j)] - expect).abs() < 1e-12);
            }
        }
        let mut diag = vec![0.0; n * n];
        let values = [0.5, -1.0, 2.0];
        for (i, value) in values.iter().enumerate() {
            diag[at(n, i, i)] = *value;
        }
        matrix_exp(&diag, n, 20, 10, &mut out).unwrap();
        for (i, value) in values.iter().enumerate() {
            assert!(
                (out[at(n, i, i)] - value.exp()).abs() < 1e-10,
                "exp diag {i}"
            );
        }
    }

    #[test]
    fn ldl_sqrt_reconstructs_a_positive_matrix() {
        let m = [4.0, 2.0, 0.5, 2.0, 3.0, 1.0, 0.5, 1.0, 2.0];
        let mut s = [0.0; 9];
        ldl_sqrt(&m, 3, &mut s).unwrap();
        let mut rebuilt = [0.0; 9];
        // S S^T
        for i in 0..3 {
            for j in 0..3 {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += s[at(3, i, k)] * s[at(3, j, k)];
                }
                rebuilt[at(3, i, j)] = sum;
            }
        }
        assert!(max_abs_diff(&rebuilt, &m) < 1e-10);
    }

    #[test]
    fn fixed_squarings_lose_a_large_rotation() {
        // exp([[0, a], [-a, 0]]) is a rotation by `a`, so every entry stays
        // finite. At a = 8000 the historical 10 squarings leave a Taylor
        // argument near 7.8, and 20 terms do not recover the rotation.
        // Scaling to 1/2 does.
        let a = 8000.0;
        let m = [0.0, a, -a, 0.0];
        let mut fixed = [0.0; 4];
        let mut scaled = [0.0; 4];
        matrix_exp(&m, 2, MATRIX_EXP_TAYLOR, MATRIX_EXP_SQUARES, &mut fixed).unwrap();
        let squares = squarings_for_norm(one_norm(&m, 2).unwrap()).unwrap();
        matrix_exp(&m, 2, MATRIX_EXP_TAYLOR, squares, &mut scaled).unwrap();
        let (c, s) = (a.cos(), a.sin());
        let truth = [c, s, -s, c];
        let fixed_err = max_abs_diff(&fixed, &truth);
        let scaled_err = max_abs_diff(&scaled, &truth);
        assert!(
            fixed_err > 1e-3,
            "expected 10 squarings to miss the rotation, absolute {fixed_err}"
        );
        assert!(
            scaled_err < 1e-8,
            "scaled exponential absolute error {scaled_err}"
        );
    }

    #[test]
    fn optimal_drift_is_skew_plus_a_nonnegative_diagonal() {
        let mut a = vec![0.0; (OPTIMAL_SAMPLING_NS + 1).pow(2)];
        optimal_sampling_drift(1.0, &mut a).unwrap();
        let n = OPTIMAL_SAMPLING_NS + 1;
        for i in 0..n {
            assert!(a[at(n, i, i)] >= -1e-12);
            for j in 0..n {
                if i != j {
                    assert!((a[at(n, i, j)] + a[at(n, j, i)]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn transition_and_noise_restore_the_canonical_covariance() {
        for &(omega, dt, temp) in &[(1.0, 0.01, 1.0), (0.2, 0.05, 0.3)] {
            let drift = optimal_sampling_drift_vec(omega).unwrap();
            let n = OPTIMAL_SAMPLING_NS + 1;
            let prop = GlePropagator::canonical(&drift, n, dt, temp, 1.0).unwrap();
            let defect = covariance_defect(prop.transition(), prop.noise_root(), n, temp);
            assert!(
                defect < 1e-8,
                "optimal drift covariance defect {defect} at omega {omega}"
            );
        }
        let mut drift = vec![0.0; SMART_SAMPLING_ORDER * SMART_SAMPLING_ORDER];
        for row in 0..SMART_SAMPLING_ORDER {
            for col in 0..SMART_SAMPLING_ORDER {
                drift[at(SMART_SAMPLING_ORDER, row, col)] = SMART_SAMPLING_A_AU[row][col];
            }
        }
        for &kbt in &[0.2, 1.7] {
            let prop =
                GlePropagator::canonical(&drift, SMART_SAMPLING_ORDER, 0.05, kbt, 1.0).unwrap();
            let defect = covariance_defect(
                prop.transition(),
                prop.noise_root(),
                SMART_SAMPLING_ORDER,
                kbt,
            );
            assert!(
                defect < 1e-9,
                "smart-sampling covariance defect {defect} at kT {kbt}"
            );
        }
    }

    fn covariance_defect(transition: &[f64], noise: &[f64], n: usize, kbt: f64) -> f64 {
        let mut tt = vec![0.0; n * n];
        let mut gram = vec![0.0; n * n];
        transpose(transition, n, &mut tt);
        matmul(transition, &tt, n, &mut gram);
        let mut held = vec![0.0; n * n];
        // T (kT I) T^T + S S^T.
        for i in 0..n {
            for j in 0..n {
                held[at(n, i, j)] = kbt * gram[at(n, i, j)];
            }
        }
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0;
                for k in 0..n {
                    sum += noise[at(n, i, k)] * noise[at(n, j, k)];
                }
                held[at(n, i, j)] += sum;
            }
        }
        let mut defect = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let target = if i == j { kbt } else { 0.0 };
                defect = defect.max((held[at(n, i, j)] - target).abs());
            }
        }
        defect
    }

    #[test]
    fn the_two_old_exponentials_agree_on_the_published_drift() {
        // eindir: 20 terms, 10 squarings. rgflux: 12 terms, scale to 1/2.
        // On the published atomic-unit matrix both are in the accurate regime.
        let n = SMART_SAMPLING_ORDER;
        let mut drift = vec![0.0; n * n];
        for row in 0..n {
            for col in 0..n {
                drift[at(n, row, col)] = -0.05 * SMART_SAMPLING_A_AU[row][col];
            }
        }
        let mut fixed = vec![0.0; n * n];
        let mut scaled = vec![0.0; n * n];
        matrix_exp(&drift, n, 20, 10, &mut fixed).unwrap();
        let squares = squarings_for_norm(one_norm(&drift, n).unwrap()).unwrap();
        matrix_exp(&drift, n, 20, squares, &mut scaled).unwrap();
        let mut rgflux = vec![0.0; n * n];
        expm_order12(&drift, n, &mut rgflux);
        let fixed_vs_scaled = max_abs_diff(&fixed, &scaled);
        let rgflux_vs_scaled = max_abs_diff(&rgflux, &scaled);
        assert!(
            fixed_vs_scaled < 1e-12,
            "eindir fixed vs scaled on the published drift: {fixed_vs_scaled}"
        );
        assert!(
            rgflux_vs_scaled < 1e-12,
            "rgflux order-12 vs scaled order-20: {rgflux_vs_scaled}"
        );
    }

    #[test]
    fn ldl_and_the_eigen_factor_rebuild_the_same_noise_covariance() {
        let n = SMART_SAMPLING_ORDER;
        let mut drift = vec![0.0; n * n];
        for row in 0..n {
            for col in 0..n {
                drift[at(n, row, col)] = SMART_SAMPLING_A_AU[row][col];
            }
        }
        let prop = GlePropagator::canonical(&drift, n, 1.0e-4, 1.0, 1.0).unwrap();
        // Compare S S^T, not S. LDL is triangular and the eigenfactor is symmetric.
        let mut ldl_gram = vec![0.0; n * n];
        let mut eigen_gram = vec![0.0; n * n];
        // Factor I - T T^T. LDL is triangular and the Jacobi factor is symmetric,
        // so the comparison is on S S^T.
        let mut tt = vec![0.0; n * n];
        let mut product = vec![0.0; n * n];
        transpose(prop.transition(), n, &mut tt);
        matmul(prop.transition(), &tt, n, &mut product);
        let mut cov = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                cov[at(n, i, j)] = if i == j { 1.0 } else { 0.0 };
                cov[at(n, i, j)] -= product[at(n, i, j)];
            }
        }
        let eigen = eigen_factor(&cov, n);
        gram(&eigen, n, &mut eigen_gram);
        gram(prop.noise_root(), n, &mut ldl_gram);
        let diff = max_abs_diff(&ldl_gram, &eigen_gram);
        assert!(
            diff < 1e-8,
            "LDL and Jacobi noise covariances differ by {diff} at dt 1e-4"
        );
    }

    #[test]
    fn noise_factor_grams_match_across_step_sizes() {
        let n = SMART_SAMPLING_ORDER;
        let steps = [1.0e-12, 1.0e-9, 1.0e-6, 1.0e-4, 1.0e-2, 0.05, 0.5, 5.0];
        let scales = [1.0_f64, 400.0];
        let mut worst = 0.0_f64;
        for &scale in &scales {
            let mut drift = vec![0.0; n * n];
            for row in 0..n {
                for col in 0..n {
                    drift[at(n, row, col)] = SMART_SAMPLING_A_AU[row][col] * scale;
                }
            }
            for &dt in &steps {
                let prop = GlePropagator::canonical(&drift, n, dt, 1.0, 1.0).unwrap();
                let exact = exact_noise_gram(prop.transition(), n);
                let mut ldl_g = vec![0.0; n * n];
                gram(prop.noise_root(), n, &mut ldl_g);
                let eigen = eigen_factor(&exact, n);
                let mut eigen_g = vec![0.0; n * n];
                gram(&eigen, n, &mut eigen_g);
                let mut scaled_drift = vec![0.0; n * n];
                for (slot, value) in scaled_drift.iter_mut().zip(&drift) {
                    *slot = -dt * value;
                }
                let mut t12 = vec![0.0; n * n];
                expm_order12(&scaled_drift, n, &mut t12);
                let exact12 = exact_noise_gram(&t12, n);
                let mut ldl12 = vec![0.0; n * n];
                ldl_sqrt(&exact12, n, &mut ldl12).unwrap();
                let mut ldl12_g = vec![0.0; n * n];
                gram(&ldl12, n, &mut ldl12_g);
                let eigen12 = eigen_factor(&exact12, n);
                let mut eigen12_g = vec![0.0; n * n];
                gram(&eigen12, n, &mut eigen12_g);
                for gap in [
                    max_abs_diff(&ldl_g, &exact),
                    max_abs_diff(&eigen_g, &exact),
                    max_abs_diff(&ldl12_g, &exact12),
                    max_abs_diff(&eigen12_g, &exact12),
                ] {
                    worst = worst.max(gap);
                }
            }
        }
        assert!(
            worst < 1.0e-12,
            "noise gram absolute error {worst} across the step sizes"
        );
    }

    fn exact_noise_gram(transition: &[f64], n: usize) -> Vec<f64> {
        let mut tt = vec![0.0; n * n];
        let mut product = vec![0.0; n * n];
        transpose(transition, n, &mut tt);
        matmul(transition, &tt, n, &mut product);
        let mut cov = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                cov[at(n, i, j)] = if i == j { 1.0 } else { 0.0 };
                cov[at(n, i, j)] -= product[at(n, i, j)];
            }
        }
        for i in 0..n {
            for j in i..n {
                let mean = 0.5 * (cov[at(n, i, j)] + cov[at(n, j, i)]);
                cov[at(n, i, j)] = mean;
                cov[at(n, j, i)] = mean;
            }
        }
        cov
    }

    fn gram(factor: &[f64], n: usize, out: &mut [f64]) {
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0;
                for k in 0..n {
                    sum += factor[at(n, i, k)] * factor[at(n, j, k)];
                }
                out[at(n, i, j)] = sum;
            }
        }
    }

    /// rgflux `expm`: order 12 after the 1-norm is scaled below one half.
    fn expm_order12(matrix: &[f64], n: usize, out: &mut [f64]) {
        let norm = one_norm(matrix, n).unwrap();
        let mut squares = 0u32;
        let mut scaled_norm = norm;
        while scaled_norm > 0.5 && squares < 32 {
            scaled_norm *= 0.5;
            squares += 1;
        }
        let factor = 0.5_f64.powi(squares as i32);
        let mut scaled = vec![0.0; n * n];
        for (slot, value) in scaled.iter_mut().zip(matrix) {
            *slot = value * factor;
        }
        let mut term = vec![0.0; n * n];
        let mut sum = vec![0.0; n * n];
        for i in 0..n {
            term[at(n, i, i)] = 1.0;
            sum[at(n, i, i)] = 1.0;
        }
        let mut prod = vec![0.0; n * n];
        for k in 1..=12 {
            matmul(&term, &scaled, n, &mut prod);
            let inv = 1.0 / f64::from(k);
            for (slot, value) in term.iter_mut().zip(&prod) {
                *slot = value * inv;
            }
            for (slot, value) in sum.iter_mut().zip(&term) {
                *slot += value;
            }
        }
        for _ in 0..squares {
            matmul(&sum, &sum, n, &mut prod);
            sum.copy_from_slice(&prod);
        }
        out.copy_from_slice(&sum);
    }

    /// Symmetric factor via the Jacobi rotations rgflux uses at order 7.
    fn eigen_factor(matrix: &[f64], n: usize) -> Vec<f64> {
        let mut dense = matrix.to_vec();
        for i in 0..n {
            for j in (i + 1)..n {
                let mean = 0.5 * (dense[at(n, i, j)] + dense[at(n, j, i)]);
                dense[at(n, i, j)] = mean;
                dense[at(n, j, i)] = mean;
            }
        }
        let mut vectors = vec![0.0; n * n];
        for i in 0..n {
            vectors[at(n, i, i)] = 1.0;
        }
        let sweeps = 8 * n * n;
        for _ in 0..sweeps {
            let mut pivot_row = 0;
            let mut pivot_col = 1.min(n - 1);
            let mut largest = 0.0;
            for i in 0..n {
                for j in (i + 1)..n {
                    let value = dense[at(n, i, j)].abs();
                    if value > largest {
                        largest = value;
                        pivot_row = i;
                        pivot_col = j;
                    }
                }
            }
            let scale = dense.iter().map(|value| value.abs()).fold(0.0, f64::max);
            if largest <= 1.0e-15 * (1.0 + scale) {
                break;
            }
            let app = dense[at(n, pivot_row, pivot_row)];
            let aqq = dense[at(n, pivot_col, pivot_col)];
            let apq = dense[at(n, pivot_row, pivot_col)];
            let tau = (aqq - app) / (2.0 * apq);
            let tangent = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let cosine = 1.0 / (1.0 + tangent * tangent).sqrt();
            let sine = tangent * cosine;
            for i in 0..n {
                if i != pivot_row && i != pivot_col {
                    let aip = dense[at(n, i, pivot_row)];
                    let aiq = dense[at(n, i, pivot_col)];
                    dense[at(n, i, pivot_row)] = cosine * aip - sine * aiq;
                    dense[at(n, pivot_row, i)] = dense[at(n, i, pivot_row)];
                    dense[at(n, i, pivot_col)] = sine * aip + cosine * aiq;
                    dense[at(n, pivot_col, i)] = dense[at(n, i, pivot_col)];
                }
                let vip = vectors[at(n, i, pivot_row)];
                let viq = vectors[at(n, i, pivot_col)];
                vectors[at(n, i, pivot_row)] = cosine * vip - sine * viq;
                vectors[at(n, i, pivot_col)] = sine * vip + cosine * viq;
            }
            dense[at(n, pivot_row, pivot_row)] =
                cosine * cosine * app - 2.0 * sine * cosine * apq + sine * sine * aqq;
            dense[at(n, pivot_col, pivot_col)] =
                sine * sine * app + 2.0 * sine * cosine * apq + cosine * cosine * aqq;
            dense[at(n, pivot_row, pivot_col)] = 0.0;
            dense[at(n, pivot_col, pivot_row)] = 0.0;
        }
        let mut scaled = vec![0.0; n * n];
        for col in 0..n {
            let root = dense[at(n, col, col)].max(0.0).sqrt();
            for row in 0..n {
                scaled[at(n, row, col)] = vectors[at(n, row, col)] * root;
            }
        }
        scaled
    }

    #[test]
    fn the_published_matrix_is_the_cookbook_smart_set() {
        let sum: f64 = SMART_SAMPLING_A_AU.iter().flatten().copied().sum();
        assert!((sum - 4.340502209920356e-2).abs() < 1e-15, "{sum}");
        assert!((SMART_SAMPLING_A_AU[1][1] - 2.405526974742e-2).abs() < 1e-18);
    }

    #[test]
    fn one_in_place_step_keeps_a_stationary_momentum() {
        let scale = 1.0 / SMART_SAMPLING_A_AU[0][0];
        let kbt = 0.8_f64;
        let mass = [1.7_f64];
        let mut second = 0.0;
        let samples: u32 = 4_000;
        for seed in 0..samples {
            let mut gle = VelocityGle::inactive();
            gle.install_smart_sampling(scale, 1).unwrap();
            let mut rng = StdRng::seed_from_u64(u64::from(seed));
            let draw: f64 = rng.sample(StandardNormal);
            let mut velocity = [draw * (kbt / mass[0]).sqrt()];
            gle.apply_in_place(&mut velocity, &mass, &mut rng, kbt, 0.05)
                .unwrap();
            let momentum = velocity[0] * mass[0].sqrt();
            second += momentum * momentum;
        }
        let variance = second / f64::from(samples);
        let relative = (variance - kbt).abs() / kbt;
        assert!(
            relative < 0.08,
            "one-step variance {variance} against kT {kbt}"
        );
    }

    #[test]
    fn a_free_particle_keeps_the_canonical_momentum_variance() {
        let mut gle = VelocityGle::inactive();
        // The published matrix is in atomic units, so a unit scale leaves the
        // friction far below 1. Scale the anchor entry to 1 per unit time.
        let scale = 1.0 / SMART_SAMPLING_A_AU[0][0];
        gle.install_smart_sampling(scale, 1).unwrap();
        let mut velocity = [0.3];
        let mass = [1.7];
        let kbt = 0.8;
        let mut rng = StdRng::seed_from_u64(11);
        let mut moment = 0.0;
        let mut second = 0.0;
        let burn = 2_000;
        let samples = 20_000;
        for step in 0..(burn + samples) {
            gle.apply_in_place(&mut velocity, &mass, &mut rng, kbt, 0.05)
                .unwrap();
            if step >= burn {
                let momentum = velocity[0] * mass[0].sqrt();
                moment += momentum;
                second += momentum * momentum;
            }
        }
        let mean = moment / f64::from(samples);
        let variance = second / f64::from(samples) - mean * mean;
        let relative = (variance - kbt).abs() / kbt;
        assert!(relative < 0.12, "variance {variance} against kT {kbt}");
    }

    #[test]
    fn zeroed_auxiliaries_leave_the_canonical_variance() {
        let mut gle = VelocityGle::inactive();
        let scale = 1.0 / SMART_SAMPLING_A_AU[0][0];
        gle.install_smart_sampling(scale, 1).unwrap();
        let mut velocity = [0.3];
        let mass = [1.7];
        let kbt = 0.8;
        let mut rng = StdRng::seed_from_u64(11);
        let mut moment = 0.0;
        let mut second = 0.0;
        let burn = 2_000;
        let samples = 20_000;
        for step in 0..(burn + samples) {
            gle.auxiliaries.fill(0.0);
            gle.auxiliaries_ready = true;
            gle.apply_in_place(&mut velocity, &mass, &mut rng, kbt, 0.05)
                .unwrap();
            if step >= burn {
                let momentum = velocity[0] * mass[0].sqrt();
                moment += momentum;
                second += momentum * momentum;
            }
        }
        let mean = moment / f64::from(samples);
        let variance = second / f64::from(samples) - mean * mean;
        let relative = (variance - kbt).abs() / kbt;
        assert!(
            relative > 0.25,
            "zeroed auxiliaries still look canonical: variance {variance}"
        );
    }

    #[test]
    fn tangent_velocity_stays_on_the_plane_and_masses_change_the_basis() {
        let normal = [0.0, 1.0];
        let masses = [1.0, 4.0];
        let mut gle = VelocityGle::inactive();
        gle.install_smart_sampling(1.0, 2).unwrap();
        let mut velocity = [0.2, -0.4];
        let mut rng = StdRng::seed_from_u64(3);
        gle.apply_on_tangent(&mut velocity, &masses, &normal, &mut rng, 0.5, 0.02)
            .unwrap();
        let dot = normal[0] * velocity[0] + normal[1] * velocity[1];
        assert!(dot.abs() < 1e-12, "normal velocity {dot}");

        let light = [1.0, 1.0];
        let heavy = [1.0, 16.0];
        let plane = [0.6, 0.8];
        let mut light_axis = [0.0; 2];
        let mut heavy_axis = [0.0; 2];
        mass_weighted_axis(&plane, &light, &mut light_axis).unwrap();
        mass_weighted_axis(&plane, &heavy, &mut heavy_axis).unwrap();
        assert!((light_axis[0] - heavy_axis[0]).abs() > 0.2);

        let mut warmed = VelocityGle::inactive();
        warmed.install_smart_sampling(1.0, 2).unwrap();
        let start = [0.3, -0.2];
        let mut rng = StdRng::seed_from_u64(9);
        let mut warm_velocity = start;
        warmed
            .apply_on_tangent(&mut warm_velocity, &light, &plane, &mut rng, 0.25, 0.05)
            .unwrap();
        let mut reused = start;
        let mut rng_second = StdRng::seed_from_u64(42);
        warmed
            .apply_on_tangent(&mut reused, &heavy, &plane, &mut rng_second, 0.25, 0.05)
            .unwrap();
        let mut fresh = VelocityGle::inactive();
        fresh.install_smart_sampling(1.0, 2).unwrap();
        let mut redrawn = start;
        let mut rng_fresh = StdRng::seed_from_u64(42);
        fresh
            .apply_on_tangent(&mut redrawn, &heavy, &plane, &mut rng_fresh, 0.25, 0.05)
            .unwrap();
        assert!(
            reused
                .iter()
                .zip(redrawn)
                .all(|(left, right)| (left - right).abs() <= 1.0e-12),
            "reused {reused:?} fresh {redrawn:?}"
        );
    }

    #[test]
    fn the_noise_gram_matches_across_step_sizes() {
        let n = SMART_SAMPLING_ORDER;
        // 1 / (2.4188843265857e-17 * sqrt(e / (u angstrom^2))), the factor an
        // engine applies to the published atomic-unit matrix.
        let engine_scale = 420.8760873294584_f64;
        let steps = [
            (1.0, 1.0e-16),
            (1.0, 1.0e-12),
            (1.0, 1.0e-8),
            (1.0, 1.0e-4),
            (1.0, 0.05),
            (1.0, 1.0),
            (engine_scale, 1.0e-16),
            (engine_scale, 1.0e-12),
            (engine_scale, 1.0e-8),
            (engine_scale, 1.0e-6),
            (engine_scale, 1.0e-4),
            (engine_scale, 0.01),
            (engine_scale, 0.05),
            (engine_scale, 0.2),
            (engine_scale, 1.0),
        ];
        let kbt = 0.25_f64;
        for (scale, dt) in steps {
            let mut drift = vec![0.0; n * n];
            for row in 0..n {
                for col in 0..n {
                    drift[at(n, row, col)] = SMART_SAMPLING_A_AU[row][col] * scale;
                }
            }
            let prop = GlePropagator::canonical(&drift, n, dt, kbt, 1.0)
                .unwrap_or_else(|err| panic!("canonical scale {scale} dt {dt}: {err}"));
            let mut tt = vec![0.0; n * n];
            let mut ttt = vec![0.0; n * n];
            transpose(prop.transition(), n, &mut tt);
            matmul(prop.transition(), &tt, n, &mut ttt);
            let mut exact = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    let eye = if i == j { 1.0 } else { 0.0 };
                    exact[at(n, i, j)] = kbt * (eye - ttt[at(n, i, j)]);
                }
            }
            let mut ldl_gram = vec![0.0; n * n];
            gram(prop.noise_root(), n, &mut ldl_gram);
            let ldl_defect = max_abs_diff(&ldl_gram, &exact);
            let jacobi = eigen_factor(&exact, n);
            let mut jacobi_gram = vec![0.0; n * n];
            gram(&jacobi, n, &mut jacobi_gram);
            let jacobi_defect = max_abs_diff(&jacobi_gram, &exact);
            let mut scaled_drift = vec![0.0; n * n];
            for (slot, value) in scaled_drift.iter_mut().zip(&drift) {
                *slot = -dt * value;
            }
            let mut old_t = vec![0.0; n * n];
            expm_order12(&scaled_drift, n, &mut old_t);
            let t_gap = max_abs_diff(prop.transition(), &old_t);
            let mut old_tt = vec![0.0; n * n];
            let mut old_ttt = vec![0.0; n * n];
            transpose(&old_t, n, &mut old_tt);
            matmul(&old_t, &old_tt, n, &mut old_ttt);
            let mut old_unit = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    let eye = if i == j { 1.0 } else { 0.0 };
                    old_unit[at(n, i, j)] = eye - old_ttt[at(n, i, j)];
                }
            }
            let old_root = eigen_factor(&old_unit, n);
            let width = kbt.sqrt();
            let old_s: Vec<f64> = old_root.iter().map(|value| width * value).collect();
            let mut old_gram = vec![0.0; n * n];
            gram(&old_s, n, &mut old_gram);
            let mut old_exact = vec![0.0; n * n];
            for (slot, value) in old_exact.iter_mut().zip(&old_unit) {
                *slot = kbt * value;
            }
            let old_defect = max_abs_diff(&old_gram, &old_exact);
            let limit = if (scale - engine_scale).abs() < 1.0e-9 && (dt - 0.05).abs() < 1.0e-15 {
                1.0e-12
            } else {
                1.0e-9
            };
            assert!(
                ldl_defect < limit && jacobi_defect < limit && old_defect < limit && t_gap < limit,
                "scale {scale} dt {dt}: ldl {ldl_defect:.3e} jacobi {jacobi_defect:.3e} old {old_defect:.3e} transition {t_gap:.3e}"
            );
        }
    }

    #[test]
    fn a_negative_basis_vector_does_not_break_the_reflector() {
        let normal = [-1.0, 0.0];
        let masses = [1.0, 1.0];
        let mut gle = VelocityGle::inactive();
        gle.install_smart_sampling(1.0, 2).unwrap();
        let mut velocity = [0.4, 0.25];
        let mut rng = StdRng::seed_from_u64(1);
        gle.apply_on_tangent(&mut velocity, &masses, &normal, &mut rng, 1.0, 0.01)
            .unwrap();
        assert!(velocity[0].abs() < 1e-12, "{}", velocity[0]);
        assert!(velocity[1].is_finite());
    }

    #[test]
    fn a_repeated_tangent_axis_keeps_the_auxiliary_momenta() {
        struct Count {
            inner: StdRng,
            draws: usize,
        }
        impl UnitNormal for Count {
            fn unit_normal(&mut self) -> f64 {
                self.draws += 1;
                self.inner.sample(StandardNormal)
            }
        }
        let normal = [0.0, 1.0];
        let masses = [1.0, 4.0];
        let mut gle = VelocityGle::inactive();
        gle.install_smart_sampling(1.0, 2).unwrap();
        let mut velocity = [0.2, -0.4];
        let mut rng = Count {
            inner: StdRng::seed_from_u64(3),
            draws: 0,
        };
        gle.apply_on_tangent(&mut velocity, &masses, &normal, &mut rng, 0.5, 0.02)
            .unwrap();
        let first = rng.draws;
        gle.apply_on_tangent(&mut velocity, &masses, &normal, &mut rng, 0.5, 0.02)
            .unwrap();
        let second = rng.draws - first;
        let tangent = 1;
        let noise = tangent * SMART_SAMPLING_ORDER;
        let auxiliaries = tangent * (SMART_SAMPLING_ORDER - 1);
        assert_eq!(first, auxiliaries + noise);
        assert_eq!(
            second, noise,
            "a repeated axis redrew the auxiliary momenta ({second} draws, noise is {noise})"
        );
    }
}
