//! The density a kernel samples, as one fused energy and gradient.
//!
//! The potential is `U`. The target density at temperature `kT` is
//! `exp(-U / kT)`. One call writes both `U(q)` and `dU/dq`, which is the
//! evaluation a leapfrog step has to pay for once.

use crate::error::{Error, len_eq};

/// What an evaluation found at a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Evaluation {
    /// `U(q)` is this finite or non-finite number.
    ///
    /// A non-finite energy is a numerical divergence. The kernel rejects the
    /// proposal and counts it. It is not [`Error`].
    Energy(f64),
    /// The point is outside the support.
    ///
    /// A hard wall, a half-space or a box returns this. The kernel rejects
    /// the proposal and counts a boundary, which is kept apart from a
    /// numerical divergence.
    Outside,
    /// The caller's evaluation budget is spent.
    ///
    /// The gradient is left untouched. A transition restores the point it
    /// started from and reports [`crate::Drawing::exhausted`]. This is not
    /// a divergence or a boundary. The step search and [`crate::sample()`]
    /// then return [`crate::Error::Exhausted`] instead of drawing again.
    Exhausted,
}

/// What a gradient-only evaluation found at an interior point.
///
/// A fixed-length trajectory asks for the energy only at its final position.
/// Every earlier point uses [`Target::slope`]. The value carries no energy:
/// a non-finite gradient is reported by the integrator after the gradient is
/// written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slope {
    /// The gradient was written and is the caller's to check.
    Ready,
    /// The energy computed along the way is not finite.
    Divergent,
    /// See [`Evaluation::Outside`].
    Outside,
    /// See [`Evaluation::Exhausted`].
    Exhausted,
}

/// A target that can charge a ledger on each evaluation.
///
/// `&mut self` is the ledger. An implementation that has nothing to charge
/// ignores the receiver.
pub trait Target {
    /// Dimension of `q`.
    fn dim(&self) -> usize;

    /// Write `U(q)` and `dU/dq`.
    ///
    /// `gradient` has length [`dim`](Self::dim). On [`Evaluation::Outside`]
    /// the gradient is left untouched. [`Err`](Error) stops the run.
    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error>;

    /// Write `dU/dq` at a point whose energy the integrator does not read.
    ///
    /// [`crate::integrate`] calls [`evaluate`](Self::evaluate) once, at the
    /// final position, and this method at every earlier point. The middle
    /// force of the last Omelyan step is one of those earlier points. Five
    /// leapfrog steps are one energy and four slopes. Five Omelyan steps are
    /// one energy and nine slopes. [`admit`](Self::admit) still runs at every
    /// point, before either method. An override may skip its own domain
    /// check here and report [`Evaluation::Outside`] only from
    /// [`evaluate`](Self::evaluate) at the endpoint.
    ///
    /// [`Slope::Outside`], [`Slope::Exhausted`], a non-finite gradient, or
    /// an [`Err`](Error) ends the trajectory. No later point is evaluated,
    /// and the chain restores the state it had at the start of the
    /// transition. Each call counts as one evaluation. A target that does
    /// not override this method is unchanged, including a stop on a
    /// non-finite interior energy.
    ///
    /// The default calls [`evaluate`](Self::evaluate). A finite energy is
    /// dropped. A non-finite energy is [`Slope::Divergent`].
    /// [`crate::Chain::reload`] with a cached energy and
    /// [`crate::Chain::from_state`] call neither method.
    ///
    /// # Errors
    ///
    /// [`Error`] when the target stops the run. The chain restores its start
    /// state and the error is returned.
    fn slope(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Slope, Error> {
        Ok(match self.evaluate(q, gradient)? {
            Evaluation::Energy(value) if value.is_finite() => Slope::Ready,
            Evaluation::Energy(_) => Slope::Divergent,
            Evaluation::Outside => Slope::Outside,
            Evaluation::Exhausted => Slope::Exhausted,
        })
    }

    /// Whether `q` may be evaluated.
    ///
    /// The default accepts every point. A wall or a hard region returns
    /// `false` here, and the leapfrog then counts a boundary without calling
    /// [`evaluate`](Self::evaluate) or [`slope`](Self::slope). The check runs
    /// at every point of a trajectory.
    fn admit(&mut self, _q: &[f64]) -> bool {
        true
    }
}

/// A target that does not need exclusive access.
///
/// [`Target`] asks for `&mut self` so a caller can count evaluations.
/// A shared density implements [`Potential`] and is then a [`Target`]
/// through `&T`.
pub trait Potential {
    /// Dimension of `q`.
    fn dim(&self) -> usize;

    /// Write `U(q)` and `dU/dq`. See [`Target::evaluate`].
    fn potential(&self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error>;
}

impl<T: Potential + ?Sized> Target for &T {
    fn dim(&self) -> usize {
        Potential::dim(*self)
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        Potential::potential(*self, q, gradient)
    }
}

impl<T: Target + ?Sized> Target for &mut T {
    fn dim(&self) -> usize {
        Target::dim(*self)
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        Target::evaluate(*self, q, gradient)
    }

    fn slope(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Slope, Error> {
        <T as Target>::slope(*self, q, gradient)
    }

    fn admit(&mut self, q: &[f64]) -> bool {
        <T as Target>::admit(*self, q)
    }
}

/// A density given by a closure.
///
/// The closure returns [`Evaluation`] and writes `dU/dq` into the buffer.
#[derive(Clone, Debug)]
pub struct FnTarget<F> {
    dim: usize,
    f: F,
}

impl<F> FnTarget<F>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<Evaluation, Error>,
{
    /// `dim` is the length of every `q` the closure accepts.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `dim` is zero.
    pub fn new(dim: usize, f: F) -> Result<Self, Error> {
        if dim == 0 {
            return Err(Error::Invalid("a target has at least one coordinate"));
        }
        Ok(Self { dim, f })
    }
}

impl<F> Target for FnTarget<F>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<Evaluation, Error>,
{
    fn dim(&self) -> usize {
        self.dim
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        len_eq(self.dim, q.len())?;
        len_eq(self.dim, gradient.len())?;
        (self.f)(q, gradient)
    }
}

/// A log-density, stored as the potential `U = -log p`.
///
/// The closure returns `log p(q)` and writes `d log p / dq`. The adapter
/// negates both, so the kernel sees `U` and `dU/dq`. The temperature of a
/// chain wrapped around this adapter is `1` when `log p` is already the
/// log target density. A caller who wants a different temperature puts it
/// on the chain, not in the closure.
#[derive(Clone, Debug)]
pub struct LogDensity<F> {
    dim: usize,
    f: F,
}

impl<F> LogDensity<F>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<f64, Error>,
{
    /// `dim` is the length of every `q`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `dim` is zero.
    pub fn new(dim: usize, f: F) -> Result<Self, Error> {
        if dim == 0 {
            return Err(Error::Invalid("a target has at least one coordinate"));
        }
        Ok(Self { dim, f })
    }
}

impl<F> Target for LogDensity<F>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<f64, Error>,
{
    fn dim(&self) -> usize {
        self.dim
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        len_eq(self.dim, q.len())?;
        len_eq(self.dim, gradient.len())?;
        let log_p = (self.f)(q, gradient)?;
        if !log_p.is_finite() {
            return Ok(Evaluation::Energy(f64::NAN));
        }
        for slot in gradient.iter_mut() {
            *slot = -*slot;
        }
        Ok(Evaluation::Energy(-log_p))
    }
}
