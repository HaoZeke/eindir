//! Leapfrog and the Omelyan minimum-norm integrator.
//!
//! Both are explicit splittings of the separable Hamiltonian
//! `H = U(q) + K(v)`. A kick updates `v` by `-dt L^T grad U`. A drift
//! updates `q` by `dt L dK/dv`. Leapfrog is the Strang splitting, one
//! evaluation per step (Hairer, Lubich and Wanner, Geometric Numerical
//! Integration). The Omelyan step is the second-order minimum-norm
//! PQPQP map with the coefficient of Omelyan, Mryglod and Folk,
//! Comput. Phys. Commun. 151 (2003), doi:10.1016/S0010-4655(02)00754-3.

use crate::constraint::{Constraint, Tangent};
use crate::error::Error;
use crate::metric::Metric;
use crate::momentum::{Draw, velocity};
use crate::target::{Evaluation, Slope, Target};

/// Omelyan minimum-norm coefficient for the second-order PQPQP update.
pub const OMELYAN_LAMBDA: f64 = 0.193_183_327_503_783_6;

/// Which reversible map a kernel integrates with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Integrator {
    /// Velocity Verlet. One evaluation per step.
    Leapfrog,
    /// Omelyan minimum-norm. The value is the PQPQP coefficient.
    ///
    /// Omelyan, Mryglod and Folk, Comput. Phys. Commun. 151 (2003),
    /// doi:10.1016/S0010-4655(02)00754-3. [`OMELYAN_LAMBDA`] is the usual choice.
    Omelyan(f64),
}

impl Integrator {
    /// Coefficient the Omelyan map uses. Leapfrog does not read it.
    #[must_use]
    pub fn omelyan_lambda(self) -> f64 {
        match self {
            Integrator::Leapfrog => OMELYAN_LAMBDA,
            Integrator::Omelyan(lambda) => lambda,
        }
    }
}

/// What one integrator step did to the state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepResult {
    /// The point is finite and inside the support.
    Moved,
    /// The drift landed outside the support.
    Boundary,
    /// The energy or the gradient is not finite.
    Divergent,
    /// The target reported [`Evaluation::Exhausted`].
    Exhausted,
}

/// The geometry one step shares.
pub struct Geometry<'a, T: ?Sized> {
    /// Density and gradient.
    pub target: &'a mut T,
    /// Whitened factor `L`.
    pub metric: &'a Metric,
    /// Position constraint. `None` is free space.
    pub constraint: Option<&'a Constraint>,
    /// Whitened velocity constraint.
    pub tangent: &'a Tangent,
}

/// Position, velocity, gradient and potential one step updates.
pub struct Phase<'a> {
    /// Configuration.
    pub q: &'a mut [f64],
    /// Whitened velocity.
    pub v: &'a mut [f64],
    /// `dU/dq` at `q` on entry, and at the new `q` after a move.
    pub gradient: &'a mut [f64],
    /// Potential at `q`.
    pub energy: &'a mut f64,
}

/// How many steps, of which map, at which temperature.
#[derive(Clone, Copy, Debug)]
pub struct StepSpec {
    /// Leapfrog or Omelyan.
    pub kind: Integrator,
    /// Number of steps. Zero does nothing.
    pub steps: usize,
    /// Momentum draw that sets `dK/dv`.
    pub draw: Draw,
    /// Temperature `kT`.
    pub kt: f64,
    /// Step size.
    pub eps: f64,
}

/// Buffers an integrator reuses. Three length-`dim` vectors.
#[derive(Clone, Debug)]
pub struct Scratch {
    pub(crate) force: Vec<f64>,
    pub(crate) image: Vec<f64>,
    pub(crate) speed: Vec<f64>,
}

impl Scratch {
    /// Three length-`dim` buffers.
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            force: vec![0.0; dim],
            image: vec![0.0; dim],
            speed: vec![0.0; dim],
        }
    }
}

impl Default for Scratch {
    fn default() -> Self {
        Self::new(0)
    }
}

/// One leapfrog step of size `eps`. One evaluation, or none when the point is refused.
///
/// The gradient in `gradient` is the gradient at the incoming `q`. On
/// [`StepResult::Moved`] it is the gradient at the outgoing `q`, and
/// `energy` is `U` there.
///
/// # Errors
///
/// [`Error`] when the target stops the run, or a slice has the wrong length.
pub fn leapfrog<T: Target + ?Sized>(
    geometry: &mut Geometry<'_, T>,
    phase: &mut Phase<'_>,
    draw: Draw,
    kt: f64,
    scratch: &mut Scratch,
    eps: f64,
) -> Result<(u32, StepResult), Error> {
    step_leapfrog(
        geometry,
        phase,
        scratch,
        Flight {
            draw,
            kt,
            eps,
            stop: Stop::End,
        },
    )
}

/// One Omelyan minimum-norm step. Two evaluations, or fewer when a point is refused.
///
/// # Errors
///
/// [`Error`] when the target stops the run, or a slice has the wrong length.
pub fn omelyan<T: Target + ?Sized>(
    geometry: &mut Geometry<'_, T>,
    phase: &mut Phase<'_>,
    draw: Draw,
    kt: f64,
    scratch: &mut Scratch,
    eps: f64,
    lambda: f64,
) -> Result<(u32, StepResult), Error> {
    step_omelyan(
        geometry,
        phase,
        scratch,
        Flight {
            draw,
            kt,
            eps,
            stop: Stop::End,
        },
        lambda,
    )
}

/// Take `steps` of `kind`. Stops at the first boundary or divergence.
///
/// Returns the number of evaluations and the result of the last step.
/// Every evaluation but the last goes through [`Target::slope`]. The final
/// position is the one [`Target::evaluate`].
///
/// # Errors
///
/// [`Error`] from the target or from a slice length.
pub fn integrate<T: Target + ?Sized>(
    geometry: &mut Geometry<'_, T>,
    phase: &mut Phase<'_>,
    spec: StepSpec,
    scratch: &mut Scratch,
) -> Result<(u32, StepResult), Error> {
    let mut evaluations = 0u32;
    let mut result = StepResult::Moved;
    for index in 0..spec.steps {
        let stop = if index + 1 == spec.steps {
            Stop::Last
        } else {
            Stop::Interior
        };
        let flight = Flight {
            draw: spec.draw,
            kt: spec.kt,
            eps: spec.eps,
            stop,
        };
        let (spent, step) = match spec.kind {
            Integrator::Leapfrog => step_leapfrog(geometry, phase, scratch, flight)?,
            Integrator::Omelyan(lambda) => step_omelyan(geometry, phase, scratch, flight, lambda)?,
        };
        evaluations += spent;
        result = step;
        if result != StepResult::Moved {
            break;
        }
    }
    Ok((evaluations, result))
}

fn kick(
    metric: &Metric,
    tangent: &Tangent,
    v: &mut [f64],
    gradient: &[f64],
    scratch: &mut Scratch,
    dt: f64,
) -> Result<(), Error> {
    if metric.is_identity() {
        // `L` is `I`, so `L^T g` is `g`.
        crate::error::len_eq(metric.dim(), gradient.len())?;
        crate::error::len_eq(metric.dim(), v.len())?;
        for (slot, slope) in v.iter_mut().zip(gradient) {
            *slot -= dt * slope;
        }
        return tangent.project(v);
    }
    metric.apply_transpose(gradient, &mut scratch.force)?;
    for (slot, force) in v.iter_mut().zip(&scratch.force) {
        *slot -= dt * force;
    }
    tangent.project(v)
}

struct DriftSpan {
    draw: Draw,
    kt: f64,
    dt: f64,
}

/// `Ok(false)` when `|v|^2` overflows and the q-Gaussian speed is undefined.
/// The position is left where it was. Any other error still stops the run.
fn drift(
    metric: &Metric,
    constraint: Option<&Constraint>,
    q: &mut [f64],
    v: &[f64],
    scratch: &mut Scratch,
    span: DriftSpan,
) -> Result<bool, Error> {
    if metric.is_identity() && matches!(span.draw, Draw::Gaussian) {
        // Gaussian `dK/dv` is `v`, and `L` is `I`, so the drift is `dt * v`.
        if !(span.kt.is_finite() && span.kt > 0.0) {
            return Err(Error::Invalid("kT must be finite and positive"));
        }
        crate::error::len_eq(metric.dim(), q.len())?;
        crate::error::len_eq(metric.dim(), v.len())?;
        for (slot, speed) in q.iter_mut().zip(v) {
            *slot += span.dt * speed;
        }
    } else {
        match velocity(span.draw, v, span.kt, &mut scratch.speed) {
            Err(Error::NonFinite) => return Ok(false),
            speed => speed?,
        }
        metric.apply(&scratch.speed, &mut scratch.image)?;
        for (slot, speed) in q.iter_mut().zip(&scratch.image) {
            *slot += span.dt * speed;
        }
    }
    if let Some(constraint) = constraint {
        constraint.project_position(q)?;
    }
    Ok(true)
}

/// Where a force evaluation sits in a trajectory.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stop {
    /// A standalone leapfrog or Omelyan step. Every point reads the energy.
    End,
    /// A point before the last one of [`integrate`].
    Interior,
    /// The last point of [`integrate`].
    Last,
}

struct Flight {
    draw: Draw,
    kt: f64,
    eps: f64,
    stop: Stop,
}

fn step_leapfrog<T: Target + ?Sized>(
    geometry: &mut Geometry<'_, T>,
    phase: &mut Phase<'_>,
    scratch: &mut Scratch,
    flight: Flight,
) -> Result<(u32, StepResult), Error> {
    let Flight {
        draw,
        kt,
        eps,
        stop,
    } = flight;
    kick(
        geometry.metric,
        geometry.tangent,
        phase.v,
        phase.gradient,
        scratch,
        0.5 * eps,
    )?;
    if !drift(
        geometry.metric,
        geometry.constraint,
        phase.q,
        phase.v,
        scratch,
        DriftSpan { draw, kt, dt: eps },
    )? {
        return Ok((0, StepResult::Divergent));
    }
    let (spent, result) = force(geometry.target, phase.q, phase.gradient, phase.energy, stop)?;
    if result == StepResult::Moved {
        kick(
            geometry.metric,
            geometry.tangent,
            phase.v,
            phase.gradient,
            scratch,
            0.5 * eps,
        )?;
    }
    Ok((spent, result))
}

fn step_omelyan<T: Target + ?Sized>(
    geometry: &mut Geometry<'_, T>,
    phase: &mut Phase<'_>,
    scratch: &mut Scratch,
    flight: Flight,
    lambda: f64,
) -> Result<(u32, StepResult), Error> {
    let Flight {
        draw,
        kt,
        eps,
        stop,
    } = flight;
    if !lambda.is_finite() {
        return Err(Error::Invalid("the Omelyan coefficient must be finite"));
    }
    kick(
        geometry.metric,
        geometry.tangent,
        phase.v,
        phase.gradient,
        scratch,
        lambda * eps,
    )?;
    if !drift(
        geometry.metric,
        geometry.constraint,
        phase.q,
        phase.v,
        scratch,
        DriftSpan {
            draw,
            kt,
            dt: 0.5 * eps,
        },
    )? {
        return Ok((0, StepResult::Divergent));
    }
    let middle = match stop {
        Stop::End => Stop::End,
        Stop::Interior | Stop::Last => Stop::Interior,
    };
    let (first_spent, first) = force(
        geometry.target,
        phase.q,
        phase.gradient,
        phase.energy,
        middle,
    )?;
    if first != StepResult::Moved {
        return Ok((first_spent, first));
    }
    kick(
        geometry.metric,
        geometry.tangent,
        phase.v,
        phase.gradient,
        scratch,
        (1.0 - 2.0 * lambda) * eps,
    )?;
    if !drift(
        geometry.metric,
        geometry.constraint,
        phase.q,
        phase.v,
        scratch,
        DriftSpan {
            draw,
            kt,
            dt: 0.5 * eps,
        },
    )? {
        return Ok((first_spent, StepResult::Divergent));
    }
    let (second_spent, second) =
        force(geometry.target, phase.q, phase.gradient, phase.energy, stop)?;
    if second == StepResult::Moved {
        kick(
            geometry.metric,
            geometry.tangent,
            phase.v,
            phase.gradient,
            scratch,
            lambda * eps,
        )?;
    }
    Ok((first_spent + second_spent, second))
}

fn force<T: Target + ?Sized>(
    target: &mut T,
    q: &[f64],
    gradient: &mut [f64],
    energy: &mut f64,
    stop: Stop,
) -> Result<(u32, StepResult), Error> {
    if !target.admit(q) {
        return Ok((0, StepResult::Boundary));
    }
    if stop != Stop::Interior {
        let found = target.evaluate(q, gradient)?;
        return Ok((1, classify(found, gradient, energy)?));
    }
    let result = match target.slope(q, gradient)? {
        Slope::Ready if crate::error::all_finite(gradient) => StepResult::Moved,
        Slope::Ready | Slope::Divergent => StepResult::Divergent,
        Slope::Outside => StepResult::Boundary,
        Slope::Exhausted => StepResult::Exhausted,
    };
    Ok((1, result))
}

fn classify(found: Evaluation, gradient: &[f64], energy: &mut f64) -> Result<StepResult, Error> {
    match found {
        Evaluation::Outside => Ok(StepResult::Boundary),
        Evaluation::Exhausted => Ok(StepResult::Exhausted),
        Evaluation::Energy(value) => {
            if !value.is_finite() || !crate::error::all_finite(gradient) {
                Ok(StepResult::Divergent)
            } else {
                *energy = value;
                Ok(StepResult::Moved)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::momentum::kinetic;

    struct Harmonic;

    impl Target for Harmonic {
        fn dim(&self) -> usize {
            1
        }

        fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
            gradient[0] = q[0];
            Ok(Evaluation::Energy(0.5 * q[0] * q[0]))
        }
    }

    #[derive(Default)]
    struct Counted {
        full: u32,
        interior: u32,
    }

    impl Target for Counted {
        fn dim(&self) -> usize {
            1
        }

        fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
            self.full += 1;
            Harmonic.evaluate(q, gradient)
        }

        fn slope(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Slope, Error> {
            self.interior += 1;
            gradient[0] = q[0];
            Ok(Slope::Ready)
        }
    }

    #[test]
    fn a_trajectory_reads_the_energy_once() {
        for (kind, per_step) in [
            (Integrator::Leapfrog, 1u32),
            (Integrator::Omelyan(OMELYAN_LAMBDA), 2),
        ] {
            let metric = Metric::identity(1).unwrap();
            let tangent = Tangent::free(1).unwrap();
            let (mut q, mut v, mut g) = ([0.3], [0.4], [0.3]);
            let mut energy = 0.045;
            let mut target = Counted::default();
            let mut geometry = Geometry {
                target: &mut target,
                metric: &metric,
                constraint: None,
                tangent: &tangent,
            };
            let spec = StepSpec {
                kind,
                steps: 5,
                draw: Draw::Gaussian,
                kt: 1.0,
                eps: 0.2,
            };
            let mut phase = Phase {
                q: &mut q,
                v: &mut v,
                gradient: &mut g,
                energy: &mut energy,
            };
            let done = integrate(&mut geometry, &mut phase, spec, &mut Scratch::new(1)).unwrap();
            assert_eq!(done, (5 * per_step, StepResult::Moved));
            assert_eq!((target.full, target.interior), (1, 5 * per_step - 1));
            assert_eq!(energy, 0.5 * q[0] * q[0]);
        }
    }

    #[test]
    fn a_standalone_step_reads_the_energy() {
        let metric = Metric::identity(1).unwrap();
        let tangent = Tangent::free(1).unwrap();
        let (mut q, mut v, mut g) = ([0.3], [0.4], [0.3]);
        let mut energy = 0.045;
        let mut target = Counted::default();
        let mut geometry = Geometry {
            target: &mut target,
            metric: &metric,
            constraint: None,
            tangent: &tangent,
        };
        let mut phase = Phase {
            q: &mut q,
            v: &mut v,
            gradient: &mut g,
            energy: &mut energy,
        };
        leapfrog(
            &mut geometry,
            &mut phase,
            Draw::Gaussian,
            1.0,
            &mut Scratch::new(1),
            0.2,
        )
        .unwrap();
        assert_eq!((target.full, target.interior), (1, 0));
    }

    fn state(eps: f64, steps: usize, kind: Integrator) -> (f64, f64, f64) {
        let metric = Metric::identity(1).unwrap();
        let tangent = Tangent::free(1).unwrap();
        let mut q = vec![0.3];
        let mut v = vec![0.4];
        let mut g = vec![0.3];
        let mut energy = 0.5 * 0.3 * 0.3;
        let mut scratch = Scratch::new(1);
        let h0 = energy + kinetic(Draw::Gaussian, &v, 1.0).unwrap();
        let mut geometry = Geometry {
            target: &mut Harmonic,
            metric: &metric,
            constraint: None,
            tangent: &tangent,
        };
        integrate(
            &mut geometry,
            &mut Phase {
                q: &mut q,
                v: &mut v,
                gradient: &mut g,
                energy: &mut energy,
            },
            StepSpec {
                kind,
                steps,
                draw: Draw::Gaussian,
                kt: 1.0,
                eps,
            },
            &mut scratch,
        )
        .unwrap();
        let h1 = energy + kinetic(Draw::Gaussian, &v, 1.0).unwrap();
        (q[0], v[0], (h1 - h0).abs())
    }

    fn reverses(kind: Integrator) {
        let metric = Metric::identity(1).unwrap();
        let tangent = Tangent::free(1).unwrap();
        let mut q = vec![0.3];
        let mut v = vec![0.4];
        let mut g = vec![0.3];
        let mut energy = 0.5 * 0.3 * 0.3;
        let mut scratch = Scratch::new(1);
        let q0 = q[0];
        let v0 = v[0];
        let spec = StepSpec {
            kind,
            steps: 7,
            draw: Draw::Gaussian,
            kt: 1.0,
            eps: 0.2,
        };
        let mut geometry = Geometry {
            target: &mut Harmonic,
            metric: &metric,
            constraint: None,
            tangent: &tangent,
        };
        integrate(
            &mut geometry,
            &mut Phase {
                q: &mut q,
                v: &mut v,
                gradient: &mut g,
                energy: &mut energy,
            },
            spec,
            &mut scratch,
        )
        .unwrap();
        v[0] = -v[0];
        let mut geometry = Geometry {
            target: &mut Harmonic,
            metric: &metric,
            constraint: None,
            tangent: &tangent,
        };
        integrate(
            &mut geometry,
            &mut Phase {
                q: &mut q,
                v: &mut v,
                gradient: &mut g,
                energy: &mut energy,
            },
            spec,
            &mut scratch,
        )
        .unwrap();
        assert!((q[0] - q0).abs() < 1e-12, "position {}", q[0]);
        assert!((v[0] + v0).abs() < 1e-12, "velocity {}", v[0]);
    }

    #[test]
    fn leapfrog_is_reversible_and_second_order() {
        reverses(Integrator::Leapfrog);
        let coarse = state(0.2, 20, Integrator::Leapfrog).2;
        let fine = state(0.1, 40, Integrator::Leapfrog).2;
        assert!(fine < coarse / 3.0, "coarse {coarse}, fine {fine}");
    }

    #[test]
    fn omelyan_is_reversible_and_second_order() {
        reverses(Integrator::Omelyan(OMELYAN_LAMBDA));
        let coarse = state(0.2, 20, Integrator::Omelyan(OMELYAN_LAMBDA)).2;
        let fine = state(0.1, 40, Integrator::Omelyan(OMELYAN_LAMBDA)).2;
        assert!(fine < coarse / 3.0, "coarse {coarse}, fine {fine}");
    }

    struct HalfLine {
        calls: u32,
    }

    impl Target for HalfLine {
        fn dim(&self) -> usize {
            1
        }

        fn admit(&mut self, q: &[f64]) -> bool {
            q[0] >= 0.0
        }

        fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
            self.calls += 1;
            gradient[0] = q[0];
            Ok(Evaluation::Energy(0.5 * q[0] * q[0]))
        }
    }

    #[test]
    fn a_refused_point_does_not_evaluate_the_force() {
        let metric = Metric::identity(1).unwrap();
        let tangent = Tangent::free(1).unwrap();
        let mut target = HalfLine { calls: 0 };
        let mut q = vec![-1.0];
        let mut v = vec![0.1];
        let mut g = vec![0.0];
        let mut energy = 0.0;
        let mut scratch = Scratch::new(1);
        let mut geometry = Geometry {
            target: &mut target,
            metric: &metric,
            constraint: None,
            tangent: &tangent,
        };
        let (spent, result) = leapfrog(
            &mut geometry,
            &mut Phase {
                q: &mut q,
                v: &mut v,
                gradient: &mut g,
                energy: &mut energy,
            },
            Draw::Gaussian,
            1.0,
            &mut scratch,
            0.5,
        )
        .unwrap();
        assert_eq!(result, StepResult::Boundary);
        assert_eq!(spent, 0);
        assert_eq!(target.calls, 0);
    }
}
