//! BAOAB Langevin step on a Euclidean space with a diagonal mass.
//!
//! One step is the splitting B A O A B of Leimkuhler and Matthews, Applied
//! Mathematics Research eXpress 2013, article abt010. B is a half kick from
//! the force, A is a half drift, and O is the exact Ornstein-Uhlenbeck solve
//! `v <- e^{-gamma dt} v + sqrt(kT (1 - e^{-2 gamma dt}) / m) xi`.
//!
//! The three pieces are [`crate::langevin::kick_diagonal`], [`crate::langevin::drift`] and
//! [`crate::langevin::ornstein_uhlenbeck_diagonal`], so a manifold stepper can keep its own
//! drift and call the kick and the O step. [`crate::langevin::baoab_diagonal`] runs all five
//! stages, projects linear constraints in the mass metric, and calls a
//! [`crate::langevin::DriftHook`] after each drift. The hook is where a wall reflection stays.
//!
//! A physical mass is [`crate::metric::Metric::physical`], which does not clamp.
//! A Euclidean constraint is [`crate::constraint::Constraint`]. The identity
//! fast path lives inside [`crate::langevin::baoab_on_metric`].

use crate::constraint::{Constraint, Tangent};
use crate::error::{Error, dot, len_eq};
use crate::metric::Metric;
use crate::momentum::UnitNormal;

type Result<T> = core::result::Result<T, Error>;
use crate::target::{Evaluation, Target};

/// Temperature, friction and timestep of one BAOAB step.
///
/// There is no default friction. The caller names every coefficient.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LangevinConfig {
    time_step: f64,
    friction: f64,
    thermal: f64,
}

impl LangevinConfig {
    /// `time_step` and `friction` are finite, `time_step > 0`, `friction >= 0`.
    /// `thermal` is `kT`, finite and non-negative.
    ///
    /// # Errors
    ///
    /// A coefficient is outside that domain.
    pub fn new(time_step: f64, friction: f64, thermal: f64) -> Result<Self> {
        let config = Self {
            time_step: 0.0,
            friction: 0.0,
            thermal: 0.0,
        };
        config
            .with_time_step(time_step)?
            .with_friction(friction)?
            .with_thermal(thermal)
    }

    /// Timestep `dt`.
    #[must_use]
    pub fn time_step(&self) -> f64 {
        self.time_step
    }

    /// Friction `gamma` in the Ornstein-Uhlenbeck drift `-gamma v`.
    #[must_use]
    pub fn friction(&self) -> f64 {
        self.friction
    }

    /// Thermal energy `kT` in the same units as the potential.
    #[must_use]
    pub fn thermal(&self) -> f64 {
        self.thermal
    }

    /// Replace the timestep.
    ///
    /// # Errors
    ///
    /// `time_step` is not finite and positive.
    pub fn with_time_step(mut self, time_step: f64) -> Result<Self> {
        if !time_step.is_finite() || time_step <= 0.0 {
            return Err(Error::Invalid(
                "Langevin timestep must be finite and positive",
            ));
        }
        self.time_step = time_step;
        Ok(self)
    }

    /// Replace the friction. Zero friction leaves the O step as the identity.
    ///
    /// # Errors
    ///
    /// `friction` is not finite and non-negative.
    pub fn with_friction(mut self, friction: f64) -> Result<Self> {
        if !friction.is_finite() || friction < 0.0 {
            return Err(Error::Invalid(
                "Langevin friction must be finite and non-negative",
            ));
        }
        self.friction = friction;
        Ok(self)
    }

    /// Replace `kT`.
    ///
    /// # Errors
    ///
    /// `thermal` is not finite and non-negative.
    pub fn with_thermal(mut self, thermal: f64) -> Result<Self> {
        if !thermal.is_finite() || thermal < 0.0 {
            return Err(Error::Invalid("kT must be finite and non-negative"));
        }
        self.thermal = thermal;
        Ok(self)
    }
}

/// Decay and noise amplitude of one exact Ornstein-Uhlenbeck step.
///
/// `velocity <- decay * velocity + amplitude * xi` for a standard normal `xi`
/// when the equilibrium variance of that velocity component is `amplitude^2 / (1 - decay^2)`,
/// which is `kT / m` for [`ornstein_uhlenbeck_diagonal`].
#[derive(Clone, Copy, Debug)]
pub struct OuCoefficients {
    /// `exp(-gamma dt)`.
    pub decay: f64,
    /// `kT * (1 - exp(-2 gamma dt))`, before division by the mass.
    pub thermal_scale: f64,
}

/// Coefficients of the O step.
///
/// `1 - exp(-2 gamma dt)` is computed as `-exp_m1(-2 gamma dt)`, which is the
/// form rgflux uses so a small `gamma dt` does not cancel.
///
/// # Errors
///
/// `friction` is negative or non-finite, or `dt` is not finite and positive,
/// or `thermal` is negative or non-finite.
#[inline]
pub fn ou_coefficients(friction: f64, dt: f64, thermal: f64) -> Result<OuCoefficients> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(Error::Invalid(
            "Ornstein-Uhlenbeck timestep must be finite and positive",
        ));
    }
    if !friction.is_finite() || friction < 0.0 || !thermal.is_finite() || thermal < 0.0 {
        return Err(Error::Invalid(
            "Ornstein-Uhlenbeck friction and kT must be finite and non-negative",
        ));
    }
    let decay = rgsafemath_core::exp_certified(-friction * dt);
    let raw = -rgsafemath_core::expm1_certified(-2.0 * friction * dt);
    let one_minus = if raw < 0.0 { 0.0 } else { raw };
    Ok(OuCoefficients {
        decay,
        thermal_scale: thermal * one_minus,
    })
}

/// What a kick and a thermal noise draw need from a mass matrix.
///
/// `add_kick` adds `factor * M^{-1} force` to the velocity. `scale_thermal_noise`
/// maps independent standard normals to a draw of `N(0, thermal M^{-1})`.
/// A dense metric with `M^{-1} = L L^T` implements both with `L`.
/// `velocity_i += factor * force_i / mass_i`.
///
/// `force` is the physical force `F = -dU/dq`. A half kick passes `factor = dt / 2`.
///
/// # Errors
///
/// Lengths differ, a mass is not finite and positive, or a value is non-finite.
pub fn kick_diagonal(
    velocity: &mut [f64],
    force: &[f64],
    masses: &[f64],
    factor: f64,
) -> Result<()> {
    if velocity.len() != masses.len() || force.len() != masses.len() {
        return Err(Error::Dimension {
            expected: masses.len(),
            got: velocity.len().max(force.len()),
        });
    }
    if !factor.is_finite() {
        return Err(Error::Invalid("kick factor"));
    }
    for ((slot, component), mass) in velocity.iter_mut().zip(force).zip(masses) {
        if !component.is_finite() || !slot.is_finite() {
            return Err(Error::Invalid("kick"));
        }
        if !mass.is_finite() || *mass <= 0.0 {
            return Err(Error::Invalid("mass must be finite and positive"));
        }
        *slot += factor * component / mass;
    }
    Ok(())
}

/// `position += factor * velocity`.
///
/// A half drift passes `factor = dt / 2`. The velocity is not modified.
///
/// # Errors
///
/// Lengths differ, or a value is non-finite.
pub fn drift(position: &mut [f64], velocity: &[f64], factor: f64) -> Result<()> {
    if position.len() != velocity.len() {
        return Err(Error::Dimension {
            expected: velocity.len(),
            got: position.len(),
        });
    }
    if !factor.is_finite() {
        return Err(Error::Invalid("drift factor"));
    }
    for (slot, component) in position.iter_mut().zip(velocity) {
        if !slot.is_finite() || !component.is_finite() {
            return Err(Error::Invalid("drift"));
        }
        *slot += factor * component;
    }
    Ok(())
}

/// Exact O step for a diagonal mass.
///
/// `velocity_i <- decay * velocity_i + sqrt(thermal_scale / mass_i) * xi_i`.
/// Build `decay` and `thermal_scale` with [`ou_coefficients`].
///
/// # Errors
///
/// Lengths differ, a mass is not finite and positive, or a coefficient is non-finite.
pub fn ornstein_uhlenbeck_diagonal<N: UnitNormal + ?Sized>(
    velocity: &mut [f64],
    masses: &[f64],
    coefficients: OuCoefficients,
    noise: &mut N,
) -> Result<()> {
    if velocity.len() != masses.len() {
        return Err(Error::Dimension {
            expected: masses.len(),
            got: velocity.len(),
        });
    }
    if !coefficients.decay.is_finite() || !coefficients.thermal_scale.is_finite() {
        return Err(Error::Invalid("Ornstein-Uhlenbeck coefficients"));
    }
    for (slot, mass) in velocity.iter_mut().zip(masses) {
        if !mass.is_finite() || *mass <= 0.0 {
            return Err(Error::Invalid("mass must be finite and positive"));
        }
        let width = (coefficients.thermal_scale / mass).sqrt();
        let draw = noise.unit_normal();
        *slot = coefficients.decay * *slot + width * draw;
        if !slot.is_finite() {
            return Err(Error::Invalid("Ornstein-Uhlenbeck velocity"));
        }
    }
    Ok(())
}

/// Exact O step when every component has equilibrium variance `kT`.
///
/// This is the whitened velocity of rgflux's plane sampler: the kick that
/// multiplies the noise does not divide by a mass.
///
/// # Errors
///
/// A coefficient is non-finite, or a velocity becomes non-finite.
pub fn ornstein_uhlenbeck_isotropic<N: UnitNormal + ?Sized>(
    velocity: &mut [f64],
    coefficients: OuCoefficients,
    noise: &mut N,
) -> Result<()> {
    if !coefficients.decay.is_finite() || !coefficients.thermal_scale.is_finite() {
        return Err(Error::Invalid("Ornstein-Uhlenbeck coefficients"));
    }
    let width = coefficients.thermal_scale.sqrt();
    for slot in velocity.iter_mut() {
        let draw = noise.unit_normal();
        *slot = coefficients.decay * *slot + width * draw;
        if !slot.is_finite() {
            return Err(Error::Invalid("Ornstein-Uhlenbeck velocity"));
        }
    }
    Ok(())
}

/// Position and velocity around one drift half-step.
///
/// The metric, the tangent and the constraint are the ones the step is
/// using. A hook reflects with [`specular`] through these borrows, so the
/// caller does not keep a second copy.
pub struct Drift<'a> {
    /// Position before this half-step.
    pub before: &'a [f64],
    /// Position after the free drift, before the hook.
    pub position: &'a mut [f64],
    /// Velocity after the free drift.
    pub velocity: &'a mut [f64],
    /// Factor `L` for this drift. Absent on a diagonal step with no constraint.
    pub metric: Option<&'a Metric>,
    /// Bound tangent. Absent on a diagonal step.
    pub tangent: Option<&'a Tangent>,
    /// Linear constraint, when the step has one.
    pub constraint: Option<&'a Constraint>,
}

/// Called after each drift half-step.
///
/// rgflux reflects at a wall here. The BAOAB step projects a linear constraint
/// again after the hook returns, so a reflection that leaves the plane by
/// roundoff is put back. [`Drift::before`] is the position the drift started from.
pub trait DriftHook {
    /// Whether this hook reads the position from before the drift.
    ///
    /// A hook that returns false skips the copy and [`Self::after_drift`].
    /// The default is true, so a closure that reads [`Drift::before`] still sees it.
    fn watches(&self) -> bool {
        true
    }

    /// Adjust the drifted position and the velocity in place.
    ///
    /// # Errors
    ///
    /// The hook could not keep a finite state. BAOAB then stops.
    fn after_drift(&mut self, drift: Drift<'_>) -> Result<()>;
}

impl DriftHook for () {
    fn watches(&self) -> bool {
        false
    }

    fn after_drift(&mut self, _drift: Drift<'_>) -> Result<()> {
        Ok(())
    }
}

impl<F> DriftHook for F
where
    F: FnMut(Drift<'_>) -> Result<()>,
{
    fn after_drift(&mut self, drift: Drift<'_>) -> Result<()> {
        self(drift)
    }
}

/// One specular reflection across a wall.
///
/// `normal` is the Euclidean wall normal. `gap` is the signed distance
/// already past that plane. The whitened normal `L^T n` is projected onto
/// the tangent first. The position then moves by twice that gap along
/// `L` times the projected normal, and the velocity reverses along the
/// projected normal. A gap of zero leaves the position where it is.
pub struct Specular<'a> {
    /// Factor `L` with `M^{-1} = L L^T`.
    pub metric: &'a Metric,
    /// Tangent plane. `None` leaves the whitened normal unprojected.
    pub tangent: Option<&'a Tangent>,
    /// Position to mirror. `None` mirrors the velocity only.
    pub position: Option<&'a mut [f64]>,
    /// Whitened velocity.
    pub velocity: &'a mut [f64],
    /// Euclidean outward normal.
    pub normal: &'a [f64],
    /// Signed distance already past the wall.
    pub gap: f64,
    /// Scratch of length `dim`. Must not alias the state.
    pub scratch: &'a mut [f64],
    /// Scratch of length `dim`. Must not alias the state.
    pub image: &'a mut [f64],
}

/// Mirror the position by the gap and reflect the whitened velocity.
///
/// # Errors
///
/// [`Error::Dimension`] when a length disagrees, [`Error::NonFinite`] when
/// `gap` or the normal is not finite, and [`Error::NoTangent`] when the
/// projected whitened normal vanishes.
pub fn specular(hit: Specular<'_>) -> Result<()> {
    let Specular {
        metric,
        tangent,
        position,
        velocity,
        normal,
        gap,
        scratch,
        image,
    } = hit;
    let dim = metric.dim();
    crate::error::len_eq(dim, velocity.len())?;
    crate::error::len_eq(dim, normal.len())?;
    crate::error::len_eq(dim, scratch.len())?;
    if let Some(position) = position.as_deref() {
        crate::error::len_eq(dim, position.len())?;
        crate::error::len_eq(dim, image.len())?;
    }
    if !gap.is_finite() || normal.iter().any(|component| !component.is_finite()) {
        return Err(Error::NonFinite);
    }
    metric.apply_transpose(normal, scratch)?;
    if let Some(tangent) = tangent {
        tangent.project(scratch)?;
    }
    let size = dot(scratch, scratch);
    if !(size.is_finite() && size > 0.0) {
        return Err(Error::NoTangent);
    }
    if let Some(position) = position {
        metric.apply(scratch, image)?;
        crate::error::axpy(position, -2.0 * gap / size, image);
    }
    let component = dot(scratch, velocity);
    crate::error::axpy(velocity, -2.0 * component / size, scratch);
    if velocity.iter().any(|slot| !slot.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

/// What one finished BAOAB step reports.
#[derive(Clone, Copy, Debug)]
pub struct StepReport {
    /// Potential returned by the closing evaluation.
    pub potential: f64,
    /// `sum_i m_i v_i^2 / 2` after the closing kick.
    pub kinetic: f64,
    /// Gradient evaluations. A finished step evaluates twice.
    pub evaluations: u32,
    /// Times the closing point was outside the support.
    pub boundary: u32,
}

fn kinetic_diagonal(velocity: &[f64], masses: &[f64]) -> Result<f64> {
    let mut sum = 0.0;
    for (component, mass) in velocity.iter().zip(masses) {
        sum += mass * component * component;
    }
    let kinetic = 0.5 * sum;
    if !kinetic.is_finite() {
        return Err(Error::Invalid("kinetic energy"));
    }
    Ok(kinetic)
}

fn load_gradient<T: Target + ?Sized>(
    target: &mut T,
    position: &[f64],
    gradient: &mut [f64],
) -> Result<f64> {
    if position.len() != target.dim() || gradient.len() != target.dim() {
        return Err(Error::Dimension {
            expected: target.dim(),
            got: position.len().max(gradient.len()),
        });
    }
    match target.evaluate(position, gradient)? {
        Evaluation::Outside => Err(Error::Invalid("the position is outside the support")),
        Evaluation::Exhausted => Err(Error::Exhausted),
        Evaluation::Energy(energy) => {
            if !energy.is_finite() {
                return Err(Error::Invalid("potential"));
            }
            if gradient.iter().any(|component| !component.is_finite()) {
                return Err(Error::Invalid("gradient"));
            }
            Ok(energy)
        }
    }
}

fn drift_half<H: DriftHook + ?Sized>(
    position: &mut [f64],
    velocity: &mut [f64],
    half: f64,
    constraint: Option<&Constraint>,
    held: Option<&mut (Metric, Vec<f64>)>,
    image: &mut [f64],
    hook: &mut H,
) -> Result<()> {
    if hook.watches() {
        image.copy_from_slice(position);
    }
    drift(position, velocity, half)?;
    if hook.watches() {
        hook.after_drift(Drift {
            before: image,
            position,
            velocity,
            metric: held.as_ref().map(|(metric, _)| metric),
            tangent: None,
            constraint,
        })?;
    }
    if let (Some(constraint), Some((metric, scratch))) = (constraint, held) {
        constraint.project_with_metric(metric, position, scratch, image)?;
        constraint.project_velocity_with_metric(metric, velocity, scratch, image)?;
    }
    Ok(())
}

/// Hook, random source, target and gradient buffer for one BAOAB step.
pub struct StepContext<'a, H: ?Sized, R: ?Sized, T: ?Sized> {
    /// Called after each drift half-step.
    pub hook: &'a mut H,
    /// Source of the Ornstein-Uhlenbeck normals.
    pub rng: &'a mut R,
    /// Potential and `dU/dq`.
    pub target: &'a mut T,
    /// Caller-owned buffer. On success it holds `dU/dq` at the new position.
    pub gradient: &'a mut [f64],
    /// Caller-owned buffer of length `dim`. A hook that watches stores the pre-drift position here.
    pub image: &'a mut [f64],
}

/// One diagonal-mass BAOAB step.
///
/// [`StepContext::gradient`] has length `dim`. The step writes `dU/dq` there
/// and kicks with the force `-dU/dq`. An outside point or a non-finite energy
/// or gradient is an error, including at the start.
///
/// `constraint` uses the same `masses`. The hook runs after each half drift.
/// A hook that does not watch, and no constraint, leaves `context.image` unread.
///
/// # Errors
///
/// Shapes differ, the configuration was not built by [`LangevinConfig::new`],
/// the target is outside or non-finite, or a projection fails. A watching
/// hook or a constraint returns [`Error::Dimension`] when `context.image`
/// is not length `dim`, instead of panicking on the copy.
pub fn baoab_diagonal<T, H, N>(
    position: &mut [f64],
    velocity: &mut [f64],
    masses: &[f64],
    config: &LangevinConfig,
    constraint: Option<&Constraint>,
    context: &mut StepContext<'_, H, N, T>,
) -> Result<StepReport>
where
    T: Target + ?Sized,
    H: DriftHook + ?Sized,
    N: UnitNormal + ?Sized,
{
    let dim = masses.len();
    if masses.is_empty() || !masses.iter().all(|mass| mass.is_finite() && *mass > 0.0) {
        return Err(Error::Invalid(
            "a physical mass must be finite and positive",
        ));
    }
    crate::error::len_eq(dim, position.len())?;
    crate::error::len_eq(dim, velocity.len())?;
    crate::error::len_eq(dim, context.gradient.len())?;
    if context.hook.watches() || constraint.is_some() {
        crate::error::len_eq(dim, context.image.len())?;
    }
    let mut held = None;
    if let Some(constraint) = constraint {
        if constraint.dim() != dim {
            return Err(Error::Dimension {
                expected: dim,
                got: constraint.dim(),
            });
        }
        let metric = Metric::physical(masses)?;
        let mut scratch = vec![0.0; dim];
        constraint.project_with_metric(&metric, position, &mut scratch, context.image)?;
        constraint.project_velocity_with_metric(&metric, velocity, &mut scratch, context.image)?;
        held = Some((metric, scratch));
    }
    let half = 0.5 * config.time_step;
    let mut evaluations = 0u32;
    let _opening = {
        let energy = load_gradient(context.target, position, context.gradient)?;
        evaluations += 1;
        energy
    };
    for component in context.gradient.iter_mut() {
        *component = -*component;
    }
    kick_diagonal(velocity, context.gradient, masses, half)?;
    if let (Some(constraint), Some((metric, scratch))) = (constraint, held.as_mut()) {
        constraint.project_velocity_with_metric(metric, velocity, scratch, context.image)?;
    }
    drift_half(
        position,
        velocity,
        half,
        constraint,
        held.as_mut(),
        context.image,
        context.hook,
    )?;
    let coefficients = ou_coefficients(config.friction, config.time_step, config.thermal)?;
    ornstein_uhlenbeck_diagonal(velocity, masses, coefficients, context.rng)?;
    if let (Some(constraint), Some((metric, scratch))) = (constraint, held.as_mut()) {
        constraint.project_velocity_with_metric(metric, velocity, scratch, context.image)?;
    }
    drift_half(
        position,
        velocity,
        half,
        constraint,
        held.as_mut(),
        context.image,
        context.hook,
    )?;
    let potential = load_gradient(context.target, position, context.gradient)?;
    evaluations += 1;
    for component in context.gradient.iter_mut() {
        *component = -*component;
    }
    kick_diagonal(velocity, context.gradient, masses, half)?;
    if let (Some(constraint), Some((metric, scratch))) = (constraint, held.as_mut()) {
        constraint.project_velocity_with_metric(metric, velocity, scratch, context.image)?;
    }
    // Restore dU/dq in the buffer the caller can read. The kick used the force.
    for component in context.gradient.iter_mut() {
        *component = -*component;
    }
    Ok(StepReport {
        potential,
        kinetic: kinetic_diagonal(velocity, masses)?,
        evaluations,
        boundary: 0,
    })
}

/// Metric, constraint and work buffers for [`baoab_on_metric`].
pub struct LangevinGeometry<'a> {
    /// Whitened factor, `M^{-1} = L L^T`.
    pub metric: &'a Metric,
    /// Optional linear constraint. `None` leaves the position free.
    pub constraint: Option<&'a Constraint>,
    /// Tangent of that constraint, or [`Tangent::free`].
    pub tangent: &'a Tangent,
    /// Length `dim`.
    pub scratch: &'a mut [f64],
    /// Length `dim`. Must not alias [`Self::scratch`].
    pub image: &'a mut [f64],
}

/// One BAOAB step on the shared metric.
///
/// The opening kick uses the gradient already in `context.gradient`, so a
/// step that starts from a cached gradient evaluates the target once, after
/// the second drift. The noise step is the whitened Ornstein-Uhlenbeck map:
/// every velocity component has equilibrium variance `kT`.
///
/// # Errors
///
/// A length does not match the target, the metric rejects a product, the
/// position leaves the support, or the closing energy or gradient is non-finite.
pub fn baoab_on_metric<T, H, N>(
    position: &mut [f64],
    velocity: &mut [f64],
    geometry: &mut LangevinGeometry<'_>,
    config: &LangevinConfig,
    context: &mut StepContext<'_, H, N, T>,
) -> Result<StepReport>
where
    T: Target + ?Sized,
    H: DriftHook + ?Sized,
    N: UnitNormal + ?Sized,
{
    let dim = context.target.dim();
    if position.len() != dim || velocity.len() != dim || context.gradient.len() != dim {
        return Err(Error::Dimension {
            expected: dim,
            got: position.len(),
        });
    }
    if geometry.scratch.len() != dim || geometry.image.len() != dim {
        return Err(Error::Dimension {
            expected: dim,
            got: geometry.scratch.len(),
        });
    }
    if geometry.metric.dim() != dim || geometry.tangent.dim() != dim {
        return Err(Error::Dimension {
            expected: dim,
            got: geometry.metric.dim(),
        });
    }
    if geometry.metric.is_identity() {
        return baoab_identity_plane(position, velocity, geometry, config, context);
    }
    baoab_metric(
        position,
        velocity,
        MetricParts {
            metric: geometry.metric,
            constraint: geometry.constraint,
            tangent: geometry.tangent,
            scratch: geometry.scratch,
            image: geometry.image,
            fix: None,
        },
        None,
        config,
        context,
    )
}

fn baoab_identity_plane<T, H, N>(
    position: &mut [f64],
    velocity: &mut [f64],
    geometry: &mut LangevinGeometry<'_>,
    config: &LangevinConfig,
    context: &mut StepContext<'_, H, N, T>,
) -> Result<StepReport>
where
    T: Target + ?Sized,
    H: DriftHook + ?Sized,
    N: UnitNormal + ?Sized,
{
    let half = 0.5 * config.time_step;
    kick_unchecked(velocity, context.gradient, half);
    geometry.tangent.project(velocity)?;
    identity_drift(position, velocity, geometry, half, context.hook)?;
    let coefficients = ou_coefficients(config.friction, config.time_step, config.thermal)?;
    let width = coefficients.thermal_scale.sqrt();
    for slot in velocity.iter_mut() {
        *slot = coefficients.decay * *slot + width * context.rng.unit_normal();
    }
    geometry.tangent.project(velocity)?;
    identity_drift(position, velocity, geometry, half, context.hook)?;
    let potential = load_gradient(context.target, position, context.gradient)?;
    kick_unchecked(velocity, context.gradient, half);
    geometry.tangent.project(velocity)?;
    if position.iter().any(|value| !value.is_finite()) {
        return Err(Error::Invalid("drift"));
    }
    if velocity.iter().any(|value| !value.is_finite()) {
        return Err(Error::Invalid("kick"));
    }
    Ok(StepReport {
        potential,
        kinetic: whitened_kinetic(velocity)?,
        evaluations: 1,
        boundary: 0,
    })
}

#[inline]
fn kick_unchecked(velocity: &mut [f64], gradient: &[f64], factor: f64) {
    for (slot, component) in velocity.iter_mut().zip(gradient) {
        *slot -= factor * component;
    }
}

fn identity_drift<H: DriftHook + ?Sized>(
    position: &mut [f64],
    velocity: &mut [f64],
    geometry: &mut LangevinGeometry<'_>,
    factor: f64,
    hook: &mut H,
) -> Result<()> {
    if hook.watches() {
        geometry.image.copy_from_slice(position);
    }
    for (slot, component) in position.iter_mut().zip(velocity.iter()) {
        *slot += factor * component;
    }
    if hook.watches() {
        hook.after_drift(Drift {
            before: geometry.image,
            position,
            velocity,
            metric: Some(geometry.metric),
            tangent: Some(geometry.tangent),
            constraint: geometry.constraint,
        })?;
    }
    if let Some(constraint) = geometry.constraint {
        constraint.project_position(position)?;
    }
    Ok(())
}

struct MetricParts<'a> {
    metric: &'a Metric,
    constraint: Option<&'a Constraint>,
    tangent: &'a Tangent,
    scratch: &'a mut [f64],
    image: &'a mut [f64],
    fix: Option<&'a mut crate::constraint::PositionFix>,
}

struct DriveCache<'a> {
    value: &'a mut [f64],
    gradient: &'a mut [f64],
    ready: &'a mut bool,
}

fn baoab_metric<T, H, N>(
    position: &mut [f64],
    velocity: &mut [f64],
    mut parts: MetricParts<'_>,
    mut drive: Option<&mut DriveCache<'_>>,
    config: &LangevinConfig,
    context: &mut StepContext<'_, H, N, T>,
) -> Result<StepReport>
where
    T: Target + ?Sized,
    H: DriftHook + ?Sized,
    N: UnitNormal + ?Sized,
{
    let half = 0.5 * config.time_step;
    metric_kick(
        velocity,
        context.gradient,
        &mut parts,
        drive.as_deref_mut(),
        half,
        false,
    )?;
    parts.tangent.project(velocity)?;
    metric_drift(position, velocity, &mut parts, half, context.hook)?;
    let coefficients = ou_coefficients(config.friction, config.time_step, config.thermal)?;
    ornstein_uhlenbeck_isotropic(velocity, coefficients, context.rng)?;
    parts.tangent.project(velocity)?;
    metric_drift(position, velocity, &mut parts, half, context.hook)?;
    let potential = load_gradient(context.target, position, context.gradient)?;
    metric_kick(velocity, context.gradient, &mut parts, drive, half, true)?;
    parts.tangent.project(velocity)?;
    Ok(StepReport {
        potential,
        kinetic: whitened_kinetic(velocity)?,
        evaluations: 1,
        boundary: 0,
    })
}

fn whitened_kinetic(velocity: &[f64]) -> Result<f64> {
    let mut kinetic = 0.0;
    for component in velocity {
        kinetic += 0.5 * component * component;
    }
    if !kinetic.is_finite() {
        return Err(Error::Invalid("kinetic energy"));
    }
    Ok(kinetic)
}

fn same_gradient(saved: &[f64], gradient: &[f64]) -> bool {
    saved.len() == gradient.len()
        && saved
            .iter()
            .zip(gradient)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

fn metric_kick(
    velocity: &mut [f64],
    gradient: &[f64],
    parts: &mut MetricParts<'_>,
    drive: Option<&mut DriveCache<'_>>,
    factor: f64,
    save: bool,
) -> Result<()> {
    if let Some(drive) = drive.as_ref()
        && *drive.ready
        && same_gradient(drive.gradient, gradient)
    {
        return apply_kick(velocity, drive.value, factor);
    }
    for (slot, component) in parts.image.iter_mut().zip(gradient) {
        *slot = -*component;
    }
    parts.metric.apply_transpose(parts.image, parts.scratch)?;
    apply_kick(velocity, parts.scratch, factor)?;
    if save && let Some(drive) = drive {
        drive.value.copy_from_slice(parts.scratch);
        drive.gradient.copy_from_slice(gradient);
        *drive.ready = true;
    }
    Ok(())
}

fn apply_kick(velocity: &mut [f64], kick: &[f64], factor: f64) -> Result<()> {
    for (slot, component) in velocity.iter_mut().zip(kick) {
        *slot += factor * component;
        if !slot.is_finite() {
            return Err(Error::Invalid("kick"));
        }
    }
    Ok(())
}

fn metric_drift<H: DriftHook + ?Sized>(
    position: &mut [f64],
    velocity: &mut [f64],
    parts: &mut MetricParts<'_>,
    factor: f64,
    hook: &mut H,
) -> Result<()> {
    if hook.watches() {
        parts.image.copy_from_slice(position);
    }
    parts.metric.apply(velocity, parts.scratch)?;
    for (slot, step) in position.iter_mut().zip(parts.scratch.iter()) {
        *slot += factor * step;
        if !slot.is_finite() {
            return Err(Error::Invalid("drift"));
        }
    }
    if hook.watches() {
        hook.after_drift(Drift {
            before: parts.image,
            position,
            velocity,
            metric: Some(parts.metric),
            tangent: Some(parts.tangent),
            constraint: parts.constraint,
        })?;
    }
    if let Some(fix) = parts.fix.as_mut() {
        fix.apply(position)?;
    } else if let Some(constraint) = parts.constraint {
        constraint.project_with_metric(parts.metric, position, parts.scratch, parts.image)?;
    }
    Ok(())
}

/// BAOAB state for one metric and one constraint, held for the whole run.
///
/// The type owns the metric, the constraint, the bound tangent, the
/// position correction, and the kick `L^T g` from the previous step. Rank one
/// stores `L (L^T n)`. A higher rank also stores the Gram matrix of those
/// directions, solved again on each drift without a new allocation. A later
/// step reuses the kick when the gradient has the same bits, including the
/// sign of zero. Replacing the metric or the constraint rebuilds the
/// correction and drops the kick. [`tangent`](Self::tangent) is the bound
/// tangent for use outside a step. During a step the hook reads the same
/// metric and tangent from [`Drift`].
///
/// On a rank-one constraint the first step does four metric products and
/// every later step does three: two drifts and the closing kick. The opening
/// kick is the previous closing kick. A higher-rank frame pays for its Gram
/// matrix in [`Self::new`], and a step then does the same three or four
/// products. [`baoab_on_metric`] is the same map with no stored kick.
#[derive(Clone, Debug)]
pub struct MetricRun {
    metric: Metric,
    constraint: Option<Constraint>,
    tangent: Tangent,
    fix: Option<crate::constraint::PositionFix>,
    drive: Vec<f64>,
    saved_gradient: Vec<f64>,
    drive_ready: bool,
    scratch: Vec<f64>,
    image: Vec<f64>,
}

impl MetricRun {
    /// Bind `metric` and `constraint` and store the position correction.
    ///
    /// `constraint` of `None` is free space. A direction with no component
    /// under `M^{-1}` is [`Error::NoTangent`] here, rather than on the first
    /// step.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] when the constraint and the metric differ in
    /// length, [`Error::NoTangent`] when a cached direction vanishes, and
    /// [`Error::Invalid`] when the dimension is zero.
    pub fn new(metric: Metric, constraint: Option<Constraint>) -> Result<Self> {
        let dim = metric.dim();
        let (tangent, fix) = prepare(&metric, constraint.as_ref())?;
        Ok(Self {
            metric,
            constraint,
            tangent,
            fix,
            drive: vec![0.0; dim],
            saved_gradient: vec![0.0; dim],
            drive_ready: false,
            scratch: vec![0.0; dim],
            image: vec![0.0; dim],
        })
    }

    /// Metric this run steps with.
    #[must_use]
    pub fn metric(&self) -> &Metric {
        &self.metric
    }

    /// Constraint this run steps with. `None` is free space.
    #[must_use]
    pub fn constraint(&self) -> Option<&Constraint> {
        self.constraint.as_ref()
    }

    /// Tangent bound to [`metric`](Self::metric). Use this outside a step.
    #[must_use]
    pub fn tangent(&self) -> &Tangent {
        &self.tangent
    }

    /// Replace the metric. The stored kick is dropped and the correction is rebuilt.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] when `metric` does not match the constraint, and
    /// [`Error::NoTangent`] when a direction vanishes under the new factor.
    pub fn set_metric(&mut self, metric: Metric) -> Result<()> {
        let constraint = self.constraint.clone();
        self.install(metric, constraint)
    }

    /// Replace the constraint. The stored kick is dropped and the correction is rebuilt.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] when `constraint` does not match the metric, and
    /// [`Error::NoTangent`] when a direction vanishes under the factor.
    pub fn set_constraint(&mut self, constraint: Option<Constraint>) -> Result<()> {
        let metric = self.metric.clone();
        self.install(metric, constraint)
    }

    /// One BAOAB step. `context.gradient` is the gradient at `position`.
    ///
    /// The buffers live on this value. A step does not allocate.
    ///
    /// # Errors
    ///
    /// A length does not match the metric, the position leaves the support,
    /// or the closing energy or gradient is non-finite.
    pub fn step<T, H, N>(
        &mut self,
        position: &mut [f64],
        velocity: &mut [f64],
        config: &LangevinConfig,
        context: &mut StepContext<'_, H, N, T>,
    ) -> Result<StepReport>
    where
        T: Target + ?Sized,
        H: DriftHook + ?Sized,
        N: UnitNormal + ?Sized,
    {
        let dim = self.metric.dim();
        if position.len() != dim || velocity.len() != dim || context.gradient.len() != dim {
            return Err(Error::Dimension {
                expected: dim,
                got: position.len(),
            });
        }
        if context.target.dim() != dim {
            return Err(Error::Dimension {
                expected: dim,
                got: context.target.dim(),
            });
        }
        if self.metric.is_identity() {
            let mut geometry = LangevinGeometry {
                metric: &self.metric,
                constraint: self.constraint.as_ref(),
                tangent: &self.tangent,
                scratch: &mut self.scratch,
                image: &mut self.image,
            };
            return baoab_identity_plane(position, velocity, &mut geometry, config, context);
        }
        let mut drive = DriveCache {
            value: &mut self.drive,
            gradient: &mut self.saved_gradient,
            ready: &mut self.drive_ready,
        };
        baoab_metric(
            position,
            velocity,
            MetricParts {
                metric: &self.metric,
                constraint: self.constraint.as_ref(),
                tangent: &self.tangent,
                scratch: &mut self.scratch,
                image: &mut self.image,
                fix: self.fix.as_mut(),
            },
            Some(&mut drive),
            config,
            context,
        )
    }

    fn install(&mut self, metric: Metric, constraint: Option<Constraint>) -> Result<()> {
        let (tangent, fix) = prepare(&metric, constraint.as_ref())?;
        let dim = metric.dim();
        self.drive.resize(dim, 0.0);
        self.saved_gradient.resize(dim, 0.0);
        self.scratch.resize(dim, 0.0);
        self.image.resize(dim, 0.0);
        self.metric = metric;
        self.constraint = constraint;
        self.tangent = tangent;
        self.fix = fix;
        self.drive_ready = false;
        Ok(())
    }

    #[cfg(test)]
    fn corrupt_drive(&mut self) {
        self.drive.fill(7.0);
    }
}

fn prepare(
    metric: &Metric,
    constraint: Option<&Constraint>,
) -> Result<(Tangent, Option<crate::constraint::PositionFix>)> {
    let Some(constraint) = constraint else {
        return Ok((Tangent::free(metric.dim())?, None));
    };
    len_eq(metric.dim(), constraint.dim())?;
    let tangent = constraint.bind(metric)?;
    let fix = constraint.position_fix(metric)?;
    Ok((tangent, Some(fix)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::FnTarget;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn harmonic(stiffness: f64) -> FnTarget<impl FnMut(&[f64], &mut [f64]) -> Result<Evaluation>> {
        FnTarget::new(1, move |q: &[f64], gradient: &mut [f64]| {
            gradient[0] = stiffness * q[0];
            Ok(Evaluation::Energy(0.5 * stiffness * q[0] * q[0]))
        })
        .expect("one coordinate")
    }

    #[test]
    fn identity_baoab_holds_a_coordinate_and_moves_the_free_one() {
        let config = LangevinConfig::new(0.1, 1.5, 0.25).unwrap();
        let metric = Metric::identity(2).unwrap();
        let constraint = Constraint::axis(2, 0, 0.3).unwrap();
        let tangent = constraint.bind(&metric).unwrap();
        let mut position = [0.3, 0.4];
        let mut velocity = [0.0, 0.2];
        let mut gradient = [0.0, 0.4];
        let mut scratch = [0.0; 2];
        let mut geom_image = [0.0; 2];
        let mut ctx_image = [0.0; 2];
        let mut rng = StdRng::seed_from_u64(3);
        let mut target = FnTarget::new(2, |q: &[f64], gradient: &mut [f64]| {
            gradient[0] = 0.0;
            gradient[1] = q[1];
            Ok(Evaluation::Energy(0.5 * q[1] * q[1]))
        })
        .unwrap();
        let mut hook = ();
        for _ in 0..20 {
            let mut geometry = LangevinGeometry {
                metric: &metric,
                constraint: Some(&constraint),
                tangent: &tangent,
                scratch: &mut scratch,
                image: &mut geom_image,
            };
            let mut context = StepContext {
                hook: &mut hook,
                rng: &mut rng,
                target: &mut target,
                gradient: &mut gradient,
                image: &mut ctx_image,
            };
            baoab_on_metric(
                &mut position,
                &mut velocity,
                &mut geometry,
                &config,
                &mut context,
            )
            .unwrap();
        }
        assert!((position[0] - 0.3).abs() < 1e-9);
        assert!(position[1].is_finite() && velocity[1].is_finite());
        assert!(velocity[0].abs() < 1e-8);
    }

    #[test]
    fn kick_and_drift_are_reversible() {
        let mut velocity = [1.5, -0.25];
        let force = [0.4, -1.2];
        let masses = [2.0, 0.5];
        let saved = velocity;
        kick_diagonal(&mut velocity, &force, &masses, 0.1).unwrap();
        kick_diagonal(&mut velocity, &force, &masses, -0.1).unwrap();
        assert!((velocity[0] - saved[0]).abs() < 1e-15);
        assert!((velocity[1] - saved[1]).abs() < 1e-15);
        let mut position = [0.2, 0.3];
        drift(&mut position, &velocity, 0.25).unwrap();
        drift(&mut position, &velocity, -0.25).unwrap();
        assert!((position[0] - 0.2).abs() < 1e-15);
    }

    #[test]
    fn the_hook_runs_twice_and_a_constraint_holds() {
        let masses = [1.0, 4.0];
        let mut calls = 0u32;
        let mut hook = |drift: Drift<'_>| {
            calls += 1;
            let _ = drift.before;
            Ok(())
        };
        let normal = [1.0, 0.0];
        let constraint = Constraint::new(2, &normal, &[0.3]).unwrap();
        let config = LangevinConfig::new(0.05, 1.0, 0.8).unwrap();
        let mut position = [0.3, 1.0];
        let mut velocity = [0.0, 0.2];
        let mut gradient = [0.0; 2];
        let mut image = [0.0; 2];
        let mut target = FnTarget::new(2, |q: &[f64], gradient: &mut [f64]| {
            gradient[0] = q[0];
            gradient[1] = 0.5 * q[1];
            Ok(Evaluation::Energy(0.5 * q[0] * q[0] + 0.25 * q[1] * q[1]))
        })
        .expect("two coordinates");
        let mut rng = StdRng::seed_from_u64(7);
        let mut context = StepContext {
            hook: &mut hook,
            rng: &mut rng,
            target: &mut target,
            gradient: &mut gradient,
            image: &mut image,
        };
        let report = baoab_diagonal(
            &mut position,
            &mut velocity,
            &masses,
            &config,
            Some(&constraint),
            &mut context,
        )
        .unwrap();
        assert_eq!(calls, 2);
        assert_eq!(report.evaluations, 2);
        assert!((position[0] - 0.3).abs() < 1e-12, "{}", position[0]);
        assert!(velocity[0].abs() < 1e-12, "{}", velocity[0]);
    }

    #[test]
    fn outside_and_a_non_finite_gradient_are_errors() {
        let masses = [1.0];
        let config = LangevinConfig::new(0.1, 0.0, 1.0).unwrap();
        let mut position = [0.0];
        let mut velocity = [0.0];
        let mut gradient = [0.0];
        let mut image = [0.0];
        let mut outside = FnTarget::new(1, |_q: &[f64], _g: &mut [f64]| Ok(Evaluation::Outside))
            .expect("one coordinate");
        let mut hook = ();
        let mut rng = StdRng::seed_from_u64(1);
        let mut context = StepContext {
            hook: &mut hook,
            rng: &mut rng,
            target: &mut outside,
            gradient: &mut gradient,
            image: &mut image,
        };
        let error = baoab_diagonal(
            &mut position,
            &mut velocity,
            &masses,
            &config,
            None,
            &mut context,
        );
        assert!(matches!(
            error,
            Err(Error::Invalid("the position is outside the support"))
        ));
        let mut bad = FnTarget::new(1, |_q: &[f64], gradient: &mut [f64]| {
            gradient[0] = f64::NAN;
            Ok(Evaluation::Energy(0.0))
        })
        .expect("one coordinate");
        let mut hook = ();
        let mut rng = StdRng::seed_from_u64(1);
        let mut context = StepContext {
            hook: &mut hook,
            rng: &mut rng,
            target: &mut bad,
            gradient: &mut gradient,
            image: &mut image,
        };
        let error = baoab_diagonal(
            &mut position,
            &mut velocity,
            &masses,
            &config,
            None,
            &mut context,
        );
        assert!(matches!(error, Err(Error::Invalid("gradient"))));
    }

    #[test]
    fn the_same_seed_repeats_and_a_harmonic_chain_holds_its_variances() {
        let config = LangevinConfig::new(0.02, 1.0, 1.0).unwrap();
        let masses = [1.0];
        let run = |seed| {
            let mut position = [0.0];
            let mut velocity = [0.0];
            let mut gradient = [0.0];
            let mut image = [0.0];
            let mut target = harmonic(1.0);
            let mut rng = StdRng::seed_from_u64(seed);
            let mut hook = ();
            let mut context = StepContext {
                hook: &mut hook,
                rng: &mut rng,
                target: &mut target,
                gradient: &mut gradient,
                image: &mut image,
            };
            for _ in 0..3 {
                baoab_diagonal(
                    &mut position,
                    &mut velocity,
                    &masses,
                    &config,
                    None,
                    &mut context,
                )
                .unwrap();
            }
            (position[0], velocity[0])
        };
        let first = run(5);
        let second = run(5);
        assert!((first.0 - second.0).abs() < 1e-15);
        assert!((first.1 - second.1).abs() < 1e-15);
        let other = run(6);
        assert!((first.0 - other.0).abs() > 1e-12 || (first.1 - other.1).abs() > 1e-12);

        let mut position = [0.2];
        let mut velocity = [0.0];
        let mut gradient = [0.0];
        let mut image = [0.0];
        let mut target = harmonic(1.0);
        let mut rng = StdRng::seed_from_u64(11);
        let mut hook = ();
        let mut context = StepContext {
            hook: &mut hook,
            rng: &mut rng,
            target: &mut target,
            gradient: &mut gradient,
            image: &mut image,
        };
        let burn = 500;
        let samples = 4_000;
        let mut q2 = 0.0;
        let mut v2 = 0.0;
        for step in 0..(burn + samples) {
            baoab_diagonal(
                &mut position,
                &mut velocity,
                &masses,
                &config,
                None,
                &mut context,
            )
            .unwrap();
            if step >= burn {
                q2 += position[0] * position[0];
                v2 += velocity[0] * velocity[0];
            }
        }
        q2 /= f64::from(samples);
        v2 /= f64::from(samples);
        assert!((q2 - 1.0).abs() < 0.2, "position variance {q2}");
        assert!((v2 - 1.0).abs() < 0.2, "velocity variance {v2}");
    }

    #[test]
    fn velocity_verlet_energy_error_drops_with_the_square_of_the_step() {
        // gamma = 0 is velocity Verlet. On a unit harmonic oscillator the
        // energy error over a fixed time is second order in dt.
        let masses = [1.0];
        let error_at = |dt: f64| {
            let steps = (20.0 / dt).round() as usize;
            let config = LangevinConfig::new(dt, 0.0, 0.0).unwrap();
            let mut position = [1.0];
            let mut velocity = [0.0];
            let mut gradient = [0.0];
            let mut image = [0.0];
            let mut target = harmonic(1.0);
            let mut rng = StdRng::seed_from_u64(0);
            let mut hook = ();
            let mut context = StepContext {
                hook: &mut hook,
                rng: &mut rng,
                target: &mut target,
                gradient: &mut gradient,
                image: &mut image,
            };
            let mut worst = 0.0_f64;
            for _ in 0..steps {
                let report = baoab_diagonal(
                    &mut position,
                    &mut velocity,
                    &masses,
                    &config,
                    None,
                    &mut context,
                )
                .unwrap();
                worst = worst.max((report.potential + report.kinetic - 0.5).abs());
            }
            worst
        };
        let coarse = error_at(0.05);
        let fine = error_at(0.025);
        assert!(coarse > 1e-6, "coarse error {coarse}");
        assert!(
            fine < coarse / 3.0,
            "fine {fine} did not drop by about four from {coarse}"
        );
    }

    struct Quiet;

    impl UnitNormal for Quiet {
        fn unit_normal(&mut self) -> f64 {
            0.0
        }
    }

    #[test]
    fn a_short_image_is_a_dimension_error_when_the_hook_watches() {
        let config = LangevinConfig::new(0.1, 1.0, 1.0).unwrap();
        let mut position = [0.2];
        let mut velocity = [0.0];
        let masses = [1.0];
        let mut gradient = [0.2];
        let mut target = harmonic(1.0);
        let mut noise = Quiet;
        let mut hook = |_drift: Drift<'_>| Ok(());
        let mut image = [];
        let mut context = StepContext {
            hook: &mut hook,
            rng: &mut noise,
            target: &mut target,
            gradient: &mut gradient,
            image: &mut image,
        };
        let err = baoab_diagonal(
            &mut position,
            &mut velocity,
            &masses,
            &config,
            None,
            &mut context,
        )
        .unwrap_err();
        assert_eq!(
            err,
            Error::Dimension {
                expected: 1,
                got: 0
            }
        );
    }

    #[test]
    fn a_free_step_leaves_an_unwatched_image_unread() {
        let config = LangevinConfig::new(0.1, 1.0, 1.0).unwrap();
        let mut position = [0.2];
        let mut velocity = [0.0];
        let masses = [1.0];
        let mut gradient = [0.2];
        let mut target = harmonic(1.0);
        let mut noise = Quiet;
        let mut hook = ();
        let mut image = [];
        let mut context = StepContext {
            hook: &mut hook,
            rng: &mut noise,
            target: &mut target,
            gradient: &mut gradient,
            image: &mut image,
        };
        let report = baoab_diagonal(
            &mut position,
            &mut velocity,
            &masses,
            &config,
            None,
            &mut context,
        )
        .unwrap();
        assert_eq!(report.evaluations, 2);
        assert!(position[0].is_finite());
    }

    #[test]
    fn a_caller_can_supply_the_normal_deviates() {
        let coefficients = ou_coefficients(1.0, 1.0, 1.0).unwrap();
        let mut velocity = [2.0];
        ornstein_uhlenbeck_isotropic(&mut velocity, coefficients, &mut Quiet).unwrap();
        let expected = 2.0 * (-1.0_f64).exp();
        assert!((velocity[0] - expected).abs() < 1e-12);
    }

    #[test]
    fn a_metric_step_evaluates_the_target_once() {
        let metric = Metric::identity(1).unwrap();
        let tangent = Tangent::free(1).unwrap();
        let mut scratch = [0.0];
        let mut image = [0.0];
        let mut geometry = LangevinGeometry {
            metric: &metric,
            constraint: None,
            tangent: &tangent,
            scratch: &mut scratch,
            image: &mut image,
        };
        let config = LangevinConfig::new(0.1, 1.0, 1.0).unwrap();
        let mut position = [0.2];
        let mut velocity = [0.0];
        let mut gradient = [0.2];
        let mut target = harmonic(1.0);
        let mut noise = Quiet;
        let mut hook = ();
        let mut spare = [0.0];
        let mut context = StepContext {
            hook: &mut hook,
            rng: &mut noise,
            target: &mut target,
            gradient: &mut gradient,
            image: &mut spare,
        };
        let report = baoab_on_metric(
            &mut position,
            &mut velocity,
            &mut geometry,
            &config,
            &mut context,
        )
        .unwrap();
        assert_eq!(report.evaluations, 1);
        assert_eq!(report.boundary, 0);
        assert!(report.potential.is_finite());
        assert!(position[0].is_finite() && velocity[0].is_finite());
    }

    #[test]
    fn the_identity_plane_matches_a_unit_diagonal() {
        let config = LangevinConfig::new(0.05, 1.5, 0.25).unwrap();
        let run = |metric: Metric| {
            let tangent = Tangent::free(2).unwrap();
            let mut scratch = [0.0; 2];
            let mut image = [0.0; 2];
            let mut spare = [0.0; 2];
            let mut geometry = LangevinGeometry {
                metric: &metric,
                constraint: None,
                tangent: &tangent,
                scratch: &mut scratch,
                image: &mut image,
            };
            let mut position = [0.3, -0.2];
            let mut velocity = [0.4, 0.1];
            let mut gradient = [0.3, -0.4];
            let mut target = FnTarget::new(2, |q: &[f64], gradient: &mut [f64]| {
                gradient[0] = q[0];
                gradient[1] = 2.0 * q[1];
                Ok(Evaluation::Energy(0.5 * q[0] * q[0] + q[1] * q[1]))
            })
            .expect("two coordinates");
            let mut noise = Quiet;
            let mut hook = ();
            let mut context = StepContext {
                hook: &mut hook,
                rng: &mut noise,
                target: &mut target,
                gradient: &mut gradient,
                image: &mut spare,
            };
            baoab_on_metric(
                &mut position,
                &mut velocity,
                &mut geometry,
                &config,
                &mut context,
            )
            .unwrap();
            (position, velocity)
        };
        let fast = run(Metric::identity(2).unwrap());
        let slow = run(Metric::diagonal(&[1.0, 1.0]).unwrap());
        assert!(!Metric::diagonal(&[1.0, 1.0]).unwrap().is_identity());
        for coordinate in 0..2 {
            assert!((fast.0[coordinate] - slow.0[coordinate]).abs() < 1e-12);
            assert!((fast.1[coordinate] - slow.1[coordinate]).abs() < 1e-12);
        }
    }

    #[test]
    fn an_oblique_wall_mirrors_position_under_a_metric() {
        let metric = Metric::diagonal(&[2.0, 0.5]).unwrap();
        let constraint = Constraint::axis(2, 0, 0.0).unwrap();
        let tangent = constraint.bind(&metric).unwrap();
        let mut position = [0.1, 0.5];
        let mut velocity = [0.3, 0.8];
        let mut scratch = [0.0; 2];
        let mut image = [0.0; 2];
        specular(Specular {
            metric: &metric,
            tangent: Some(&tangent),
            position: Some(&mut position),
            velocity: &mut velocity,
            normal: &[1.0, 1.0],
            gap: 0.4,
            scratch: &mut scratch,
            image: &mut image,
        })
        .unwrap();
        assert!((position[0] - 0.1).abs() < 1e-12);
        assert!((position[1] + 0.3).abs() < 1e-12);
        assert!((velocity[0] - 0.3).abs() < 1e-12);
        assert!((velocity[1] + 0.8).abs() < 1e-12);
        let short = specular(Specular {
            metric: &metric,
            tangent: Some(&tangent),
            position: None,
            velocity: &mut velocity,
            normal: &[1.0],
            gap: 0.0,
            scratch: &mut scratch,
            image: &mut [],
        });
        assert_eq!(
            short,
            Err(Error::Dimension {
                expected: 2,
                got: 1
            })
        );
        let missing = specular(Specular {
            metric: &metric,
            tangent: Some(&tangent),
            position: Some(&mut position),
            velocity: &mut velocity,
            normal: &[1.0, 0.0],
            gap: 0.0,
            scratch: &mut scratch,
            image: &mut image,
        });
        assert_eq!(missing, Err(Error::NoTangent));
    }

    struct Calls {
        watches: bool,
        hits: u32,
    }

    impl DriftHook for Calls {
        fn watches(&self) -> bool {
            self.watches
        }

        fn after_drift(&mut self, _drift: Drift<'_>) -> Result<()> {
            self.hits += 1;
            Ok(())
        }
    }

    fn metric_hook_hits(watches: bool) -> u32 {
        let metric = Metric::diagonal(&[4.0]).unwrap();
        let tangent = Tangent::free(1).unwrap();
        let mut scratch = [0.0];
        let mut image = [0.0];
        let mut geometry = LangevinGeometry {
            metric: &metric,
            constraint: None,
            tangent: &tangent,
            scratch: &mut scratch,
            image: &mut image,
        };
        let config = LangevinConfig::new(0.1, 1.0, 1.0).unwrap();
        let mut position = [0.2];
        let mut velocity = [0.0];
        let mut gradient = [0.2];
        let mut target = harmonic(1.0);
        let mut noise = Quiet;
        let mut hook = Calls { watches, hits: 0 };
        let mut spare = [0.0];
        let mut context = StepContext {
            hook: &mut hook,
            rng: &mut noise,
            target: &mut target,
            gradient: &mut gradient,
            image: &mut spare,
        };
        baoab_on_metric(
            &mut position,
            &mut velocity,
            &mut geometry,
            &config,
            &mut context,
        )
        .unwrap();
        hook.hits
    }

    #[test]
    fn a_metric_step_skips_a_hook_that_does_not_watch() {
        assert_eq!(metric_hook_hits(false), 0);
        assert_eq!(metric_hook_hits(true), 2);
    }

    fn plane() -> (Metric, Constraint, LangevinConfig) {
        (
            Metric::diagonal(&[2.0, 0.5]).unwrap(),
            Constraint::axis(2, 0, 0.0).unwrap(),
            LangevinConfig::new(0.08, 1.0, 0.3).unwrap(),
        )
    }

    fn harmonic_plane() -> FnTarget<impl FnMut(&[f64], &mut [f64]) -> Result<Evaluation>> {
        FnTarget::new(2, |q: &[f64], gradient: &mut [f64]| {
            gradient[0] = q[0];
            gradient[1] = 0.5 * q[1];
            Ok(Evaluation::Energy(0.5 * q[0] * q[0] + 0.25 * q[1] * q[1]))
        })
        .expect("two coordinates")
    }

    fn walk_free(steps: usize) -> ([f64; 2], [f64; 2], [f64; 2]) {
        let (metric, constraint, config) = plane();
        let tangent = constraint.bind(&metric).unwrap();
        let mut position = [0.0, 0.4];
        let mut velocity = [0.1, -0.2];
        let mut gradient = [0.0; 2];
        let mut scratch = [0.0; 2];
        let mut image = [0.0; 2];
        let mut spare = [0.0; 2];
        let mut target = harmonic_plane();
        target.evaluate(&position, &mut gradient).unwrap();
        let mut rng = StdRng::seed_from_u64(11);
        let mut hook = ();
        for _ in 0..steps {
            let mut geometry = LangevinGeometry {
                metric: &metric,
                constraint: Some(&constraint),
                tangent: &tangent,
                scratch: &mut scratch,
                image: &mut image,
            };
            let mut context = StepContext {
                hook: &mut hook,
                rng: &mut rng,
                target: &mut target,
                gradient: &mut gradient,
                image: &mut spare,
            };
            baoab_on_metric(
                &mut position,
                &mut velocity,
                &mut geometry,
                &config,
                &mut context,
            )
            .unwrap();
        }
        (position, velocity, gradient)
    }

    fn walk_owned(steps: usize) -> ([f64; 2], [f64; 2], [f64; 2]) {
        let (metric, constraint, config) = plane();
        let mut run = MetricRun::new(metric, Some(constraint)).unwrap();
        let mut position = [0.0, 0.4];
        let mut velocity = [0.1, -0.2];
        let mut gradient = [0.0; 2];
        let mut spare = [0.0; 2];
        let mut target = harmonic_plane();
        target.evaluate(&position, &mut gradient).unwrap();
        let mut rng = StdRng::seed_from_u64(11);
        let mut hook = ();
        for _ in 0..steps {
            let mut context = StepContext {
                hook: &mut hook,
                rng: &mut rng,
                target: &mut target,
                gradient: &mut gradient,
                image: &mut spare,
            };
            run.step(&mut position, &mut velocity, &config, &mut context)
                .unwrap();
        }
        (position, velocity, gradient)
    }

    #[test]
    fn an_owned_metric_step_matches_the_free_function() {
        let free = walk_free(6);
        let owned = walk_owned(6);
        assert!(same_bits(&free.0, &owned.0), "{:?} {:?}", free.0, owned.0);
        assert!(same_bits(&free.1, &owned.1), "{:?} {:?}", free.1, owned.1);
        assert!(same_bits(&free.2, &owned.2), "{:?} {:?}", free.2, owned.2);
    }

    fn same_bits(left: &[f64], right: &[f64]) -> bool {
        left.len() == right.len()
            && left
                .iter()
                .zip(right)
                .all(|(left, right)| left.to_bits() == right.to_bits())
    }

    fn coupled_target() -> FnTarget<impl FnMut(&[f64], &mut [f64]) -> Result<Evaluation>> {
        FnTarget::new(3, |q: &[f64], gradient: &mut [f64]| {
            gradient[0] = q[0];
            gradient[1] = 0.5 * q[1];
            gradient[2] = 0.25 * q[2];
            Ok(Evaluation::Energy(
                0.5 * q[0] * q[0] + 0.25 * q[1] * q[1] + 0.125 * q[2] * q[2],
            ))
        })
        .expect("three coordinates")
    }

    #[test]
    fn a_coupled_frame_stays_on_both_planes_and_matches_bit_for_bit() {
        let s = 0.5_f64.sqrt();
        let directions = [s, s, 0.0, -s, s, 0.0];
        let metric = Metric::diagonal(&[1.0, 2.0, 1.0]).unwrap();
        let constraint = Constraint::new(3, &directions, &[0.0, 0.0]).unwrap();
        let config = LangevinConfig::new(0.05, 1.0, 0.4).unwrap();
        let tangent = constraint.bind(&metric).unwrap();
        let mut free_q = [0.4, -0.2, 0.7];
        let mut free_v = [0.3, 0.1, -0.2];
        tangent.project(&mut free_v).unwrap();
        let mut owned_q = free_q;
        let mut owned_v = free_v;
        let mut free_g = [0.0; 3];
        let mut free_target = coupled_target();
        let mut owned_target = coupled_target();
        free_target.evaluate(&free_q, &mut free_g).unwrap();
        let mut owned_g = free_g;
        let mut free_rng = StdRng::seed_from_u64(19);
        let mut owned_rng = free_rng.clone();
        let mut free_hook = ();
        let mut owned_hook = ();
        let mut run = MetricRun::new(metric.clone(), Some(constraint.clone())).unwrap();
        for _ in 0..5 {
            let mut scratch = [0.0; 3];
            let mut image = [0.0; 3];
            let mut spare = [0.0; 3];
            let mut geometry = LangevinGeometry {
                metric: &metric,
                constraint: Some(&constraint),
                tangent: &tangent,
                scratch: &mut scratch,
                image: &mut image,
            };
            let mut context = StepContext {
                hook: &mut free_hook,
                rng: &mut free_rng,
                target: &mut free_target,
                gradient: &mut free_g,
                image: &mut spare,
            };
            baoab_on_metric(
                &mut free_q,
                &mut free_v,
                &mut geometry,
                &config,
                &mut context,
            )
            .unwrap();
            let mut spare = [0.0; 3];
            let mut context = StepContext {
                hook: &mut owned_hook,
                rng: &mut owned_rng,
                target: &mut owned_target,
                gradient: &mut owned_g,
                image: &mut spare,
            };
            run.step(&mut owned_q, &mut owned_v, &config, &mut context)
                .unwrap();
            assert!(same_bits(&free_q, &owned_q), "{free_q:?} {owned_q:?}");
            assert!(same_bits(&free_v, &owned_v), "{free_v:?} {owned_v:?}");
            let first = s * owned_q[0] + s * owned_q[1];
            let second = -s * owned_q[0] + s * owned_q[1];
            assert!(
                first.abs() < 1e-9 && second.abs() < 1e-9,
                "planes {first} {second} at {owned_q:?}"
            );
        }

        let mut run = MetricRun::new(metric, Some(constraint)).unwrap();
        let mut position = [0.4, -0.2, 0.7];
        let mut velocity = [0.3, 0.1, -0.2];
        let mut gradient = [0.2, -0.1, 0.05];
        let mut rng = StdRng::seed_from_u64(3);
        let mut hook = ();
        let mut target = coupled_target();
        let first = crate::metric::count_products(|| {
            let mut spare = [0.0; 3];
            let mut context = StepContext {
                hook: &mut hook,
                rng: &mut rng,
                target: &mut target,
                gradient: &mut gradient,
                image: &mut spare,
            };
            run.step(&mut position, &mut velocity, &config, &mut context)
                .unwrap();
        });
        let second = crate::metric::count_products(|| {
            let mut spare = [0.0; 3];
            let mut context = StepContext {
                hook: &mut hook,
                rng: &mut rng,
                target: &mut target,
                gradient: &mut gradient,
                image: &mut spare,
            };
            run.step(&mut position, &mut velocity, &config, &mut context)
                .unwrap();
        });
        assert_eq!(first, 4, "the Gram matrix is built before the step");
        assert_eq!(second, 3);
    }

    #[test]
    fn a_rank_one_step_reuses_the_closing_kick() {
        let (metric, constraint, config) = plane();
        let tangent = constraint.bind(&metric).unwrap();
        let mut position = [0.0, 0.4];
        let mut velocity = [0.1, -0.2];
        let mut gradient = [0.0; 2];
        let mut scratch = [0.0; 2];
        let mut image = [0.0; 2];
        let mut spare = [0.0; 2];
        let mut target = harmonic_plane();
        target.evaluate(&position, &mut gradient).unwrap();
        let mut rng = StdRng::seed_from_u64(11);
        let mut hook = ();
        let spent = crate::metric::count_products(|| {
            let mut geometry = LangevinGeometry {
                metric: &metric,
                constraint: Some(&constraint),
                tangent: &tangent,
                scratch: &mut scratch,
                image: &mut image,
            };
            let mut context = StepContext {
                hook: &mut hook,
                rng: &mut rng,
                target: &mut target,
                gradient: &mut gradient,
                image: &mut spare,
            };
            baoab_on_metric(
                &mut position,
                &mut velocity,
                &mut geometry,
                &config,
                &mut context,
            )
            .unwrap();
        });
        assert_eq!(spent, 8);

        let mut run = MetricRun::new(metric, Some(constraint)).unwrap();
        let mut position = [0.0, 0.4];
        let mut velocity = [0.1, -0.2];
        let mut gradient = [0.0; 2];
        let mut spare = [0.0; 2];
        let mut target = harmonic_plane();
        target.evaluate(&position, &mut gradient).unwrap();
        let mut rng = StdRng::seed_from_u64(11);
        let mut hook = ();
        let first = crate::metric::count_products(|| {
            let mut context = StepContext {
                hook: &mut hook,
                rng: &mut rng,
                target: &mut target,
                gradient: &mut gradient,
                image: &mut spare,
            };
            run.step(&mut position, &mut velocity, &config, &mut context)
                .unwrap();
        });
        let second = crate::metric::count_products(|| {
            let mut context = StepContext {
                hook: &mut hook,
                rng: &mut rng,
                target: &mut target,
                gradient: &mut gradient,
                image: &mut spare,
            };
            run.step(&mut position, &mut velocity, &config, &mut context)
                .unwrap();
        });
        assert_eq!(first, 4);
        assert_eq!(second, 3);
    }

    fn twin_runs() -> (MetricRun, MetricRun, LangevinConfig) {
        let (metric, constraint, config) = plane();
        let clean = MetricRun::new(metric.clone(), Some(constraint.clone())).unwrap();
        let dirty = MetricRun::new(metric, Some(constraint)).unwrap();
        (clean, dirty, config)
    }

    fn one_step(
        run: &mut MetricRun,
        position: &mut [f64; 2],
        velocity: &mut [f64; 2],
        gradient: &mut [f64; 2],
        config: &LangevinConfig,
        rng: &mut StdRng,
    ) {
        let mut target = harmonic_plane();
        let mut hook = ();
        let mut spare = [0.0; 2];
        let mut context = StepContext {
            hook: &mut hook,
            rng,
            target: &mut target,
            gradient,
            image: &mut spare,
        };
        run.step(position, velocity, config, &mut context).unwrap();
    }

    #[test]
    fn a_changed_gradient_metric_or_constraint_drops_the_kick() {
        let (mut clean, mut dirty, config) = twin_runs();
        let mut q0 = [0.0, 0.4];
        let mut v0 = [0.1, -0.2];
        let mut g0 = [0.0, 0.2];
        let mut q1 = q0;
        let mut v1 = v0;
        let mut g1 = g0;
        let mut rng_a = StdRng::seed_from_u64(4);
        let mut rng_b = rng_a.clone();
        one_step(&mut clean, &mut q0, &mut v0, &mut g0, &config, &mut rng_a);
        one_step(&mut dirty, &mut q1, &mut v1, &mut g1, &config, &mut rng_b);
        dirty.corrupt_drive();
        one_step(&mut clean, &mut q0, &mut v0, &mut g0, &config, &mut rng_a);
        one_step(&mut dirty, &mut q1, &mut v1, &mut g1, &config, &mut rng_b);
        assert_ne!(q0, q1, "a live kick cache ignored the corrupted drive");

        let (mut clean, mut dirty, config) = twin_runs();
        let mut q0 = [0.0, 0.4];
        let mut v0 = [0.1, -0.2];
        let mut g0 = [0.0, 0.2];
        let mut q1 = q0;
        let mut v1 = v0;
        let mut g1 = g0;
        let mut rng_a = StdRng::seed_from_u64(4);
        let mut rng_b = rng_a.clone();
        one_step(&mut clean, &mut q0, &mut v0, &mut g0, &config, &mut rng_a);
        one_step(&mut dirty, &mut q1, &mut v1, &mut g1, &config, &mut rng_b);
        g0[1] += 1.0;
        g1[1] += 1.0;
        dirty.corrupt_drive();
        one_step(&mut clean, &mut q0, &mut v0, &mut g0, &config, &mut rng_a);
        one_step(&mut dirty, &mut q1, &mut v1, &mut g1, &config, &mut rng_b);
        assert_eq!(q0, q1);
        assert_eq!(v0, v1);

        let (mut clean, mut dirty, config) = twin_runs();
        let mut q0 = [0.0, 0.4];
        let mut v0 = [0.1, -0.2];
        let mut g0 = [0.0, 0.2];
        let mut q1 = q0;
        let mut v1 = v0;
        let mut g1 = g0;
        let mut rng_a = StdRng::seed_from_u64(4);
        let mut rng_b = rng_a.clone();
        one_step(&mut clean, &mut q0, &mut v0, &mut g0, &config, &mut rng_a);
        one_step(&mut dirty, &mut q1, &mut v1, &mut g1, &config, &mut rng_b);
        let next = Metric::diagonal(&[3.0, 1.0]).unwrap();
        clean.set_metric(next.clone()).unwrap();
        dirty.set_metric(next).unwrap();
        dirty.corrupt_drive();
        one_step(&mut clean, &mut q0, &mut v0, &mut g0, &config, &mut rng_a);
        one_step(&mut dirty, &mut q1, &mut v1, &mut g1, &config, &mut rng_b);
        assert_eq!(q0, q1);
        assert_eq!(v0, v1);

        let (mut clean, mut dirty, config) = twin_runs();
        let mut q0 = [0.0, 0.4];
        let mut v0 = [0.1, -0.2];
        let mut g0 = [0.0, 0.2];
        let mut q1 = q0;
        let mut v1 = v0;
        let mut g1 = g0;
        let mut rng_a = StdRng::seed_from_u64(4);
        let mut rng_b = rng_a.clone();
        one_step(&mut clean, &mut q0, &mut v0, &mut g0, &config, &mut rng_a);
        one_step(&mut dirty, &mut q1, &mut v1, &mut g1, &config, &mut rng_b);
        let next = Constraint::axis(2, 1, 0.0).unwrap();
        clean.set_constraint(Some(next.clone())).unwrap();
        dirty.set_constraint(Some(next)).unwrap();
        dirty.corrupt_drive();
        one_step(&mut clean, &mut q0, &mut v0, &mut g0, &config, &mut rng_a);
        one_step(&mut dirty, &mut q1, &mut v1, &mut g1, &config, &mut rng_b);
        assert_eq!(q0, q1);
        assert_eq!(v0, v1);
    }

    struct Bounce {
        hits: u32,
    }

    impl DriftHook for Bounce {
        fn after_drift(&mut self, drift: Drift<'_>) -> Result<()> {
            self.hits += 1;
            let metric = drift.metric.expect("the metric step has a factor");
            let tangent = drift.tangent.expect("the metric step has a tangent");
            assert_eq!(
                drift.constraint.map(Constraint::dim),
                Some(drift.position.len())
            );
            let mut scratch = [0.0; 2];
            let mut image = [0.0; 2];
            let wall = 0.15;
            if drift.position[0] > wall {
                let gap = drift.position[0] - wall;
                specular(Specular {
                    metric,
                    tangent: Some(tangent),
                    position: Some(drift.position),
                    velocity: drift.velocity,
                    normal: &[1.0, 0.0],
                    gap,
                    scratch: &mut scratch,
                    image: &mut image,
                })?;
            }
            Ok(())
        }
    }

    #[test]
    fn a_hook_reflects_with_the_step_metric_and_tangent() {
        let metric = Metric::diagonal(&[2.0, 0.5]).unwrap();
        let constraint = Constraint::axis(2, 1, 0.0).unwrap();
        let mut run = MetricRun::new(metric, Some(constraint)).unwrap();
        assert_eq!(run.tangent().dim(), 2);
        let config = LangevinConfig::new(0.2, 0.0, 1.0).unwrap();
        let mut position = [0.0, 0.0];
        let mut velocity = [1.0, 0.0];
        let mut gradient = [0.0; 2];
        let mut spare = [0.0; 2];
        let mut target = FnTarget::new(2, |q: &[f64], gradient: &mut [f64]| {
            gradient[0] = 0.0;
            gradient[1] = q[1];
            Ok(Evaluation::Energy(0.5 * q[1] * q[1]))
        })
        .unwrap();
        target.evaluate(&position, &mut gradient).unwrap();
        let mut rng = StdRng::seed_from_u64(2);
        let mut hook = Bounce { hits: 0 };
        let mut context = StepContext {
            hook: &mut hook,
            rng: &mut rng,
            target: &mut target,
            gradient: &mut gradient,
            image: &mut spare,
        };
        run.step(&mut position, &mut velocity, &config, &mut context)
            .unwrap();
        assert_eq!(hook.hits, 2);
        assert!(position[0] <= 0.15 + 1.0e-12);
        assert!(position.iter().all(|value| value.is_finite()));
        assert!(velocity.iter().all(|value| value.is_finite()));
    }

    fn full_metric(dim: usize) -> Metric {
        let mut modes = vec![0.0; dim * dim];
        let mut scales = vec![1.0; dim];
        for index in 0..dim {
            modes[index * dim + index] = 1.0;
            scales[index] = 1.0 + 0.01 * index as f64;
        }
        Metric::from_modes(dim, &modes, &scales).unwrap()
    }

    fn time_rank_one(dim: usize, owned: bool) -> u128 {
        let metric = full_metric(dim);
        let mut direction = vec![0.0; dim];
        direction[0] = 1.0;
        let constraint = Constraint::new(dim, &direction, &[0.0]).unwrap();
        let config = LangevinConfig::new(0.05, 1.0, 1.0).unwrap();
        let mut position = vec![0.1; dim];
        let mut velocity = vec![0.0; dim];
        let mut gradient = vec![0.1; dim];
        let mut rng = StdRng::seed_from_u64(19);
        let mut target = FnTarget::new(dim, |q: &[f64], gradient: &mut [f64]| {
            gradient.copy_from_slice(q);
            let mut energy = 0.0;
            for value in q {
                energy += 0.5 * value * value;
            }
            Ok(Evaluation::Energy(energy))
        })
        .unwrap();
        let mut hook = ();
        let started = std::time::Instant::now();
        if owned {
            let mut run = MetricRun::new(metric, Some(constraint)).unwrap();
            let mut spare = vec![0.0; dim];
            for _ in 0..40 {
                let mut context = StepContext {
                    hook: &mut hook,
                    rng: &mut rng,
                    target: &mut target,
                    gradient: &mut gradient,
                    image: &mut spare,
                };
                run.step(&mut position, &mut velocity, &config, &mut context)
                    .unwrap();
            }
        } else {
            let tangent = constraint.bind(&metric).unwrap();
            let mut scratch = vec![0.0; dim];
            let mut image = vec![0.0; dim];
            let mut spare = vec![0.0; dim];
            for _ in 0..40 {
                let mut geometry = LangevinGeometry {
                    metric: &metric,
                    constraint: Some(&constraint),
                    tangent: &tangent,
                    scratch: &mut scratch,
                    image: &mut image,
                };
                let mut context = StepContext {
                    hook: &mut hook,
                    rng: &mut rng,
                    target: &mut target,
                    gradient: &mut gradient,
                    image: &mut spare,
                };
                baoab_on_metric(
                    &mut position,
                    &mut velocity,
                    &mut geometry,
                    &config,
                    &mut context,
                )
                .unwrap();
            }
        }
        started.elapsed().as_nanos()
    }

    #[test]
    #[ignore = "release timing of the rank-one metric step"]
    fn metric_step_cache_timing() {
        for dim in [48usize, 96] {
            for repeat in 0..6 {
                let cached = time_rank_one(dim, true);
                let plain = time_rank_one(dim, false);
                println!("repeat {repeat} dim {dim} cached_ns {cached} plain_ns {plain}");
            }
        }
    }
}
