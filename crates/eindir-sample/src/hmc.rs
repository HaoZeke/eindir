//! Fixed-length HMC and generalized HMC on the whitened velocity.
//!
//! A transition draws or refreshes `v ~ N(0, kT I)`, integrates
//! `dq/dt = L dK/dv` and `dv/dt = -L^T grad U`, and accepts with
//! `min(1, exp(-(H_new - H_old) / kT))`. Generalized HMC keeps `v` between
//! transitions, refreshes a fraction of its variance, and reverses it when
//! the proposal is rejected (Horowitz, Phys. Lett. B 268, 1991).
//!
//! Jitter draws the step count uniformly from `1..=steps` so a fixed period
//! of the integrator does not lock the chain (Neal, Handbook of Markov Chain
//! Monte Carlo, 2011, section 5.2).

use rand::Rng;

use crate::constraint::{Constraint, Tangent};
use crate::error::{Error, all_finite, len_eq};
use crate::integrator::{Geometry, Integrator, Phase, Scratch, StepResult, StepSpec, integrate};
use crate::metric::Metric;
use crate::metropolis::{
    EnergyCap, accept, acceptance_statistic, check_temperature, log_acceptance,
};
use crate::momentum::{Draw, kinetic, refresh, refresh_from_friction, sample_into};
use crate::nuts::Arena;
use crate::target::{Evaluation, Target};

/// Smallest step the initial-step search will return.
///
/// Hoffman and Gelman, algorithm 4, doubles or halves until the acceptance
/// crosses one half. The search stops when the step leaves the range a
/// unit-scale target can use.
pub(crate) const STEP_SEARCH_LO: f64 = 1.0e-12;

fn check_search_interval(start: f64, lower: f64, upper: f64) -> Result<(), Error> {
    if !(start.is_finite() && start > 0.0) {
        return Err(Error::Invalid(
            "the step search must start from a finite positive step",
        ));
    }
    if !(lower.is_finite() && upper.is_finite() && lower > 0.0 && upper >= lower) {
        return Err(Error::Invalid(
            "the step search bounds must be finite, positive, and ordered",
        ));
    }
    if start < lower || start > upper {
        return Err(Error::Invalid(
            "the step search must start inside its bounds",
        ));
    }
    Ok(())
}

/// Largest step the initial-step search will return.
pub(crate) const STEP_SEARCH_HI: f64 = 1.0e6;

/// Doublings the initial-step search will try.
const STEP_SEARCH_ITERS: u32 = 40;

/// One transition's report.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Drawing {
    /// The proposal was kept.
    pub accepted: bool,
    /// `min(1, exp(-(H_new - H_old) / kT))`, or the mean of that over NUTS leaves.
    pub accept_stat: f64,
    /// `(H_new - H_old) / kT`. Zero when the proposal had no finite energy.
    pub energy_error: f64,
    /// A non-finite energy or gradient, or an energy error past the configured [`EnergyCap`].
    pub divergence: bool,
    /// The proposal left the support.
    pub boundary: bool,
    /// Gradient evaluations this transition spent.
    pub evaluations: u32,
    /// NUTS doublings built. Zero for HMC and generalized HMC.
    pub depth: u32,
    /// NUTS leapfrog attempts.
    ///
    /// Equal to [`evaluations`](Self::evaluations) when every attempt evaluates
    /// the target. A point [`crate::Target::admit`] refuses costs no gradient.
    pub leaves: u32,
    /// The NUTS depth cap stopped the trajectory.
    pub capped: bool,
    /// The target reported [`Evaluation::Exhausted`] and the chain was restored.
    pub exhausted: bool,
    /// Position of the last divergent leaf. Empty when [`divergence`](Self::divergence) is false.
    pub divergent_point: Vec<f64>,
}

/// Fixed-length HMC.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct HmcConfig {
    step: f64,
    steps: usize,
    jitter: bool,
    integrator: Integrator,
    draw: Draw,
    energy: EnergyCap,
}

impl HmcConfig {
    /// `steps` leapfrog steps of size `step`, with Gaussian momentum.
    ///
    /// `step` is the initial guess. Warmup replaces it.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `step` is not positive or `steps` is zero.
    pub fn new(step: f64, steps: usize) -> Result<Self, Error> {
        if !(step.is_finite() && step > 0.0) {
            return Err(Error::Invalid("the HMC step must be finite and positive"));
        }
        if steps == 0 {
            return Err(Error::Invalid("HMC needs at least one step"));
        }
        Ok(Self {
            step,
            steps,
            jitter: false,
            integrator: Integrator::Leapfrog,
            draw: Draw::Gaussian,
            energy: EnergyCap::stan(),
        })
    }

    /// Draw the step count uniformly from `1..=steps` on each transition.
    #[must_use]
    pub fn with_jitter(mut self, jitter: bool) -> Self {
        self.jitter = jitter;
        self
    }

    /// Leapfrog, or Omelyan with its coefficient.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when an Omelyan coefficient is not finite.
    pub fn with_integrator(mut self, integrator: Integrator) -> Result<Self, Error> {
        if !integrator.omelyan_lambda().is_finite() {
            return Err(Error::Invalid("the Omelyan coefficient must be finite"));
        }
        self.integrator = integrator;
        Ok(self)
    }

    /// Divergence cap. [`EnergyCap::stan`] is the default.
    pub fn with_energy_cap(mut self, cap: EnergyCap) -> Self {
        self.energy = cap;
        self
    }

    /// Gaussian or q-Gaussian momentum.
    #[must_use]
    pub fn with_draw(mut self, draw: Draw) -> Self {
        self.draw = draw;
        self
    }

    /// Configured divergence cap.
    #[must_use]
    pub fn energy_cap(&self) -> EnergyCap {
        self.energy
    }

    /// Configured step, before adaptation.
    #[must_use]
    pub fn step(&self) -> f64 {
        self.step
    }

    /// Maximum number of integrator steps.
    #[must_use]
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Replace the maximum number of integrator steps.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `steps` is zero.
    pub fn with_steps(mut self, steps: usize) -> Result<Self, Error> {
        if steps == 0 {
            return Err(Error::Invalid("HMC needs at least one step"));
        }
        self.steps = steps;
        Ok(self)
    }

    /// Whether the step count is random.
    #[must_use]
    pub fn jitter(&self) -> bool {
        self.jitter
    }

    /// Integrator.
    #[must_use]
    pub fn integrator(&self) -> Integrator {
        self.integrator
    }

    /// Momentum distribution.
    #[must_use]
    pub fn draw(&self) -> Draw {
        self.draw
    }
}

/// Generalized HMC: partial refresh, one or more steps, reverse on rejection.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GhmcConfig {
    step: f64,
    steps: usize,
    /// Fraction of kinetic variance replaced before the trajectory.
    refresh: f64,
    /// Langevin friction. When set, the refresh is `1 - exp(-2 gamma h)` at the step in use.
    friction: Option<f64>,
    integrator: Integrator,
    energy: EnergyCap,
}

impl GhmcConfig {
    /// `refresh` is the fraction of variance replaced, in `[0, 1]`.
    ///
    /// `1` is ordinary HMC. `0` does not refresh.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `step` is not positive, `steps` is zero, or
    /// `refresh` is outside `[0, 1]`.
    pub fn new(step: f64, steps: usize, refresh_fraction: f64) -> Result<Self, Error> {
        if !(step.is_finite() && step > 0.0) {
            return Err(Error::Invalid("the GHMC step must be finite and positive"));
        }
        if steps == 0 {
            return Err(Error::Invalid("GHMC needs at least one step"));
        }
        if !(refresh_fraction.is_finite() && (0.0..=1.0).contains(&refresh_fraction)) {
            return Err(Error::Invalid("GHMC refresh must lie in [0, 1]"));
        }
        Ok(Self {
            step,
            steps,
            refresh: refresh_fraction,
            friction: None,
            integrator: Integrator::Leapfrog,
            energy: EnergyCap::stan(),
        })
    }

    /// Remember a friction and set the refresh from the configured step.
    ///
    /// Later transitions recompute `1 - exp(-2 gamma h)` from the step they
    /// actually take, so a shorter step replaces less velocity.
    /// `gamma = 2` replaces half the variance at `h = ln(2) / 4`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `friction` is negative or not finite.
    pub fn with_friction(mut self, friction: f64) -> Result<Self, Error> {
        if !(friction.is_finite() && friction >= 0.0) {
            return Err(Error::Invalid("GHMC friction must be non-negative"));
        }
        self.friction = Some(friction);
        self.refresh = refresh_from_friction(friction, self.step)?;
        Ok(self)
    }

    /// Replace the whole velocity on this one configuration.
    ///
    /// A stored friction is cleared, so a later [`Self::at_step`] does not
    /// put the partial refresh back.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `refresh` is outside `[0, 1]`.
    pub fn with_refresh(&self, refresh: f64) -> Result<Self, Error> {
        if !(refresh.is_finite() && (0.0..=1.0).contains(&refresh)) {
            return Err(Error::Invalid("GHMC refresh must lie in [0, 1]"));
        }
        let mut next = self.clone();
        next.refresh = refresh;
        next.friction = None;
        Ok(next)
    }

    /// The same configuration at a different step.
    ///
    /// A stored friction updates the refresh. A fixed refresh is left as it is.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `step` is not finite and positive.
    pub fn at_step(&self, step: f64) -> Result<Self, Error> {
        if !(step.is_finite() && step > 0.0) {
            return Err(Error::Invalid("the GHMC step must be finite and positive"));
        }
        let mut next = self.clone();
        next.step = step;
        if let Some(friction) = self.friction {
            next.refresh = refresh_from_friction(friction, step)?;
        }
        Ok(next)
    }

    /// Refresh from a Langevin friction, `1 - exp(-2 gamma step)`.
    ///
    /// This is the exact variance the plane sampler's GHMC replaces.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when the friction or the step is not usable.
    pub fn from_friction(step: f64, steps: usize, friction: f64) -> Result<Self, Error> {
        Self::new(step, steps, 1.0)?.with_friction(friction)
    }

    /// Leapfrog, or Omelyan with its coefficient.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when an Omelyan coefficient is not finite.
    pub fn with_integrator(mut self, integrator: Integrator) -> Result<Self, Error> {
        if !integrator.omelyan_lambda().is_finite() {
            return Err(Error::Invalid("the Omelyan coefficient must be finite"));
        }
        self.integrator = integrator;
        Ok(self)
    }

    /// Divergence cap. [`EnergyCap::stan`] is the default.
    pub fn with_energy_cap(mut self, cap: EnergyCap) -> Self {
        self.energy = cap;
        self
    }

    /// Configured divergence cap.
    #[must_use]
    pub fn energy_cap(&self) -> EnergyCap {
        self.energy
    }

    /// Configured step, before adaptation.
    #[must_use]
    pub fn step(&self) -> f64 {
        self.step
    }

    /// Integrator steps per transition.
    #[must_use]
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Replace the number of integrator steps.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `steps` is zero.
    pub fn with_steps(mut self, steps: usize) -> Result<Self, Error> {
        if steps == 0 {
            return Err(Error::Invalid("GHMC needs at least one step"));
        }
        self.steps = steps;
        Ok(self)
    }

    /// Fraction of variance replaced at the configured step.
    #[must_use]
    pub fn refresh(&self) -> f64 {
        self.refresh
    }

    /// Friction that retargets the refresh when the step changes.
    #[must_use]
    pub fn friction(&self) -> Option<f64> {
        self.friction
    }

    /// Replace the whole velocity on this transition.
    ///
    /// A stored friction would otherwise rebuild a partial refresh from the
    /// step. Clearing it leaves a fresh standard normal draw.
    #[must_use]
    pub fn full_refresh(mut self) -> Self {
        self.friction = None;
        self.refresh = 1.0;
        self
    }

    /// Integrator.
    #[must_use]
    pub fn integrator(&self) -> Integrator {
        self.integrator
    }
}

/// NUTS on the whitened velocity.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct NutsConfig {
    step: f64,
    max_depth: u32,
    draw: Draw,
    energy: EnergyCap,
}

impl NutsConfig {
    /// Multinomial NUTS with at most `max_depth` doublings.
    ///
    /// Stan's default depth is [`DEFAULT_TREE_DEPTH`]. [`MAX_TREE_DEPTH`] is
    /// Stan's practical bound. A larger depth is accepted. The trajectory
    /// doubles until [`DEPTH_GROWTH_BOUND`] and then reports `capped`.
    /// A depth of zero keeps the initial point and does not integrate.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when the step is not positive or the leaf index
    /// does not fit in `usize`.
    pub fn new(step: f64, max_depth: u32) -> Result<Self, Error> {
        if !(step.is_finite() && step > 0.0) {
            return Err(Error::Invalid("the NUTS step must be finite and positive"));
        }
        if max_depth > 0 && 1usize.checked_shl(max_depth).is_none() {
            return Err(Error::Invalid("the NUTS leaf store does not fit"));
        }
        Ok(Self {
            step,
            max_depth,
            draw: Draw::Gaussian,
            energy: EnergyCap::stan(),
        })
    }

    /// Divergence cap. [`EnergyCap::stan`] is the default.
    pub fn with_energy_cap(mut self, cap: EnergyCap) -> Self {
        self.energy = cap;
        self
    }

    /// Configured divergence cap.
    #[must_use]
    pub fn energy_cap(&self) -> EnergyCap {
        self.energy
    }

    /// Gaussian or q-Gaussian momentum. The U-turn uses `v`, which stays
    /// parallel to `dK/dv` for both.
    #[must_use]
    pub fn with_draw(mut self, draw: Draw) -> Self {
        self.draw = draw;
        self
    }

    /// Configured step, before adaptation.
    #[must_use]
    pub fn step(&self) -> f64 {
        self.step
    }

    /// Depth cap.
    #[must_use]
    pub fn max_depth(&self) -> u32 {
        self.max_depth
    }

    /// Momentum distribution.
    #[must_use]
    pub fn draw(&self) -> Draw {
        self.draw
    }
}

/// Stan's default maximum NUTS depth.
pub const DEFAULT_TREE_DEPTH: u32 = 10;

/// Largest depth Stan treats as practical. A caller may request more.
pub const MAX_TREE_DEPTH: u32 = 12;

/// Deepest doubling the leaf store grows for.
///
/// A configured depth above this still runs. The extra doublings are not
/// built, and the drawing reports `capped`.
pub const DEPTH_GROWTH_BOUND: u32 = 20;

/// Which kernel a transition runs.
#[derive(Clone, Debug)]
pub enum Kernel {
    /// Fixed-length or jittered HMC.
    Hmc(HmcConfig),
    /// Generalized HMC.
    Ghmc(GhmcConfig),
    /// The no-U-turn sampler.
    Nuts(NutsConfig),
}

impl Kernel {
    /// Configured step, before adaptation.
    #[must_use]
    pub fn step(&self) -> f64 {
        match self {
            Self::Hmc(config) => config.step(),
            Self::Ghmc(config) => config.step(),
            Self::Nuts(config) => config.step(),
        }
    }

    /// This kernel with a fixed leapfrog count.
    ///
    /// The no-U-turn sampler keeps its depth, because the tree chooses the
    /// length. Jitter, when it is on, still draws from `1..=steps`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `steps` is zero.
    pub fn with_leapfrogs(self, steps: usize) -> Result<Self, Error> {
        match self {
            Self::Hmc(config) => Ok(Self::Hmc(config.with_steps(steps)?)),
            Self::Ghmc(config) => Ok(Self::Ghmc(config.with_steps(steps)?)),
            Self::Nuts(config) => Ok(Self::Nuts(config)),
        }
    }
}

/// Metric and constraints shared by one transition.
#[derive(Clone, Copy)]
pub struct Setup<'a> {
    /// Whitened factor `L`.
    pub metric: &'a Metric,
    /// Position constraint. `None` leaves `q` free.
    pub constraint: Option<&'a Constraint>,
    /// Whitened velocity constraint.
    pub tangent: &'a Tangent,
}

/// Integrator, length, kinetic energy and step for [`Chain::advance`].
#[derive(Clone, Copy, Debug)]
pub struct Trajectory {
    /// Leapfrog or the minimum-norm integrator.
    pub integrator: Integrator,
    /// Number of steps. Zero is an empty trajectory.
    pub steps: usize,
    /// Kinetic energy of the velocity already on the chain.
    pub draw: Draw,
    /// Integrator step.
    pub epsilon: f64,
    /// Divergence cap for this trajectory.
    pub energy: EnergyCap,
}

/// Position, whitened velocity and the gradient at that position.
#[derive(Clone, Debug)]
pub struct Chain {
    q: Vec<f64>,
    v: Vec<f64>,
    g: Vec<f64>,
    energy: f64,
    kt: f64,
    saved_q: Vec<f64>,
    saved_v: Vec<f64>,
    saved_g: Vec<f64>,
    saved_energy: f64,
    refreshed: Vec<f64>,
    divergent: Vec<f64>,
    diverged: bool,
    force_ready: bool,
    scratch: Scratch,
    arena: Arena,
}

impl Chain {
    /// Start at `q`. The velocity is a fresh Gaussian draw.
    ///
    /// The initial evaluation is the caller's to count. A start outside the
    /// support is [`Error::StartOutside`], not a rejected proposal.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`], [`Error::StartOutside`], [`Error::NonFinite`],
    /// or whatever the target returns.
    pub fn from_target<T, R>(target: &mut T, q: &[f64], kt: f64, rng: &mut R) -> Result<Self, Error>
    where
        T: Target + ?Sized,
        R: Rng + ?Sized,
    {
        let kt = check_temperature(kt)?;
        let dim = target.dim();
        len_eq(dim, q.len())?;
        if !all_finite(q) {
            return Err(Error::NonFinite);
        }
        let mut gradient = vec![0.0; dim];
        let energy = match target.evaluate(q, &mut gradient)? {
            Evaluation::Outside => return Err(Error::StartOutside),
            Evaluation::Exhausted => {
                return Err(Error::Exhausted);
            }
            Evaluation::Energy(value) if value.is_finite() && all_finite(&gradient) => value,
            Evaluation::Energy(_) => return Err(Error::NonFinite),
        };
        let mut velocity = vec![0.0; dim];
        sample_into(Draw::Gaussian, kt, &mut velocity, rng)?;
        Ok(Self {
            q: q.to_vec(),
            v: velocity,
            g: gradient,
            energy,
            kt,
            saved_q: vec![0.0; dim],
            saved_v: vec![0.0; dim],
            saved_g: vec![0.0; dim],
            saved_energy: energy,
            refreshed: vec![0.0; dim],
            divergent: vec![0.0; dim],
            diverged: false,
            force_ready: true,
            scratch: Scratch::new(dim),
            arena: Arena::new(dim),
        })
    }

    /// Dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.q.len()
    }

    /// Current position.
    #[must_use]
    pub fn position(&self) -> &[f64] {
        &self.q
    }

    /// Current whitened velocity.
    #[must_use]
    pub fn velocity(&self) -> &[f64] {
        &self.v
    }

    /// Gradient at [`position`](Self::position).
    #[must_use]
    pub fn gradient(&self) -> &[f64] {
        &self.g
    }

    /// A chain at a point the caller has already evaluated.
    ///
    /// Nothing is drawn and the target is not called.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] when the slices differ, [`Error::Invalid`] when
    /// the dimension is zero or `kt` is not finite and positive, and
    /// [`Error::NonFinite`] when a value is not finite.
    pub fn from_state(
        q: &[f64],
        v: &[f64],
        gradient: &[f64],
        energy: f64,
        kt: f64,
    ) -> Result<Self, Error> {
        let kt = check_temperature(kt)?;
        let dim = q.len();
        if dim == 0 {
            return Err(Error::Invalid("a chain needs a positive dimension"));
        }
        len_eq(dim, v.len())?;
        len_eq(dim, gradient.len())?;
        if !all_finite(q) || !all_finite(v) || !all_finite(gradient) || !energy.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(Self {
            q: q.to_vec(),
            v: v.to_vec(),
            g: gradient.to_vec(),
            energy,
            kt,
            saved_q: vec![0.0; dim],
            saved_v: vec![0.0; dim],
            saved_g: vec![0.0; dim],
            saved_energy: energy,
            refreshed: vec![0.0; dim],
            divergent: vec![0.0; dim],
            diverged: false,
            force_ready: true,
            scratch: Scratch::new(dim),
            arena: Arena::new(dim),
        })
    }

    /// A chain at `q` with a known energy and no gradient yet.
    ///
    /// The target is not called and nothing is drawn. The velocity is zero.
    /// The first [`Self::advance`], [`Self::hmc`], [`Self::ghmc`],
    /// [`Self::nuts`], or step search evaluates the target and replaces this
    /// stored energy with the target's value, because the kick needs the
    /// gradient. A caller who already has the gradient uses
    /// [`Self::from_state`] or [`Self::reload`] and is not evaluated.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when the dimension is zero or `kt` is not finite
    /// and positive, and [`Error::NonFinite`] when a value is not finite.
    pub fn from_energy(q: &[f64], energy: f64, kt: f64) -> Result<Self, Error> {
        let kt = check_temperature(kt)?;
        let dim = q.len();
        if dim == 0 {
            return Err(Error::Invalid("a chain needs a positive dimension"));
        }
        if !all_finite(q) || !energy.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(Self {
            q: q.to_vec(),
            v: vec![0.0; dim],
            g: vec![0.0; dim],
            energy,
            kt,
            saved_q: vec![0.0; dim],
            saved_v: vec![0.0; dim],
            saved_g: vec![0.0; dim],
            saved_energy: energy,
            refreshed: vec![0.0; dim],
            divergent: vec![0.0; dim],
            diverged: false,
            force_ready: false,
            scratch: Scratch::new(dim),
            arena: Arena::new(dim),
        })
    }

    /// Potential at [`position`](Self::position).
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.energy
    }

    /// Temperature.
    #[must_use]
    pub fn temperature(&self) -> f64 {
        self.kt
    }

    /// Last divergent position, if the previous transition diverged.
    #[must_use]
    pub fn divergent_point(&self) -> Option<&[f64]> {
        if self.diverged {
            Some(&self.divergent)
        } else {
            None
        }
    }

    /// Change `kT` and rescale `v` so `|v|^2 / (2 kT)` is unchanged.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `kt` is not finite and positive.
    pub fn set_temperature(&mut self, kt: f64) -> Result<(), Error> {
        let kt = check_temperature(kt)?;
        let scale = (kt / self.kt).sqrt();
        for slot in &mut self.v {
            *slot *= scale;
        }
        self.kt = kt;
        Ok(())
    }

    /// Put the chain at `position`.
    ///
    /// `cached` is `(energy, gradient)` when the caller already evaluated
    /// that point. The target is not called in that case. Without it, the
    /// chain evaluates once. `velocity` replaces the whitened velocity when
    /// it is present and leaves it when it is not. A dimension change
    /// allocates once and zeroes a velocity the caller did not pass.
    /// Nothing is drawn.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`], [`Error::StartOutside`], [`Error::NonFinite`],
    /// [`Error::Exhausted`], or whatever the target returns.
    pub fn reload<T: Target + ?Sized>(
        &mut self,
        target: &mut T,
        position: &[f64],
        velocity: Option<&[f64]>,
        cached: Option<(f64, &[f64])>,
    ) -> Result<(), Error> {
        let dim = target.dim();
        len_eq(dim, position.len())?;
        if let Some(speed) = velocity {
            len_eq(dim, speed.len())?;
        }
        if let Some((energy, gradient)) = cached {
            len_eq(dim, gradient.len())?;
            if !all_finite(position)
                || !all_finite(gradient)
                || !energy.is_finite()
                || velocity.is_some_and(|speed| !all_finite(speed))
            {
                return Err(Error::NonFinite);
            }
        } else if !all_finite(position) || velocity.is_some_and(|speed| !all_finite(speed)) {
            return Err(Error::NonFinite);
        }
        if self.q.len() != dim {
            self.q = vec![0.0; dim];
            self.v = vec![0.0; dim];
            self.g = vec![0.0; dim];
            self.saved_q = vec![0.0; dim];
            self.saved_v = vec![0.0; dim];
            self.saved_g = vec![0.0; dim];
            self.refreshed = vec![0.0; dim];
            self.divergent = vec![0.0; dim];
            self.scratch = Scratch::new(dim);
            self.arena = Arena::new(dim);
        }
        self.q.copy_from_slice(position);
        if let Some(speed) = velocity {
            self.v.copy_from_slice(speed);
        }
        if let Some((energy, gradient)) = cached {
            self.g.copy_from_slice(gradient);
            self.energy = energy;
        } else {
            self.energy = read_energy(target, &self.q, &mut self.g)?;
        }
        self.diverged = false;
        self.force_ready = true;
        Ok(())
    }

    fn ensure_force<T: Target + ?Sized>(&mut self, target: &mut T) -> Result<u32, Error> {
        if self.force_ready {
            return Ok(0);
        }
        self.energy = match target.evaluate(&self.q, &mut self.g)? {
            Evaluation::Outside => return Err(Error::StartOutside),
            Evaluation::Exhausted => return Err(Error::Exhausted),
            Evaluation::Energy(value) if value.is_finite() && all_finite(&self.g) => value,
            Evaluation::Energy(_) => return Err(Error::NonFinite),
        };
        self.force_ready = true;
        Ok(1)
    }

    /// Hoffman and Gelman, algorithm 4.
    ///
    /// One leapfrog step is doubled or halved until its acceptance crosses
    /// one half. An outside point or a non-finite energy shrinks the step.
    /// The chain is put back where it was. The return is `(step, evaluations)`.
    ///
    /// # Errors
    ///
    /// [`Error`] when the target stops the run.
    pub fn initial_step<T, R>(
        &mut self,
        target: &mut T,
        setup: &Setup<'_>,
        rng: &mut R,
    ) -> Result<(f64, u32), Error>
    where
        T: Target + ?Sized,
        R: Rng + ?Sized,
    {
        self.initial_step_from(target, setup, rng, 1.0, STEP_SEARCH_LO, STEP_SEARCH_HI)
    }

    /// Hoffman and Gelman, algorithm 4, from a caller-chosen first trial.
    ///
    /// `start`, `lower`, and `upper` use the same units as the returned step.
    /// The search doubles or halves that trial until one leapfrog step crosses
    /// an acceptance of one half, and it stops inside `[lower, upper]`.
    /// A caller that stores its step in other units passes the trial and the
    /// window corresponding to a unit step of its own. [`Self::initial_step`]
    /// is this search from `1` on `[1e-12, 1e6]`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `start` is not finite and positive, when the
    /// window is not finite, positive, and ordered, or when `start` lies
    /// outside the window. [`Error`] when the target stops the run.
    pub fn initial_step_from<T, R>(
        &mut self,
        target: &mut T,
        setup: &Setup<'_>,
        rng: &mut R,
        start: f64,
        lower: f64,
        upper: f64,
    ) -> Result<(f64, u32), Error>
    where
        T: Target + ?Sized,
        R: Rng + ?Sized,
    {
        check_search_interval(start, lower, upper)?;
        let opened = self.ensure_force(target)?;
        self.snapshot();
        sample_into(Draw::Gaussian, self.kt, &mut self.v, rng)?;
        let (step, evaluations) = self.search_from_current(target, setup, start, lower, upper)?;
        Ok((step, evaluations.saturating_add(opened)))
    }

    fn search_from_current<T>(
        &mut self,
        target: &mut T,
        setup: &Setup<'_>,
        start: f64,
        lo: f64,
        hi: f64,
    ) -> Result<(f64, u32), Error>
    where
        T: Target + ?Sized,
    {
        setup.tangent.project(&mut self.v)?;
        self.refreshed.copy_from_slice(&self.v);
        let h0 = self.hamiltonian(Draw::Gaussian)?;
        let mut eps = start;
        let mut direction = 0i32;
        let mut evaluations = 0u32;
        for _ in 0..STEP_SEARCH_ITERS {
            self.restore_position();
            self.v.copy_from_slice(&self.refreshed);
            let (spent, result) =
                self.integrate_once(target, setup, Integrator::Leapfrog, 1, Draw::Gaussian, eps)?;
            evaluations += spent;
            let log_ratio = match result {
                StepResult::Moved => match self.hamiltonian(Draw::Gaussian) {
                    Ok(h1) => (h0 - h1) / self.kt,
                    Err(_) => f64::NEG_INFINITY,
                },
                // A spent evaluation budget is not a reason to shrink. The
                // chain is back at the snapshot, and the caller stops.
                StepResult::Exhausted => {
                    self.restore_all();
                    return Err(Error::Exhausted);
                }
                StepResult::Boundary | StepResult::Divergent => f64::NEG_INFINITY,
            };
            let next = if log_ratio > -rgsafemath_core::ln_certified(2.0) {
                1
            } else {
                -1
            };
            if direction == 0 {
                direction = next;
            } else if next != direction {
                break;
            }
            eps *= if direction > 0 { 2.0 } else { 0.5 };
            if !(lo..=hi).contains(&eps) {
                break;
            }
        }
        self.restore_all();
        Ok((eps.clamp(lo, hi), evaluations))
    }

    /// Integrate the velocity already on the chain. Nothing is redrawn.
    ///
    /// Set the velocity with [`Self::reload`] first. The tangent
    /// projection runs before the trajectory.
    ///
    /// # Errors
    ///
    /// [`Error`] when the target stops the run.
    pub fn advance<T, R>(
        &mut self,
        target: &mut T,
        setup: &Setup<'_>,
        spec: &Trajectory,
        rng: &mut R,
    ) -> Result<Drawing, Error>
    where
        T: Target + ?Sized,
        R: Rng + ?Sized,
    {
        self.diverged = false;
        let opened = self.ensure_force(target)?;
        self.snapshot();
        setup.tangent.project(&mut self.v)?;
        let h0 = match self.hamiltonian(spec.draw) {
            Ok(h) => h,
            Err(_) => return Ok(self.refuse_opening(opened)),
        };
        let (evaluations, result) = match self.integrate_once(
            target,
            setup,
            spec.integrator,
            spec.steps,
            spec.draw,
            spec.epsilon,
        ) {
            Ok(done) => done,
            Err(err) => {
                self.restore_all();
                return Err(err);
            }
        };
        decide(
            self,
            Proposal {
                draw: spec.draw,
                h0,
                evaluations: evaluations.saturating_add(opened),
                result,
                ghmc: false,
                cap: spec.energy,
            },
            rng,
        )
    }

    /// One HMC transition. The momentum is redrawn.
    ///
    /// # Errors
    ///
    /// [`Error`] when the target stops the run.
    pub fn hmc<T, R>(
        &mut self,
        target: &mut T,
        setup: &Setup<'_>,
        config: &HmcConfig,
        eps: f64,
        rng: &mut R,
    ) -> Result<Drawing, Error>
    where
        T: Target + ?Sized,
        R: Rng + ?Sized,
    {
        self.diverged = false;
        let opened = self.ensure_force(target)?;
        let steps = if config.jitter {
            rng.random_range(1..=config.steps)
        } else {
            config.steps
        };
        self.snapshot();
        sample_into(config.draw, self.kt, &mut self.v, rng)?;
        setup.tangent.project(&mut self.v)?;
        let h0 = match self.hamiltonian(config.draw) {
            Ok(h) => h,
            Err(_) => return Ok(self.refuse_opening(opened)),
        };
        let (evaluations, result) =
            match self.integrate_once(target, setup, config.integrator, steps, config.draw, eps) {
                Ok(done) => done,
                Err(err) => {
                    self.restore_all();
                    return Err(err);
                }
            };
        decide(
            self,
            Proposal {
                draw: config.draw,
                h0,
                evaluations: evaluations.saturating_add(opened),
                result,
                ghmc: false,
                cap: config.energy,
            },
            rng,
        )
    }

    /// One generalized HMC transition. The velocity persists.
    ///
    /// # Errors
    ///
    /// [`Error`] when the target stops the run.
    pub fn ghmc<T, R>(
        &mut self,
        target: &mut T,
        setup: &Setup<'_>,
        config: &GhmcConfig,
        eps: f64,
        rng: &mut R,
    ) -> Result<Drawing, Error>
    where
        T: Target + ?Sized,
        R: Rng + ?Sized,
    {
        self.diverged = false;
        let opened = self.ensure_force(target)?;
        refresh(&mut self.v, self.kt, config.refresh, rng)?;
        setup.tangent.project(&mut self.v)?;
        self.refreshed.copy_from_slice(&self.v);
        self.snapshot();
        let h0 = match self.hamiltonian(Draw::Gaussian) {
            Ok(h) => h,
            Err(_) => {
                self.mark_divergent();
                self.reverse_refresh();
                return Ok(reject(opened, true, false, 0.0));
            }
        };
        let (evaluations, result) = match self.integrate_once(
            target,
            setup,
            config.integrator,
            config.steps,
            Draw::Gaussian,
            eps,
        ) {
            Ok(done) => done,
            Err(err) => {
                self.restore_all();
                return Err(err);
            }
        };
        decide(
            self,
            Proposal {
                draw: Draw::Gaussian,
                h0,
                evaluations: evaluations.saturating_add(opened),
                result,
                ghmc: true,
                cap: config.energy,
            },
            rng,
        )
    }

    /// One NUTS transition. The momentum is redrawn.
    ///
    /// # Errors
    ///
    /// [`Error`] when the target stops the run.
    pub fn nuts<T, R>(
        &mut self,
        target: &mut T,
        setup: &Setup<'_>,
        config: &NutsConfig,
        eps: f64,
        rng: &mut R,
    ) -> Result<Drawing, Error>
    where
        T: Target + ?Sized,
        R: Rng + ?Sized,
    {
        self.diverged = false;
        let opened = self.ensure_force(target)?;
        self.snapshot();
        sample_into(config.draw, self.kt, &mut self.v, rng)?;
        setup.tangent.project(&mut self.v)?;
        let h0 = match self.hamiltonian(config.draw) {
            Ok(h) => h,
            Err(_) => return Ok(self.refuse_opening(opened)),
        };
        let mut arena = std::mem::take(&mut self.arena);
        let mut scratch = std::mem::take(&mut self.scratch);
        // Two leaves cover the root. Later leaves grow the store, and a
        // second call at an ordinary depth reuses what the first call grew.
        arena.reserve(self.dim(), 2);
        let drawn = crate::nuts::transition(
            target,
            setup,
            crate::nuts::NutsSpec {
                draw: config.draw,
                kt: self.kt,
                eps,
                max_depth: config.max_depth,
                energy: config.energy,
                h0,
            },
            &mut crate::nuts::NutsState {
                q: &mut self.q,
                v: &mut self.v,
                g: &mut self.g,
                energy: &mut self.energy,
                divergent: &mut self.divergent,
                diverged: &mut self.diverged,
            },
            &mut arena,
            &mut scratch,
            rng,
        );
        self.scratch = scratch;
        self.arena = arena;
        match drawn {
            Ok(mut drawing) => {
                drawing.evaluations = drawing.evaluations.saturating_add(opened);
                Ok(drawing)
            }
            Err(err) => {
                self.restore_all();
                Err(err)
            }
        }
    }

    fn integrate_once<T: Target + ?Sized>(
        &mut self,
        target: &mut T,
        setup: &Setup<'_>,
        kind: Integrator,
        steps: usize,
        draw: Draw,
        eps: f64,
    ) -> Result<(u32, StepResult), Error> {
        let kt = self.kt;
        let mut geometry = Geometry {
            target,
            metric: setup.metric,
            constraint: setup.constraint,
            tangent: setup.tangent,
        };
        let mut phase = Phase {
            q: &mut self.q,
            v: &mut self.v,
            gradient: &mut self.g,
            energy: &mut self.energy,
        };
        integrate(
            &mut geometry,
            &mut phase,
            StepSpec {
                kind,
                steps,
                draw,
                kt,
                eps,
            },
            &mut self.scratch,
        )
    }

    fn hamiltonian(&self, draw: Draw) -> Result<f64, Error> {
        Ok(self.energy + kinetic(draw, &self.v, self.kt)?)
    }

    fn snapshot(&mut self) {
        self.saved_q.copy_from_slice(&self.q);
        self.saved_v.copy_from_slice(&self.v);
        self.saved_g.copy_from_slice(&self.g);
        self.saved_energy = self.energy;
    }

    fn restore_position(&mut self) {
        self.q.copy_from_slice(&self.saved_q);
        self.g.copy_from_slice(&self.saved_g);
        self.energy = self.saved_energy;
    }

    fn restore_all(&mut self) {
        self.restore_position();
        self.v.copy_from_slice(&self.saved_v);
    }

    fn mark_divergent(&mut self) {
        self.divergent.copy_from_slice(&self.q);
        self.diverged = true;
    }

    /// Opening Hamiltonian was not finite. The chain returns to the snapshot.
    fn refuse_opening(&mut self, evaluations: u32) -> Drawing {
        self.mark_divergent();
        let point = self.divergent.clone();
        self.restore_all();
        let mut drawing = reject(evaluations, true, false, 0.0);
        drawing.divergent_point = point;
        drawing
    }

    fn rewind(&mut self, ghmc: bool) {
        if ghmc {
            self.reverse_refresh();
        } else {
            self.restore_all();
        }
    }

    fn reverse_refresh(&mut self) {
        self.q.copy_from_slice(&self.saved_q);
        self.g.copy_from_slice(&self.saved_g);
        self.energy = self.saved_energy;
        for (slot, refreshed) in self.v.iter_mut().zip(&self.refreshed) {
            *slot = -refreshed;
        }
    }
}

fn reject(evaluations: u32, divergence: bool, boundary: bool, energy_error: f64) -> Drawing {
    Drawing {
        accepted: false,
        accept_stat: 0.0,
        energy_error,
        divergence,
        boundary,
        evaluations,
        depth: 0,
        leaves: evaluations,
        capped: false,
        exhausted: false,
        divergent_point: Vec::new(),
    }
}

struct Proposal {
    draw: Draw,
    h0: f64,
    evaluations: u32,
    result: StepResult,
    ghmc: bool,
    cap: EnergyCap,
}

fn decide<R: Rng + ?Sized>(
    chain: &mut Chain,
    proposal: Proposal,
    rng: &mut R,
) -> Result<Drawing, Error> {
    let Proposal {
        draw,
        h0,
        evaluations,
        result,
        ghmc,
        cap,
    } = proposal;
    match result {
        StepResult::Boundary => {
            chain.rewind(ghmc);
            return Ok(reject(evaluations, false, true, 0.0));
        }
        StepResult::Divergent => {
            chain.mark_divergent();
            let point = chain.divergent.clone();
            chain.rewind(ghmc);
            let mut drawing = reject(evaluations, true, false, 0.0);
            drawing.divergent_point = point;
            return Ok(drawing);
        }
        StepResult::Exhausted => {
            chain.restore_all();
            let mut drawing = reject(evaluations, false, false, 0.0);
            drawing.exhausted = true;
            return Ok(drawing);
        }
        StepResult::Moved => {}
    }
    let h1 = match chain.hamiltonian(draw) {
        Ok(h) => h,
        Err(_) => {
            chain.mark_divergent();
            let point = chain.divergent.clone();
            chain.rewind(ghmc);
            let mut drawing = reject(evaluations, true, false, 0.0);
            drawing.divergent_point = point;
            return Ok(drawing);
        }
    };
    let difference = h1 - h0;
    let reduced = difference / chain.kt;
    if cap.exceeded(reduced) {
        chain.mark_divergent();
        let point = chain.divergent.clone();
        chain.rewind(ghmc);
        return Ok(Drawing {
            accepted: false,
            accept_stat: 0.0,
            energy_error: if reduced.is_finite() { reduced } else { 0.0 },
            divergence: true,
            boundary: false,
            evaluations,
            depth: 0,
            leaves: evaluations,
            capped: false,
            exhausted: false,
            divergent_point: point,
        });
    }
    let log_alpha = log_acceptance(difference, chain.kt);
    let accept_stat = acceptance_statistic(log_alpha);
    let accepted = accept(log_alpha, rng);
    if !accepted {
        chain.rewind(ghmc);
    }
    Ok(Drawing {
        accepted,
        accept_stat,
        energy_error: reduced,
        divergence: false,
        boundary: false,
        evaluations,
        depth: 0,
        leaves: evaluations,
        capped: false,
        exhausted: false,
        divergent_point: Vec::new(),
    })
}

fn read_energy<T: Target + ?Sized>(
    target: &mut T,
    q: &[f64],
    gradient: &mut [f64],
) -> Result<f64, Error> {
    match target.evaluate(q, gradient)? {
        Evaluation::Outside => Err(Error::StartOutside),
        Evaluation::Exhausted => Err(Error::Exhausted),
        Evaluation::Energy(value) if value.is_finite() && all_finite(gradient) => Ok(value),
        Evaluation::Energy(_) => Err(Error::NonFinite),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraint::Tangent;
    use crate::metric::Metric;
    use crate::target::{Evaluation, FnTarget};
    use rand::SeedableRng;
    use rand::rngs::StdRng;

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

    #[test]
    fn the_step_search_starts_where_the_caller_asks() {
        let metric = Metric::identity(1).unwrap();
        let tangent = Tangent::free(1).unwrap();
        let setup = Setup {
            metric: &metric,
            constraint: None,
            tangent: &tangent,
        };
        let mut rng_a = StdRng::seed_from_u64(7);
        let mut rng_b = StdRng::seed_from_u64(7);
        let mut chain_a = Chain::from_target(&mut Harmonic, &[0.0], 1.0, &mut rng_a).unwrap();
        let mut chain_b = Chain::from_target(&mut Harmonic, &[0.0], 1.0, &mut rng_b).unwrap();
        let (from_one, _) = chain_a
            .initial_step(&mut Harmonic, &setup, &mut rng_a)
            .unwrap();
        let (from_named, _) = chain_b
            .initial_step_from(
                &mut Harmonic,
                &setup,
                &mut rng_b,
                1.0,
                STEP_SEARCH_LO,
                STEP_SEARCH_HI,
            )
            .unwrap();
        assert_eq!(from_one, from_named);
        assert_eq!(chain_a.position(), &[0.0]);

        let mut rng_c = StdRng::seed_from_u64(7);
        let mut chain_c = Chain::from_target(&mut Harmonic, &[0.0], 1.0, &mut rng_c).unwrap();
        let (from_quarter, _) = chain_c
            .initial_step_from(
                &mut Harmonic,
                &setup,
                &mut rng_c,
                0.25,
                STEP_SEARCH_LO,
                STEP_SEARCH_HI,
            )
            .unwrap();
        let log = (from_quarter / 0.25).log2();
        assert!(
            (log - log.round()).abs() < 1e-8,
            "{from_quarter} is not on the grid that starts at 0.25"
        );

        let mut rng_d = StdRng::seed_from_u64(7);
        let mut chain_d = Chain::from_target(&mut Harmonic, &[0.0], 1.0, &mut rng_d).unwrap();
        assert!(
            chain_d
                .initial_step_from(
                    &mut Harmonic,
                    &setup,
                    &mut rng_d,
                    0.0,
                    STEP_SEARCH_LO,
                    STEP_SEARCH_HI,
                )
                .is_err()
        );
        assert!(
            chain_d
                .initial_step_from(
                    &mut Harmonic,
                    &setup,
                    &mut rng_d,
                    f64::NAN,
                    STEP_SEARCH_LO,
                    STEP_SEARCH_HI,
                )
                .is_err()
        );

        struct Flat;
        impl Target for Flat {
            fn dim(&self) -> usize {
                1
            }
            fn evaluate(&mut self, _q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
                gradient[0] = 0.0;
                Ok(Evaluation::Energy(0.0))
            }
        }
        let kt = 0.25_f64;
        let scale = kt.sqrt();
        let mut rng_e = StdRng::seed_from_u64(7);
        let mut chain_e = Chain::from_target(&mut Flat, &[0.0], kt, &mut rng_e).unwrap();
        let (capped, _) = chain_e
            .initial_step_from(
                &mut Flat,
                &setup,
                &mut rng_e,
                scale.recip(),
                STEP_SEARCH_LO / scale,
                STEP_SEARCH_HI / scale,
            )
            .unwrap();
        let anneal = capped * scale;
        assert!(
            (anneal - STEP_SEARCH_HI).abs() <= 1e-6 * STEP_SEARCH_HI,
            "anneal step {anneal} left the window {STEP_SEARCH_HI}"
        );
        assert!((STEP_SEARCH_LO..=STEP_SEARCH_HI).contains(&anneal));
    }

    #[test]
    fn step_search_keeps_the_caller_bounds() {
        let mut target = FnTarget::new(1, |_q: &[f64], gradient: &mut [f64]| {
            gradient[0] = 0.0;
            Ok(Evaluation::Energy(0.0))
        })
        .unwrap();
        let mut chain = Chain::from_state(&[0.0], &[0.0], &[0.0], 0.0, 1.0).unwrap();
        let metric = Metric::identity(1).unwrap();
        let tangent = Tangent::free(1).unwrap();
        let setup = Setup {
            metric: &metric,
            constraint: None,
            tangent: &tangent,
        };
        let mut rng = StdRng::seed_from_u64(1);
        let (step, _) = chain
            .initial_step_from(&mut target, &setup, &mut rng, 0.2, 0.2, 0.2)
            .unwrap();
        assert_eq!(step, 0.2);
        assert!(
            chain
                .initial_step_from(&mut target, &setup, &mut rng, f64::NAN, 0.2, 0.2)
                .is_err()
        );
        assert!(
            chain
                .initial_step_from(&mut target, &setup, &mut rng, 0.5, 0.2, 0.2)
                .is_err()
        );
    }

    #[test]
    fn step_search_stops_when_the_evaluation_budget_is_spent() {
        struct Budget;

        impl Target for Budget {
            fn dim(&self) -> usize {
                1
            }

            fn evaluate(&mut self, _q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
                gradient[0] = 0.0;
                Ok(Evaluation::Exhausted)
            }
        }

        let metric = Metric::identity(1).unwrap();
        let tangent = Tangent::free(1).unwrap();
        let setup = Setup {
            metric: &metric,
            constraint: None,
            tangent: &tangent,
        };
        let mut chain = Chain::from_state(&[0.2], &[0.1], &[0.2], 0.02, 1.0).unwrap();
        let mut target = Budget;
        let mut rng = StdRng::seed_from_u64(1);
        let result = chain.initial_step(&mut target, &setup, &mut rng);
        assert!(matches!(result, Err(Error::Exhausted)));
        assert_eq!(chain.position(), &[0.2]);
        assert!((chain.velocity()[0] - 0.1).abs() < 1e-15);
    }
}
