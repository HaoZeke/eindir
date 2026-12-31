//! Masses for one generalized Langevin step, then a frozen chain.
//!
//! A harmonic coordinate of curvature `kappa` has frequency
//! `omega = sqrt(kappa / m)`. The split step (half kick, half drift, one
//! colored-noise update, half drift, half kick) has a configuration error
//! that depends on `dt * omega`. Ceriotti, Bussi and Parrinello, J. Chem.
//! Theory Comput. 6, 1170 (2010), show that error for the extended Langevin
//! integrator as a function of frequency in units of the timestep.
//! [`PHASE`] is the largest value on the measured grid whose position
//! variance stays inside one percent of `kT / kappa`.
//!
//! The basis is the caller's coordinates and the potential the target returns.
//! `dt` and `kT` are the numbers on [`GlePlan`]. `PHASE` is `dt * omega` with
//! `omega = sqrt(kappa / m)`, so it has no unit of its own. A mass is
//! `m = kappa * (dt / PHASE)^2`.
//! It is applied in both directions, so a soft coordinate becomes light
//! and a stiff coordinate becomes heavy. A condition cap stops the ratio
//! of masses from exceeding [`MASS_CONDITION`].
//!
//! The colored-noise update is [`crate::gle::VelocityGle`] with the published GLE4MD
//! drift. Auxiliaries are mass-weighted momenta of variance `kT`. Changing
//! the mass rescales the Cartesian velocity so `velocity * sqrt(mass)` is
//! unchanged, and leaves the auxiliaries alone.

use crate::error::Error;
use crate::metric::{Estimator, EstimatorKind};
use crate::momentum::UnitNormal;

type Result<T> = core::result::Result<T, Error>;
use crate::gle::{SMART_SAMPLING_A_AU, VelocityGle};
use crate::langevin::{drift, kick_diagonal};
use crate::target::{Evaluation, Target};

/// Largest `dt * omega` whose measured harmonic bias stays inside one percent.
///
/// On a unit oscillator, with the published drift scaled so its physical
/// friction is 1, 48 chains of 40000 draws gave variance 0.9993 (standard
/// error 0.0035) at phase 1 and 1.0015 (standard error 0.0045) at phase 1.5.
/// Phase 1 is the largest of those two whose absolute bias plus two
/// standard errors stays inside one percent. Phase 2, the leapfrog limit,
/// left the equilibrium variance. Ceriotti, Bussi and Parrinello, J. Chem.
/// Theory Comput. 6, 1170 (2010), plot this bias against frequency in
/// units of the timestep.
pub const PHASE: f64 = 1.0;

/// Largest mass ratio a warmup will install.
///
/// Six decimal digits is the condition a metric factor is allowed to
/// carry before a later step fails from the factor rather than from the
/// dynamics. Masses below `m_max / MASS_CONDITION` are raised to that floor.
pub const MASS_CONDITION: f64 = 1.0e6;

/// Curvature probes in one warmup.
///
/// The one curvature probe uses four evaluations. Each probe is one
/// central difference, not a difference on every dynamics step.
pub const PROBE_BUDGET: usize = 4;

/// Armijo constant for the relaxation toward the mode.
///
/// Nocedal and Wright, Numerical Optimization, the backtracking line search.
const ARMIJO: f64 = 1.0e-4;

/// Halvings of a Newton trial.
const LINE_SEARCH_HALVES: usize = 8;

/// Newton stop, as a fraction of the coordinate scale `1 + |q|`.
const NEWTON_FRACTION: f64 = 1.0e-2;

/// Largest mean shift kept on a skewed coordinate, in conditional widths.
///
/// A cubic term of this size changes the force by two percent over one
/// conditional standard deviation. The phase check rejects a larger shift
/// when two standard errors of the sample resolve it.
const MEAN_TOLERANCE: f64 = 0.02;

/// Skew `|U'''| / U''^{3/2}` below which the coordinate is treated as harmonic.
///
/// The linear step matches `kT / kappa` for a harmonic oscillator, so a
/// coordinate this close to quadratic does not need a mean check.
const SKEW_FLOOR: f64 = 0.05;

/// Kinetic energy is allowed this far from `kT` before the phase is rejected.
///
/// A finite step on a skewed force shifts the kinetic energy by a few percent.
/// A runaway step moves it by much more than this fraction.
const TEMPERATURE_TOLERANCE: f64 = 0.15;

/// Unpinned steps a candidate phase must survive during warmup.
///
/// A step can land inside the support and still leave a force the next step
/// cannot accept. On a skewed target with one stiff coordinate that failure
/// showed up after about 2400 steps, so the opening is 4096. Sampling does
/// not repeat this check.
const OPENING_STEPS: usize = 4096;

/// Per-coordinate `m v^2 / kT` above this is outside the thermal regime.
///
/// A standard normal squared has mean 1. `1e8` is not a fluctuation and not a
/// skew correction. It is a velocity the next step cannot survive. A ceiling
/// near `64` rejected phases that sampling then ran without a divergence.
const KINETIC_LIMIT: f64 = 1.0e8;

/// Kick `dt |g| / m`, in units of the thermal speed `sqrt(kT / m)`.
///
/// Half a step then moves the coordinate by `5e3` timesteps. That is not a
/// thermal move, and the position it lands on is not a sample.
const KICK_LIMIT: f64 = 1.0e4;

/// Timestep, temperature and probe budget for one warmup.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct GlePlan {
    dt: f64,
    thermal: f64,
    scale: f64,
    scale_set: bool,
    phase: f64,
    phase_set: bool,
    condition: f64,
    probes: usize,
    equilibration: Option<usize>,
    budget: Option<u64>,
}

impl GlePlan {
    /// `dt > 0` and `kT > 0`.
    ///
    /// The phase starts at [`PHASE`] and [`GlePlan::warm`] lowers it until the
    /// measured mean on the most skewed coordinate is inside
    /// 0.02 conditional widths, or until that gap is smaller
    /// than two standard errors of the check. Other coordinates are held
    /// still during that check, so the mean is the conditional mean. The drift scale is
    /// [`covering_scale`] of the phase that is kept, unless
    /// [`GlePlan::with_scale`] set one. The condition cap is
    /// [`MASS_CONDITION`]. The probe budget is [`PROBE_BUDGET`]. The
    /// evaluation budget covers the probes, the line searches, and the
    /// phase check.
    ///
    /// # Errors
    ///
    /// `dt` or `kT` is outside that domain.
    pub fn new(dt: f64, thermal: f64) -> Result<Self> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(Error::Invalid("timestep must be finite and positive"));
        }
        if !thermal.is_finite() || thermal <= 0.0 {
            return Err(Error::Invalid("GLE warmup needs a positive kT"));
        }
        Ok(Self {
            dt,
            thermal,
            scale: 1.0,
            scale_set: false,
            phase: PHASE,
            phase_set: false,
            condition: MASS_CONDITION,
            probes: PROBE_BUDGET,
            equilibration: None,
            budget: None,
        })
    }

    /// Multiply the published atomic-unit drift by `scale`.
    ///
    /// # Errors
    ///
    /// `scale` is not finite and positive.
    pub fn with_scale(mut self, scale: f64) -> Result<Self> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Error::Invalid(
                "smart-sampling scale must be finite and positive",
            ));
        }
        self.scale = scale;
        self.scale_set = true;
        Ok(self)
    }

    /// Replace the target phase `dt * omega`.
    ///
    /// # Errors
    ///
    /// `phase` is not finite and positive.
    pub fn with_phase(mut self, phase: f64) -> Result<Self> {
        if !phase.is_finite() || phase <= 0.0 {
            return Err(Error::Invalid("phase must be finite and positive"));
        }
        self.phase = phase;
        self.phase_set = true;
        Ok(self)
    }

    /// Replace the mass-ratio cap. It is at least 1.
    ///
    /// # Errors
    ///
    /// `condition` is not finite and at least 1.
    pub fn with_condition(mut self, condition: f64) -> Result<Self> {
        if !condition.is_finite() || condition < 1.0 {
            return Err(Error::Invalid(
                "mass condition must be finite and at least 1",
            ));
        }
        self.condition = condition;
        Ok(self)
    }

    /// Curvature probes for the whole warmup, including the later raise.
    ///
    /// # Errors
    ///
    /// `probes` is zero.
    pub fn with_probes(mut self, probes: usize) -> Result<Self> {
        if probes == 0 {
            return Err(Error::Invalid(
                "a warmup needs at least one curvature probe",
            ));
        }
        self.probes = probes;
        Ok(self)
    }

    /// Dynamics steps after the masses are set and before the last probe.
    pub fn with_equilibration(mut self, steps: usize) -> Self {
        self.equilibration = Some(steps);
        self
    }

    /// Stop the warmup after this many target evaluations.
    ///
    /// # Errors
    ///
    /// `budget` is zero.
    pub fn with_budget(mut self, budget: u64) -> Result<Self> {
        if budget == 0 {
            return Err(Error::Invalid("the evaluation budget is at least 1"));
        }
        self.budget = Some(budget);
        Ok(self)
    }

    /// Timestep the frozen chain keeps.
    #[must_use]
    pub fn time_step(&self) -> f64 {
        self.dt
    }

    /// Run the warmup and return a chain whose masses and timestep are fixed.
    ///
    /// All but two of the probes are diagonal Newton steps toward the mode.
    /// The next probe sets every mass from the curvature, in both directions.
    /// When at least three probes are available, one probe is kept for the
    /// equilibration and may only raise a mass, which is how a curvature that
    /// grows away from the mode is caught. Forces from the approach do not
    /// set the mass.
    ///
    /// # Errors
    ///
    /// The position is empty or non-finite, the budget cannot pay for one
    /// probe, or the target leaves the support. A report of
    /// [`Evaluation::Exhausted`] is [`Error::Exhausted`].
    pub fn warm<T, N>(&self, position: &[f64], target: &mut T, noise: &mut N) -> Result<FrozenGle>
    where
        T: Target + ?Sized,
        N: UnitNormal + ?Sized,
    {
        let mut chain = self.open(position, target)?;
        let mut streams: [&mut N; 1] = [noise];
        self.finish(std::slice::from_mut(&mut chain), target, &mut streams)?;
        Ok(chain)
    }

    /// Warm every start on one shared mass, estimated from all of the chains.
    ///
    /// The masses are the curvature masses until a finished check has enough
    /// draws, then [`EstimatorKind::DiagonalGradient`] replaces them. The
    /// same vector is copied onto every chain and is not touched again.
    ///
    /// # Errors
    ///
    /// See [`GlePlan::warm`]. The starts and the streams must have the same
    /// non-zero length.
    pub fn warm_shared<T, N>(
        &self,
        starts: &[&[f64]],
        target: &mut T,
        noise: &mut [N],
    ) -> Result<Vec<FrozenGle>>
    where
        T: Target + ?Sized,
        N: UnitNormal,
    {
        if starts.is_empty() || starts.len() != noise.len() {
            return Err(Error::Invalid("GLE warmup needs one stream per chain"));
        }
        let mut chains = Vec::with_capacity(starts.len());
        for start in starts {
            chains.push(self.open(start, target)?);
        }
        let mut streams: Vec<&mut N> = noise.iter_mut().collect();
        self.finish(&mut chains, target, &mut streams)?;
        Ok(chains)
    }

    fn legacy(&self) -> bool {
        self.phase_set || self.equilibration.is_some()
    }

    fn open<T: Target + ?Sized>(&self, position: &[f64], target: &mut T) -> Result<FrozenGle> {
        if position.is_empty() {
            return Err(Error::Invalid("GLE warmup needs a position"));
        }
        if position.iter().any(|q| !q.is_finite()) {
            return Err(Error::NonFinite);
        }
        let dim = position.len();
        let span = match self.equilibration {
            Some(steps) => steps,
            None if self.legacy() => friction_steps(self.scale, self.dt)?,
            // Several halved phases, each scored on two windows.
            None => phase_samples().saturating_mul(48),
        };
        let budget = self
            .budget
            .unwrap_or_else(|| default_budget(dim, self.probes, span));
        let mut chain = FrozenGle {
            position: position.to_vec(),
            velocity: vec![0.0; dim],
            masses: vec![1.0; dim],
            gradient: vec![0.0; dim],
            trial: vec![0.0; dim],
            trial_grad: vec![0.0; dim],
            kappa: vec![0.0; dim],
            next: vec![1.0; dim],
            low: vec![0.0; dim],
            high: vec![0.0; dim],
            glow: vec![0.0; dim],
            ghigh: vec![0.0; dim],
            held: Vec::new(),
            gle: VelocityGle::inactive(),
            dt: self.dt,
            thermal: self.thermal,
            phase: self.phase,
            evaluations: 0,
            budget,
        };
        chain.evaluate(target)?;
        let raises = usize::from(self.probes >= 3);
        let newton = self.probes.saturating_sub(1 + raises);
        for _ in 0..newton {
            if !chain.probe_fits(dim) {
                break;
            }
            chain.newton_once(target)?;
        }
        if !chain.probe_fits(dim) {
            return Err(Error::Invalid(
                "the evaluation budget cannot pay for a curvature probe",
            ));
        }
        chain.probe(target)?;
        Ok(chain)
    }

    fn finish<T, N>(
        &self,
        chains: &mut [FrozenGle],
        target: &mut T,
        noise: &mut [&mut N],
    ) -> Result<()>
    where
        T: Target + ?Sized,
        N: UnitNormal + ?Sized,
    {
        if self.legacy() {
            for (chain, rng) in chains.iter_mut().zip(noise.iter_mut()) {
                self.legacy_equilibrate(chain, target, *rng)?;
            }
            return Ok(());
        }
        self.choose_phase(chains, target, noise)
    }

    fn legacy_equilibrate<T, N>(
        &self,
        chain: &mut FrozenGle,
        target: &mut T,
        noise: &mut N,
    ) -> Result<()>
    where
        T: Target + ?Sized,
        N: UnitNormal + ?Sized,
    {
        let dim = chain.position.len();
        let scale = if self.scale_set {
            self.scale
        } else {
            covering_scale(self.dt, self.phase)?
        };
        let desired = masses_from_curvature(&chain.kappa, self.dt, self.phase, self.condition)?;
        chain.install_masses(&desired)?;
        for i in 0..dim {
            let draw = noise.unit_normal();
            chain.velocity[i] = (self.thermal / chain.masses[i]).sqrt() * draw;
        }
        chain.gle.install_smart_sampling(scale, dim)?;
        let equilibration = self.equilibration.unwrap_or(0);
        let raises = usize::from(self.probes >= 3);
        let gaps = raises + 1;
        let chunk = equilibration / gaps;
        let mut leftover = equilibration - chunk * gaps;
        for gap in 0..gaps {
            let mut steps = chunk;
            if gap == 0 {
                steps += leftover;
                leftover = 0;
            }
            let mut taken = 0;
            while taken < steps && chain.evaluations < chain.budget {
                chain.step_gle(target, noise)?;
                taken += 1;
            }
            if gap + 1 < gaps && chain.probe_fits(dim) {
                chain.raise_where_curvature_grew(target, self.dt, self.phase, self.condition)?;
            }
        }
        Ok(())
    }

    fn choose_phase<T, N>(
        &self,
        chains: &mut [FrozenGle],
        target: &mut T,
        noise: &mut [&mut N],
    ) -> Result<()>
    where
        T: Target + ?Sized,
        N: UnitNormal + ?Sized,
    {
        let dim = chains[0].position.len();
        let origins: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = chains
            .iter()
            .map(|chain| {
                (
                    chain.position.clone(),
                    chain.gradient.clone(),
                    chain.kappa.clone(),
                )
            })
            .collect();
        let (skew_chain, skew_coord, skew) = strongest_skew(chains, target)?;
        if skew <= SKEW_FLOOR {
            // Quadratic coordinates already match the linear step, so the
            // curvature probes are the whole warmup. The long mean check is
            // only for a skew that check can see.
            let phase = self.phase;
            let scale = if self.scale_set {
                self.scale
            } else {
                covering_scale(self.dt, phase)?
            };
            let masses = masses_from_curvature(&chains[0].kappa, self.dt, phase, self.condition)?;
            let dim = chains[0].position.len();
            for (chain, rng) in chains.iter_mut().zip(noise.iter_mut()) {
                chain.install_masses(&masses)?;
                chain.phase = phase;
                for i in 0..dim {
                    let draw = rng.unit_normal();
                    chain.velocity[i] = (self.thermal / chain.masses[i]).sqrt() * draw;
                }
                chain.gle.install_smart_sampling(scale, dim)?;
            }
            return Ok(());
        }
        let samples = phase_samples();
        let mut phase = self.phase;
        let mut condition = self.condition;
        let mut fitted = false;
        let mut kept: Option<Vec<PhaseSnap>> = None;
        let mut plateau: Option<(f64, f64, f64, Vec<PhaseSnap>)> = None;
        let mut estimator = Estimator::new(EstimatorKind::DiagonalGradient, dim)?;
        let mut saved_q = vec![0.0; dim];
        let mut saved_v = vec![0.0; dim];
        let mut saved_g = vec![0.0; dim];
        let mut saved_aux = Vec::new();
        loop {
            let scale = if self.scale_set {
                self.scale
            } else {
                covering_scale(self.dt, phase)?
            };
            let masses = if fitted && estimator.samples() >= 32 {
                let variance = estimator_variance(&estimator)?;
                let kappa: Vec<f64> = variance.iter().map(|value| self.thermal / value).collect();
                masses_from_curvature(&kappa, self.dt, phase, self.condition)?
            } else {
                masses_from_curvature(&chains[0].kappa, self.dt, phase, condition)?
            };
            for chain in chains.iter_mut() {
                chain.install_masses(&masses)?;
                chain.phase = phase;
            }
            let mut attempt = Estimator::new(EstimatorKind::DiagonalGradient, dim)?;
            let mut sum_q = 0.0;
            let mut sum_q2 = 0.0;
            let mut sum_k = 0.0;
            let mut sum_k2 = 0.0;
            let mut counted = 0.0_f64;
            for (chain, rng) in chains.iter_mut().zip(noise.iter_mut()) {
                for i in 0..dim {
                    let draw = rng.unit_normal();
                    chain.velocity[i] = (self.thermal / chain.masses[i]).sqrt() * draw;
                }
                chain.gle.install_smart_sampling(scale, dim)?;
            }
            let probe = unpinned_probe(chains, target, noise, 48)?;
            if probe != Probe::Stayed && condition > 1.0 {
                // A full step left the support. A light mass, not the phase,
                // threw the coordinate out, so raise that mass and repeat.
                condition = (condition / 10.0).max(1.0);
                restore_origins(chains, &origins);
                continue;
            }
            let mut failed = probe != Probe::Stayed;
            let slicing = skew > SKEW_FLOOR && dim > 1;
            // The curvature and the quadrature belong to one chain. Scoring
            // the others would mix in their own conditionals.
            let active: Vec<usize> = if slicing {
                vec![skew_chain]
            } else {
                (0..chains.len()).collect()
            };
            let per_chain = if slicing {
                samples.max(64)
            } else {
                (samples / chains.len()).max(64)
            };
            let total = per_chain.saturating_mul(2);
            let evals = if slicing {
                total.saturating_mul(2)
            } else {
                total.saturating_mul(active.len())
            };
            if chains[0].evaluations.saturating_add(evals as u64) > chains[0].budget {
                return Err(Error::Invalid(
                    "the phase check does not fit in the evaluation budget",
                ));
            }
            if !failed {
                for step in 0..total {
                    for &index in &active {
                        if slicing {
                            let chain = &mut chains[index];
                            for i in 0..dim {
                                if i != skew_coord {
                                    chain.position[i] = origins[index].0[i];
                                    chain.velocity[i] = 0.0;
                                }
                            }
                            if let Err(error) = chain.evaluate(target) {
                                if step_left(&error) {
                                    failed = true;
                                    break;
                                }
                                return Err(error);
                            }
                        }
                        let chain = &mut chains[index];
                        saved_q.copy_from_slice(&chain.position);
                        saved_v.copy_from_slice(&chain.velocity);
                        saved_g.copy_from_slice(&chain.gradient);
                        let ready = chain.gle.copy_auxiliaries(&mut saved_aux);
                        match chain.step_gle(target, noise[index]) {
                            Ok(()) => {}
                            Err(error) if step_left(&error) => {
                                chain.position.copy_from_slice(&saved_q);
                                chain.velocity.copy_from_slice(&saved_v);
                                chain.gradient.copy_from_slice(&saved_g);
                                chain.gle.restore_auxiliaries(&saved_aux, ready);
                                failed = true;
                                break;
                            }
                            Err(error) => return Err(error),
                        }
                        if step < per_chain {
                            continue;
                        }
                        attempt.observe(&chain.position, &chain.gradient);
                        let q = chain.position[skew_coord];
                        sum_q += q;
                        sum_q2 += q * q;
                        let kinetic = if slicing {
                            chain.masses[skew_coord]
                                * chain.velocity[skew_coord]
                                * chain.velocity[skew_coord]
                        } else {
                            let mut total_k = 0.0;
                            for i in 0..dim {
                                total_k += chain.masses[i] * chain.velocity[i] * chain.velocity[i];
                            }
                            total_k / dim as f64
                        };
                        sum_k += kinetic;
                        sum_k2 += kinetic * kinetic;
                        counted += 1.0;
                    }
                    if failed {
                        break;
                    }
                }
            }
            let mean = sum_q / counted.max(1.0);
            let second = sum_q2 / counted.max(1.0);
            let se = ((second - mean * mean).max(0.0) / counted.max(1.0)).sqrt();
            let kinetic_mean = sum_k / counted.max(1.0);
            let kinetic_second = sum_k2 / counted.max(1.0);
            let kinetic_se =
                ((kinetic_second - kinetic_mean * kinetic_mean).max(0.0) / counted.max(1.0)).sqrt();
            let temperature_off = (kinetic_mean - self.thermal).abs()
                > (TEMPERATURE_TOLERANCE * self.thermal).max(2.0 * kinetic_se);
            if failed && counted == 0.0 && condition > 1.0 && probe == Probe::Stayed {
                // A single step left the support. The light masses are too
                // light at this phase, so raise them and repeat the phase.
                condition = (condition / 10.0).max(1.0);
                restore_origins(chains, &origins);
                continue;
            }
            let mut mean_off = false;
            let mut shift = f64::INFINITY;
            let mut width = 0.0;
            if !failed && skew > SKEW_FLOOR && counted > 0.0 {
                let sample_sd = se * counted.max(1.0).sqrt();
                let (truth, slice_width, used) = slice_moments(
                    target,
                    SliceQuery {
                        base: &origins[skew_chain].0,
                        coord: skew_coord,
                        kappa: origins[skew_chain].2[skew_coord],
                        thermal: self.thermal,
                        sample_mean: mean,
                        sample_sd,
                        trial: &mut chains[0].trial,
                        gradient: &mut chains[0].trial_grad,
                    },
                )?;
                chains[0].evaluations = chains[0].evaluations.saturating_add(used);
                shift = (mean - truth).abs();
                width = slice_width;
                mean_off = shift > MEAN_TOLERANCE * width && shift > 2.0 * se;
            }
            // A sliced window holds every other coordinate still, so its
            // variance is not a mass for those coordinates.
            let variances_ok = !slicing && estimator_variance(&attempt).is_ok();
            if !failed && !temperature_off && !mean_off {
                if !fitted && variances_ok {
                    kept = Some(chains.iter().map(PhaseSnap::capture).collect());
                    fitted = true;
                    estimator = attempt;
                    restore_origins(chains, &origins);
                    continue;
                }
                if settle_at_origin(chains, &origins, target, noise, self.thermal, scale)? {
                    return Ok(());
                }
                failed = true;
            }
            if fitted {
                // Variance masses failed a phase that curvature masses had kept.
                if let Some(snaps) = kept.take() {
                    for (chain, snap) in chains.iter_mut().zip(snaps) {
                        snap.restore(chain)?;
                    }
                }
                if settle_at_origin(chains, &origins, target, noise, self.thermal, scale)? {
                    return Ok(());
                }
                failed = true;
            }
            let clean = !failed && !temperature_off && counted > 0.0 && width.is_finite();
            if clean && mean_off {
                if let Some((prev_phase, prev_shift, prev_width, snaps)) = plateau.take() {
                    let scale_ref = width.max(prev_width);
                    let improved = prev_shift - shift;
                    // The shift did not shrink when the phase was halved, so the
                    // gap is not a step-size error. Keep the larger phase.
                    if improved <= MEAN_TOLERANCE * scale_ref {
                        let scale = if self.scale_set {
                            self.scale
                        } else {
                            covering_scale(self.dt, prev_phase)?
                        };
                        for (chain, snap) in chains.iter_mut().zip(snaps) {
                            snap.restore(chain)?;
                        }
                        if settle_at_origin(chains, &origins, target, noise, self.thermal, scale)? {
                            return Ok(());
                        }
                        failed = true;
                    }
                }
                if !failed {
                    plateau = Some((
                        phase,
                        shift,
                        width,
                        chains.iter().map(PhaseSnap::capture).collect(),
                    ));
                }
            }
            phase *= 0.5;
            if !(phase.is_finite() && phase * per_chain as f64 > 2.0 * core::f64::consts::PI) {
                if let Some((prev_phase, _prev_shift, prev_width, snaps)) = plateau.take()
                    && prev_width > 0.0
                {
                    let scale = if self.scale_set {
                        self.scale
                    } else {
                        covering_scale(self.dt, prev_phase)?
                    };
                    for (chain, snap) in chains.iter_mut().zip(snaps) {
                        snap.restore(chain)?;
                    }
                    if settle_at_origin(chains, &origins, target, noise, self.thermal, scale)? {
                        return Ok(());
                    }
                }
                return Err(Error::Invalid(
                    "no phase kept the chain in support with the measured mean inside the tolerance",
                ));
            }
            fitted = false;
            restore_origins(chains, &origins);
        }
    }
}

fn phase_samples() -> usize {
    let two_se = 1.5 * MEAN_TOLERANCE;
    (2.0 / two_se).powi(2).ceil() as usize
}

fn step_left(error: &Error) -> bool {
    match error {
        Error::NonFinite => true,
        Error::Invalid(message) => *message == "the position is outside the support",
        _ => false,
    }
}

struct PhaseSnap {
    position: Vec<f64>,
    velocity: Vec<f64>,
    gradient: Vec<f64>,
    masses: Vec<f64>,
    phase: f64,
    auxiliaries: Vec<f64>,
    ready: bool,
}

impl PhaseSnap {
    fn capture(chain: &FrozenGle) -> Self {
        let mut auxiliaries = Vec::new();
        let ready = chain.gle.copy_auxiliaries(&mut auxiliaries);
        Self {
            position: chain.position.clone(),
            velocity: chain.velocity.clone(),
            gradient: chain.gradient.clone(),
            masses: chain.masses.clone(),
            phase: chain.phase,
            auxiliaries,
            ready,
        }
    }

    fn restore(self, chain: &mut FrozenGle) -> Result<()> {
        chain.install_masses(&self.masses)?;
        chain.position.copy_from_slice(&self.position);
        chain.velocity.copy_from_slice(&self.velocity);
        chain.gradient.copy_from_slice(&self.gradient);
        chain.phase = self.phase;
        chain.gle.restore_auxiliaries(&self.auxiliaries, self.ready);
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Probe {
    Stayed,
    LeftNow,
    LeftLater,
}

/// A few full-space steps. The slice check holds other coordinates still, so
/// it cannot see a mass that leaves the support. The chains are restored.
fn unpinned_probe<T, N>(
    chains: &mut [FrozenGle],
    target: &mut T,
    noise: &mut [&mut N],
    steps: usize,
) -> Result<Probe>
where
    T: Target + ?Sized,
    N: UnitNormal + ?Sized,
{
    let snaps: Vec<PhaseSnap> = chains.iter().map(PhaseSnap::capture).collect();
    let mut probe = Probe::Stayed;
    for step in 0..steps {
        for (chain, rng) in chains.iter_mut().zip(noise.iter_mut()) {
            match chain.step_gle(target, *rng) {
                Ok(()) => {}
                Err(error) if step_left(&error) => {
                    probe = if step == 0 {
                        Probe::LeftNow
                    } else {
                        Probe::LeftLater
                    };
                    break;
                }
                Err(error) => {
                    for (chain, snap) in chains.iter_mut().zip(snaps) {
                        snap.restore(chain)?;
                    }
                    return Err(error);
                }
            }
        }
        if probe != Probe::Stayed {
            break;
        }
    }
    for (chain, snap) in chains.iter_mut().zip(snaps) {
        snap.restore(chain)?;
    }
    Ok(probe)
}

/// Put every chain back on the measured origin with a fresh thermal velocity.
///
/// A sliced window zeros the held coordinates and the noise step then gives
/// them a full thermal velocity. Keeping that velocity would throw the next
/// unpinned step out of the support, so sampling starts from the origin.
fn settle_at_origin<T, N>(
    chains: &mut [FrozenGle],
    origins: &[(Vec<f64>, Vec<f64>, Vec<f64>)],
    target: &mut T,
    noise: &mut [&mut N],
    thermal: f64,
    scale: f64,
) -> Result<bool>
where
    T: Target + ?Sized,
    N: UnitNormal + ?Sized,
{
    // Sampling has to continue the state this run just survived. A fresh
    // velocity at the origin can be a dead end even after a short run that
    // left that origin has stayed inside.
    place_at_origin(chains, origins, target, noise, thermal, scale)?;
    for _ in 0..OPENING_STEPS {
        for (chain, rng) in chains.iter_mut().zip(noise.iter_mut()) {
            match chain.try_advance(target, *rng) {
                Ok(true) => {
                    if chain.explosive() {
                        restore_origins(chains, origins);
                        return Ok(false);
                    }
                }
                Ok(false) => {
                    // The unpinned run left the support. This phase is not safe
                    // to sample, even when a short sliced window looked clean.
                    restore_origins(chains, origins);
                    return Ok(false);
                }
                Err(error) => return Err(error),
            }
        }
    }
    Ok(true)
}

fn place_at_origin<T, N>(
    chains: &mut [FrozenGle],
    origins: &[(Vec<f64>, Vec<f64>, Vec<f64>)],
    target: &mut T,
    noise: &mut [&mut N],
    thermal: f64,
    scale: f64,
) -> Result<()>
where
    T: Target + ?Sized,
    N: UnitNormal + ?Sized,
{
    restore_origins(chains, origins);
    let dim = chains[0].position.len();
    for (chain, rng) in chains.iter_mut().zip(noise.iter_mut()) {
        for i in 0..dim {
            let draw = rng.unit_normal();
            chain.velocity[i] = (thermal / chain.masses[i]).sqrt() * draw;
        }
        chain.gle.install_smart_sampling(scale, dim)?;
        chain.evaluate(target)?;
    }
    Ok(())
}

fn restore_origins(chains: &mut [FrozenGle], origins: &[(Vec<f64>, Vec<f64>, Vec<f64>)]) {
    for (chain, (position, gradient, kappa)) in chains.iter_mut().zip(origins) {
        chain.position.copy_from_slice(position);
        chain.gradient.copy_from_slice(gradient);
        chain.kappa.copy_from_slice(kappa);
        chain.gle.restore_auxiliaries(&[], false);
    }
}

fn estimator_variance(estimator: &Estimator) -> Result<Vec<f64>> {
    let metric = estimator.metric()?;
    let dim = metric.dim();
    let mut basis = vec![0.0; dim];
    let mut image = vec![0.0; dim];
    let mut variance = vec![0.0; dim];
    for i in 0..dim {
        basis.fill(0.0);
        basis[i] = 1.0;
        metric.apply(&basis, &mut image)?;
        let value = image[i] * image[i];
        if !(value.is_finite() && value > 0.0) {
            return Err(Error::Invalid("the metric variance is not positive"));
        }
        variance[i] = value;
    }
    Ok(variance)
}

fn strongest_skew<T: Target + ?Sized>(
    chains: &mut [FrozenGle],
    target: &mut T,
) -> Result<(usize, usize, f64)> {
    let mut best = (0_usize, 0_usize, 0.0_f64);
    for (index, chain) in chains.iter_mut().enumerate() {
        for coord in 0..chain.position.len() {
            let kappa = chain.kappa[coord];
            if kappa <= 0.0 {
                continue;
            }
            let third = third_derivative(chain, target, coord)?;
            let skew = third.abs() / rgsafemath_core::pow_certified(kappa, 1.5);
            if skew > best.2 {
                best = (index, coord, skew);
            }
        }
    }
    Ok(best)
}

fn third_derivative<T: Target + ?Sized>(
    chain: &mut FrozenGle,
    target: &mut T,
    coord: usize,
) -> Result<f64> {
    let h = rgsafemath_core::cbrt_certified(f64::EPSILON) * (1.0 + chain.position[coord].abs());
    let base = chain.gradient[coord];
    let up = shifted_slope(chain, target, coord, h)?;
    let down = shifted_slope(chain, target, coord, -h)?;
    chain.evaluations = chain.evaluations.saturating_add(2);
    Ok((up - 2.0 * base + down) / (h * h))
}

fn shifted_slope<T: Target + ?Sized>(
    chain: &mut FrozenGle,
    target: &mut T,
    coord: usize,
    shift: f64,
) -> Result<f64> {
    chain.trial.copy_from_slice(&chain.position);
    chain.trial[coord] += shift;
    match target.evaluate(&chain.trial, &mut chain.trial_grad)? {
        Evaluation::Energy(_) => Ok(chain.trial_grad[coord]),
        Evaluation::Outside => Ok(chain.gradient[coord]),
        Evaluation::Exhausted => Err(Error::Exhausted),
    }
}

const SLICE_POINTS: usize = 129;

fn append_window(points: &mut Vec<f64>, center: f64, scale: f64) {
    let half = 12.0 * scale;
    let last = SLICE_POINTS as f64 - 1.0;
    for i in 0..SLICE_POINTS {
        points.push(center - half + 2.0 * half * (i as f64) / last);
    }
}

struct SliceQuery<'a> {
    base: &'a [f64],
    coord: usize,
    kappa: f64,
    thermal: f64,
    sample_mean: f64,
    sample_sd: f64,
    trial: &'a mut [f64],
    gradient: &'a mut [f64],
}

fn slice_moments<T: Target + ?Sized>(
    target: &mut T,
    query: SliceQuery<'_>,
) -> Result<(f64, f64, u64)> {
    let SliceQuery {
        base,
        coord,
        kappa,
        thermal,
        sample_mean,
        sample_sd,
        trial,
        gradient,
    } = query;
    if !(kappa > 0.0 && thermal > 0.0) {
        return Err(Error::Invalid("a slice needs positive curvature and kT"));
    }
    let local = (thermal / kappa).sqrt().max(1.0e-12);
    let anchor = base[coord];
    let mut points = Vec::with_capacity(SLICE_POINTS * 2);
    append_window(&mut points, anchor, local);
    if sample_mean.is_finite()
        && sample_sd.is_finite()
        && (sample_mean - anchor).abs() > 8.0 * local
    {
        append_window(&mut points, sample_mean, sample_sd.max(local));
    }
    points.sort_by(|left, right| left.total_cmp(right));
    points.dedup_by(|left, right| (*left - *right).abs() <= 1.0e-9 * local);
    let mut rows: Vec<(f64, f64)> = Vec::with_capacity(points.len());
    let mut floor = f64::INFINITY;
    let mut used = 0_u64;
    for q in points {
        trial.copy_from_slice(base);
        trial[coord] = q;
        used += 1;
        match target.evaluate(trial, gradient)? {
            Evaluation::Energy(value) if value.is_finite() => {
                floor = floor.min(value);
                rows.push((q, value));
            }
            Evaluation::Energy(_) => {}
            Evaluation::Outside => {}
            Evaluation::Exhausted => return Err(Error::Exhausted),
        }
    }
    if rows.is_empty() || !floor.is_finite() {
        return Err(Error::Invalid("the slice has no points in the support"));
    }
    let mut weight = 0.0;
    let mut mean = 0.0;
    let mut second = 0.0;
    for i in 0..rows.len() {
        let (q, energy) = rows[i];
        let left = if i == 0 { 0.0 } else { q - rows[i - 1].0 };
        let right = if i + 1 == rows.len() {
            0.0
        } else {
            rows[i + 1].0 - q
        };
        let dw = if rows.len() == 1 {
            1.0
        } else {
            0.5 * (left + right)
        };
        let w = dw * rgsafemath_core::exp_certified(-(energy - floor) / thermal);
        if !w.is_finite() {
            continue;
        }
        weight += w;
        mean += w * q;
        second += w * q * q;
    }
    if weight <= 0.0 {
        return Err(Error::Invalid("the slice has no points in the support"));
    }
    mean /= weight;
    second /= weight;
    let variance = (second - mean * mean).max(0.0);
    Ok((mean, variance.sqrt(), used))
}

/// Steps in one physical-friction time of the published drift.
///
/// The `(0, 0)` entry of the GLE4MD matrix is the friction on the physical
/// momentum (Ceriotti, Bussi and Parrinello, the drift `A`). One time
/// `1 / (A_00 * scale)` is the shortest equilibration on which that
/// friction acts.
///
/// # Errors
///
/// `scale` or `dt` is not finite and positive.
pub fn friction_steps(scale: f64, dt: f64) -> Result<usize> {
    if !scale.is_finite() || scale <= 0.0 || !dt.is_finite() || dt <= 0.0 {
        return Err(Error::Invalid(
            "friction time needs a positive scale and timestep",
        ));
    }
    let rate = SMART_SAMPLING_A_AU[0][0] * scale;
    let steps = (1.0 / (rate * dt)).ceil();
    if !steps.is_finite() || steps < 1.0 || steps > u32::MAX as f64 {
        return Err(Error::Invalid("friction time is outside the step counter"));
    }
    Ok(steps as usize)
}

/// Scale that puts `omega = phase / dt` inside the GLE4MD diagonal window.
///
/// Diagonal entries below `1e-6` are left out. They are numerical bath modes,
/// not the edges of the friction window. The scale is `omega` divided by the
/// geometric mean of the remaining diagonal rates, so the window covers
/// `omega` and is centered on it in the log.
///
/// # Errors
///
/// `dt` or `phase` is not finite and positive, or the scale is not finite.
pub fn covering_scale(dt: f64, phase: f64) -> Result<f64> {
    if !dt.is_finite() || dt <= 0.0 || !phase.is_finite() || phase <= 0.0 {
        return Err(Error::Invalid(
            "a frequency scale needs a positive timestep and phase",
        ));
    }
    let (slow, fast) = drift_band();
    let scale = (phase / dt) / (slow * fast).sqrt();
    if !scale.is_finite() || scale <= 0.0 {
        return Err(Error::Invalid("the drift scale is not finite"));
    }
    Ok(scale)
}

/// Slowest and fastest GLE4MD diagonal rates that are real friction.
fn drift_band() -> (f64, f64) {
    let mut slow = f64::MAX;
    let mut fast = 0.0_f64;
    for (index, row) in SMART_SAMPLING_A_AU.iter().enumerate() {
        let rate = row[index];
        if rate >= 1.0e-6 {
            slow = slow.min(rate);
            fast = fast.max(rate);
        }
    }
    (slow, fast)
}

/// Evaluations a default warmup is built to spend.
///
/// Each probe is two evaluations per coordinate. Each Newton pass may spend
/// eight line-search evaluations. Each equilibration step spends one.
#[must_use]
pub fn default_budget(dim: usize, probes: usize, equilibration: usize) -> u64 {
    let probe_evals = probes as u64 * 2 * dim as u64;
    let search = probes as u64 * LINE_SEARCH_HALVES as u64;
    probe_evals + search + equilibration as u64 + 1
}

/// Masses `kappa * (dt / phase)^2`, capped at condition `condition`.
///
/// A non-positive curvature takes the floor `m_max / condition`. When every
/// curvature is non-positive the masses are 1.
///
/// # Errors
///
/// A curvature is non-finite, or `dt`, `phase` or `condition` is not usable.
pub fn masses_from_curvature(
    kappa: &[f64],
    dt: f64,
    phase: f64,
    condition: f64,
) -> Result<Vec<f64>> {
    if !dt.is_finite() || dt <= 0.0 || !phase.is_finite() || phase <= 0.0 {
        return Err(Error::Invalid(
            "phase mass needs a positive timestep and phase",
        ));
    }
    if !condition.is_finite() || condition < 1.0 {
        return Err(Error::Invalid(
            "mass condition must be finite and at least 1",
        ));
    }
    if kappa.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFinite);
    }
    let mut max_k = 0.0;
    for value in kappa {
        if *value > max_k {
            max_k = *value;
        }
    }
    if max_k == 0.0 {
        return Ok(vec![1.0; kappa.len()]);
    }
    let floor = max_k / condition;
    let factor = (dt / phase) * (dt / phase);
    let mut masses = Vec::with_capacity(kappa.len());
    for value in kappa {
        let used = if *value > 0.0 {
            value.max(floor)
        } else {
            floor
        };
        let mass = used * factor;
        if !mass.is_finite() || mass <= 0.0 {
            return Err(Error::NonFinite);
        }
        masses.push(mass);
    }
    Ok(masses)
}

/// Replace masses and keep `velocity * sqrt(mass)`.
///
/// [`VelocityGle`] stores auxiliaries as mass-weighted momenta with variance
/// `kT`. They already match the preserved physical momentum, so they are
/// not rescaled.
///
/// # Errors
///
/// Lengths differ, a mass is not finite and positive, or a velocity is
/// non-finite.
pub fn replace_masses(velocity: &mut [f64], masses: &mut [f64], next: &[f64]) -> Result<()> {
    if velocity.len() != masses.len() || next.len() != masses.len() {
        return Err(Error::Dimension {
            expected: masses.len(),
            got: velocity.len().max(next.len()),
        });
    }
    for i in 0..masses.len() {
        if !next[i].is_finite() || next[i] <= 0.0 || !masses[i].is_finite() || masses[i] <= 0.0 {
            return Err(Error::Invalid("mass must be finite and positive"));
        }
        if !velocity[i].is_finite() {
            return Err(Error::NonFinite);
        }
        let scale = (masses[i] / next[i]).sqrt();
        if !scale.is_finite() {
            return Err(Error::NonFinite);
        }
        velocity[i] *= scale;
        masses[i] = next[i];
    }
    Ok(())
}

/// Scratch for [`diagonal_curvature`]. Every slice has the target dimension.
pub struct CurvatureBuffers<'a> {
    /// Diagonal written by the probe.
    pub hessian: &'a mut [f64],
    /// Displaced position, low side.
    pub low: &'a mut [f64],
    /// Displaced position, high side.
    pub high: &'a mut [f64],
    /// Gradient at the low side.
    pub low_grad: &'a mut [f64],
    /// Gradient at the high side.
    pub high_grad: &'a mut [f64],
}

/// Diagonal of `d²U/dq²`.
///
/// The spacing on coordinate `i` is machine epsilon to the one third times
/// a length. That length is `scale[i]` when `scale` is given, and
/// `1 + |q_i|` otherwise. Nocedal and Wright, Numerical Optimization,
/// recommend a second-derivative step of that order times a typical
/// magnitude. A side that leaves the support falls back to a one-sided
/// difference against `gradient`, and to zero when both sides fail.
/// A side that reports [`Evaluation::Exhausted`] stops the probe.
/// No later side is read. The return is the number of evaluations.
///
/// # Errors
///
/// Lengths differ, a scale is not positive, the position or the gradient
/// is non-finite. A side that reports [`Evaluation::Exhausted`] gives
/// [`Error::Exhausted`].
pub fn diagonal_curvature<T: Target + ?Sized>(
    target: &mut T,
    position: &[f64],
    gradient: &[f64],
    scale: Option<&[f64]>,
    buffers: &mut CurvatureBuffers<'_>,
) -> Result<u64> {
    let dim = position.len();
    if gradient.len() != dim
        || buffers.hessian.len() != dim
        || buffers.low.len() != dim
        || buffers.high.len() != dim
        || buffers.low_grad.len() != dim
        || buffers.high_grad.len() != dim
    {
        return Err(Error::Dimension {
            expected: dim,
            got: gradient.len(),
        });
    }
    if let Some(scale) = scale
        && (scale.len() != dim || !scale.iter().all(|value| value.is_finite() && *value > 0.0))
    {
        return Err(Error::Invalid(
            "a curvature scale must be finite and positive",
        ));
    }
    if position.iter().any(|value| !value.is_finite())
        || gradient.iter().any(|value| !value.is_finite())
    {
        return Err(Error::NonFinite);
    }
    let mut evals = 0u64;
    for i in 0..dim {
        let length = match scale {
            Some(row) => row[i],
            None => 1.0 + position[i].abs(),
        };
        let step = rgsafemath_core::cbrt_certified(f64::EPSILON) * length;
        buffers.low.copy_from_slice(position);
        buffers.high.copy_from_slice(position);
        buffers.low[i] -= step;
        buffers.high[i] += step;
        let plus =
            probe_side(target, buffers.high, buffers.high_grad)?.map(|()| buffers.high_grad[i]);
        let minus =
            probe_side(target, buffers.low, buffers.low_grad)?.map(|()| buffers.low_grad[i]);
        evals += 2;
        let slope = match (plus, minus) {
            (Some(up), Some(down)) => (up - down) / (2.0 * step),
            (Some(up), None) => (up - gradient[i]) / step,
            (None, Some(down)) => (gradient[i] - down) / step,
            (None, None) => 0.0,
        };
        buffers.hessian[i] = if slope.is_finite() && slope > 0.0 {
            slope
        } else {
            0.0
        };
    }
    Ok(evals)
}

fn probe_side<T: Target + ?Sized>(
    target: &mut T,
    position: &[f64],
    gradient: &mut [f64],
) -> Result<Option<()>> {
    match target.evaluate(position, gradient)? {
        Evaluation::Energy(value)
            if value.is_finite() && gradient.iter().all(|g| g.is_finite()) =>
        {
            Ok(Some(()))
        }
        Evaluation::Outside | Evaluation::Energy(_) => Ok(None),
        Evaluation::Exhausted => Err(Error::Exhausted),
    }
}

/// A generalized Langevin chain with fixed masses and a fixed timestep.
///
/// [`GlePlan::warm`] is the only constructor. [`Self::step`] does not read
/// a new mass or a new timestep.
#[derive(Clone, Debug)]
pub struct FrozenGle {
    position: Vec<f64>,
    velocity: Vec<f64>,
    masses: Vec<f64>,
    gradient: Vec<f64>,
    trial: Vec<f64>,
    trial_grad: Vec<f64>,
    kappa: Vec<f64>,
    next: Vec<f64>,
    low: Vec<f64>,
    high: Vec<f64>,
    glow: Vec<f64>,
    ghigh: Vec<f64>,
    /// Auxiliaries saved for one rejected warmup step.
    held: Vec<f64>,
    gle: VelocityGle,
    dt: f64,
    thermal: f64,
    phase: f64,
    evaluations: u64,
    budget: u64,
}

impl FrozenGle {
    /// Masses fixed at the end of the warmup.
    #[must_use]
    pub fn masses(&self) -> &[f64] {
        &self.masses
    }

    /// Timestep fixed at the end of the warmup.
    #[must_use]
    pub fn time_step(&self) -> f64 {
        self.dt
    }

    /// Phase `dt * omega` the masses were built for.
    #[must_use]
    pub fn phase(&self) -> f64 {
        self.phase
    }

    /// `kT` of the chain.
    #[must_use]
    pub fn thermal(&self) -> f64 {
        self.thermal
    }

    /// Current position.
    #[must_use]
    pub fn position(&self) -> &[f64] {
        &self.position
    }

    /// Target evaluations spent since the warmup started, including steps.
    #[must_use]
    pub fn evaluations(&self) -> u64 {
        self.evaluations
    }

    /// One split step. The O piece is the GLE4MD propagator.
    ///
    /// The gradient cached on the chain is the opening kick. The step
    /// evaluates the target once, at the close.
    ///
    /// # Errors
    ///
    /// The target leaves the support or a value becomes non-finite.
    pub fn step<T, N>(&mut self, target: &mut T, noise: &mut N) -> Result<()>
    where
        T: Target + ?Sized,
        N: UnitNormal + ?Sized,
    {
        self.step_gle(target, noise)
    }

    /// One warmup step that puts a rejected landing back where it started.
    ///
    /// `Ok(true)` is a completed step. `Ok(false)` left the support, was not
    /// finite, or was outside the thermal regime: position, velocity, gradient
    /// and auxiliaries are the pre-step state. The chain does not jump to an
    /// older position and does not draw a new velocity. Frozen sampling uses
    /// [`Self::step`], which does not copy that state and returns the error.
    ///
    /// # Errors
    ///
    /// The target reports a failure other than leaving the support, or the
    /// evaluation budget is spent.
    pub(crate) fn try_advance<T, N>(&mut self, target: &mut T, noise: &mut N) -> Result<bool>
    where
        T: Target + ?Sized,
        N: UnitNormal + ?Sized,
    {
        self.low.copy_from_slice(&self.position);
        self.high.copy_from_slice(&self.velocity);
        self.glow.copy_from_slice(&self.gradient);
        let ready = self.gle.copy_auxiliaries(&mut self.held);
        let failed = match self.step_gle(target, noise) {
            Ok(()) => self.explosive(),
            Err(error) if step_left(&error) => true,
            Err(error) => {
                self.position.copy_from_slice(&self.low);
                self.velocity.copy_from_slice(&self.high);
                self.gradient.copy_from_slice(&self.glow);
                self.gle.restore_auxiliaries(&self.held, ready);
                return Err(error);
            }
        };
        if !failed {
            return Ok(true);
        }
        self.position.copy_from_slice(&self.low);
        self.velocity.copy_from_slice(&self.high);
        self.gradient.copy_from_slice(&self.glow);
        self.gle.restore_auxiliaries(&self.held, ready);
        Ok(false)
    }

    /// `true` when a coordinate's kinetic energy, or the kick from its force,
    /// is far outside the thermal scale the mass was built for.
    fn explosive(&self) -> bool {
        self.velocity
            .iter()
            .zip(&self.masses)
            .zip(&self.gradient)
            .any(|((velocity, mass), force)| {
                if !(mass.is_finite() && *mass > 0.0) {
                    return true;
                }
                let kin = mass * velocity * velocity;
                let speed = (self.thermal / mass).sqrt();
                let kick = self.dt * force.abs() / mass;
                !kin.is_finite()
                    || kin > KINETIC_LIMIT * self.thermal
                    || !kick.is_finite()
                    || kick > KICK_LIMIT * speed
            })
    }

    fn install_masses(&mut self, desired: &[f64]) -> Result<()> {
        self.next.copy_from_slice(desired);
        replace_masses(&mut self.velocity, &mut self.masses, &self.next)
    }

    fn probe_fits(&self, dim: usize) -> bool {
        self.budget.saturating_sub(self.evaluations) >= 2 * dim as u64
    }

    fn raise_where_curvature_grew<T: Target + ?Sized>(
        &mut self,
        target: &mut T,
        dt: f64,
        phase: f64,
        condition: f64,
    ) -> Result<()> {
        self.probe(target)?;
        let raised = masses_from_curvature(&self.kappa, dt, phase, condition)?;
        for (slot, (grown, mass)) in self.next.iter_mut().zip(raised.iter().zip(&self.masses)) {
            *slot = if *grown > *mass { *grown } else { *mass };
        }
        replace_masses(&mut self.velocity, &mut self.masses, &self.next)
    }

    fn probe<T: Target + ?Sized>(&mut self, target: &mut T) -> Result<()> {
        let evals = {
            let mut buffers = CurvatureBuffers {
                hessian: &mut self.kappa,
                low: &mut self.low,
                high: &mut self.high,
                low_grad: &mut self.glow,
                high_grad: &mut self.ghigh,
            };
            diagonal_curvature(target, &self.position, &self.gradient, None, &mut buffers)?
        };
        self.evaluations += evals;
        self.evaluate(target)
    }

    fn evaluate<T: Target + ?Sized>(&mut self, target: &mut T) -> Result<()> {
        self.evaluations += 1;
        match target.evaluate(&self.position, &mut self.gradient)? {
            Evaluation::Energy(value) if value.is_finite() => Ok(()),
            Evaluation::Energy(_) => Err(Error::NonFinite),
            Evaluation::Outside => Err(Error::Invalid("the position is outside the support")),
            Evaluation::Exhausted => Err(Error::Exhausted),
        }
    }

    fn newton_once<T: Target + ?Sized>(&mut self, target: &mut T) -> Result<()> {
        self.probe(target)?;
        let dim = self.position.len();
        let mut slope = 0.0;
        let mut step_sq = 0.0;
        let mut scale_sq = 0.0;
        for i in 0..dim {
            let length = 1.0 + self.position[i].abs();
            scale_sq += length * length;
            if self.kappa[i] > 0.0 {
                let direction = -self.gradient[i] / self.kappa[i];
                self.next[i] = direction;
                slope += self.gradient[i] * direction;
                step_sq += direction * direction;
            } else {
                self.next[i] = 0.0;
            }
        }
        let scale = (scale_sq / dim as f64).sqrt();
        if step_sq.sqrt() <= NEWTON_FRACTION * scale || !slope.is_sign_negative() {
            return Ok(());
        }
        let energy = match target.evaluate(&self.position, &mut self.gradient)? {
            Evaluation::Energy(value) if value.is_finite() => value,
            Evaluation::Exhausted => return Err(Error::Exhausted),
            _ => return Ok(()),
        };
        self.evaluations += 1;
        let mut alpha = 1.0;
        for _ in 0..LINE_SEARCH_HALVES {
            if self.evaluations >= self.budget {
                break;
            }
            for i in 0..dim {
                self.trial[i] = self.position[i] + alpha * self.next[i];
            }
            self.evaluations += 1;
            match target.evaluate(&self.trial, &mut self.trial_grad)? {
                Evaluation::Energy(next)
                    if next.is_finite() && next <= energy + ARMIJO * alpha * slope =>
                {
                    self.position.copy_from_slice(&self.trial);
                    self.gradient.copy_from_slice(&self.trial_grad);
                    break;
                }
                Evaluation::Exhausted => return Err(Error::Exhausted),
                _ => alpha *= 0.5,
            }
        }
        Ok(())
    }

    fn step_gle<T, N>(&mut self, target: &mut T, noise: &mut N) -> Result<()>
    where
        T: Target + ?Sized,
        N: UnitNormal + ?Sized,
    {
        let half = 0.5 * self.dt;
        for component in &mut self.gradient {
            *component = -*component;
        }
        kick_diagonal(&mut self.velocity, &self.gradient, &self.masses, half)?;
        for component in &mut self.gradient {
            *component = -*component;
        }
        drift(&mut self.position, &self.velocity, half)?;
        self.gle.apply_in_place(
            &mut self.velocity,
            &self.masses,
            noise,
            self.thermal,
            self.dt,
        )?;
        drift(&mut self.position, &self.velocity, half)?;
        self.evaluate(target)?;
        for component in &mut self.gradient {
            *component = -*component;
        }
        kick_diagonal(&mut self.velocity, &self.gradient, &self.masses, half)?;
        for component in &mut self.gradient {
            *component = -*component;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;

    struct Harmonic {
        kappa: Vec<f64>,
    }

    impl Target for Harmonic {
        fn dim(&self) -> usize {
            self.kappa.len()
        }

        fn evaluate(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<Evaluation> {
            let mut energy = 0.0;
            for ((q, k), g) in position.iter().zip(&self.kappa).zip(gradient.iter_mut()) {
                energy += 0.5 * k * q * q;
                *g = k * q;
            }
            Ok(Evaluation::Energy(energy))
        }
    }

    /// Harmonic calls, then [`Evaluation::Exhausted`].
    struct Until {
        left: u32,
        calls: u32,
    }

    impl Target for Until {
        fn dim(&self) -> usize {
            2
        }

        fn evaluate(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<Evaluation> {
            self.calls += 1;
            if self.calls > self.left {
                return Ok(Evaluation::Exhausted);
            }
            gradient[0] = position[0];
            gradient[1] = 4.0 * position[1];
            Ok(Evaluation::Energy(
                0.5 * position[0] * position[0] + 2.0 * position[1] * position[1],
            ))
        }
    }

    fn stop(left: u32) -> Until {
        Until { left, calls: 0 }
    }

    #[test]
    fn either_side_of_a_spent_probe_stops() {
        let position = [0.4, -0.2];
        let gradient = [0.4, -0.8];
        for left in [0, 1] {
            let mut target = stop(left);
            let mut hessian = [0.0; 2];
            let mut low = [0.0; 2];
            let mut high = [0.0; 2];
            let mut low_grad = [0.0; 2];
            let mut high_grad = [0.0; 2];
            let mut buffers = CurvatureBuffers {
                hessian: &mut hessian,
                low: &mut low,
                high: &mut high,
                low_grad: &mut low_grad,
                high_grad: &mut high_grad,
            };
            let err = diagonal_curvature(&mut target, &position, &gradient, None, &mut buffers)
                .expect_err("spent");
            assert!(matches!(err, Error::Exhausted), "{err:?}");
            assert_eq!(target.calls, left + 1);
        }
    }

    fn one_warm(plan: &GlePlan, left: u32) -> (Result<FrozenGle>, u32) {
        let mut target = stop(left);
        let mut rng = StdRng::seed_from_u64(3);
        let result = plan.warm(&[0.7, -0.4], &mut target, &mut rng);
        (result, target.calls)
    }

    #[test]
    fn every_short_warmup_budget_is_exhausted() {
        let plain = GlePlan::new(0.05, 1.0).expect("plan");
        let pinned = plain
            .clone()
            .with_phase(0.4)
            .expect("phase")
            .with_equilibration(4);
        for plan in [&plain, &pinned] {
            let (full, spent) = one_warm(plan, u32::MAX);
            full.expect("full budget");
            for left in 0..spent {
                let (result, calls) = one_warm(plan, left);
                assert!(
                    matches!(result, Err(Error::Exhausted)),
                    "{left}: {result:?}"
                );
                assert_eq!(calls, left + 1, "{left}");
            }
            one_warm(plan, spent).0.expect("exact budget");
        }
    }

    #[test]
    fn a_spent_slice_is_exhausted() {
        let mut target = stop(0);
        let (mut trial, mut gradient) = ([0.0; 2], [0.0; 2]);
        let err = slice_moments(
            &mut target,
            SliceQuery {
                base: &[0.2, 0.0],
                coord: 0,
                kappa: 1.0,
                thermal: 1.0,
                sample_mean: 0.0,
                sample_sd: 0.1,
                trial: &mut trial,
                gradient: &mut gradient,
            },
        )
        .expect_err("spent");
        assert!(matches!(err, Error::Exhausted), "{err:?}");
        assert_eq!(target.calls, 1);
    }

    /// `U = cosh(lambda q) / lambda^2`. Curvature at 0 is 1 and grows as `cosh`.
    struct Growing {
        lambda: f64,
    }

    impl Target for Growing {
        fn dim(&self) -> usize {
            1
        }

        fn evaluate(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<Evaluation> {
            let x = self.lambda * position[0];
            let energy = x.cosh() / (self.lambda * self.lambda);
            gradient[0] = x.sinh() / self.lambda;
            if !energy.is_finite() || !gradient[0].is_finite() {
                return Err(Error::NonFinite);
            }
            Ok(Evaluation::Energy(energy))
        }
    }

    fn unit_scale() -> f64 {
        1.0 / SMART_SAMPLING_A_AU[0][0]
    }

    fn plan(phase: f64) -> GlePlan {
        GlePlan::new(0.05, 1.0)
            .unwrap()
            .with_scale(unit_scale())
            .unwrap()
            .with_phase(phase)
            .unwrap()
            .with_probes(1)
            .unwrap()
            .with_equilibration(0)
    }

    fn sample_variance(kappa: f64, phase: f64, chains: usize, steps: usize) -> (f64, f64) {
        let mut chain_var = Vec::new();
        for seed in 0..chains {
            let mut target = Harmonic { kappa: vec![kappa] };
            let mut rng = StdRng::seed_from_u64(100 + seed as u64);
            let mut frozen = plan(phase)
                .warm(&[0.0], &mut target, &mut rng)
                .expect("warm");
            for _ in 0..500 {
                frozen.step(&mut target, &mut rng).unwrap();
            }
            let mut total = 0.0;
            for _ in 0..steps {
                frozen.step(&mut target, &mut rng).unwrap();
                let q = frozen.position()[0];
                total += q * q;
            }
            chain_var.push(total / steps as f64);
        }
        let mean = chain_var.iter().sum::<f64>() / chains as f64;
        let se = (chain_var
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / (chains as f64 - 1.0)
            / chains as f64)
            .sqrt();
        (mean, se)
    }

    #[test]
    fn phase_matches_the_measured_bias() {
        let (variance, se) = sample_variance(1.0, PHASE, 8, 6_000);
        assert!((variance - 1.0).abs() < 0.05, "variance {variance} se {se}");
        assert!(se < 0.04, "se {se}");
        let mut target = Harmonic { kappa: vec![1.0] };
        let mut rng = StdRng::seed_from_u64(3);
        let mut frozen = plan(2.0).warm(&[0.1], &mut target, &mut rng).unwrap();
        let mut blew = false;
        let mut square = 0.0;
        for _ in 0..2_000 {
            if frozen.step(&mut target, &mut rng).is_err() {
                blew = true;
                break;
            }
            square += frozen.position()[0].powi(2);
        }
        assert!(blew || square / 2_000.0 > 5.0);
    }

    #[test]
    fn masses_follow_curvature_in_both_directions() {
        let masses = masses_from_curvature(&[1.0, 1.0e4], 0.05, 0.5, 1.0e6).unwrap();
        let expected = (0.05_f64 / 0.5).powi(2);
        assert!((masses[0] - expected).abs() < 1e-12);
        assert!((masses[1] - 1.0e4 * expected).abs() < 1e-9);
        assert!(masses[0] < 1.0);
        let capped = masses_from_curvature(&[1.0, 1.0e9], 0.05, 0.5, 1.0e6).unwrap();
        assert!((capped[1] / capped[0] - 1.0e6).abs() / 1.0e6 < 1e-12);
    }

    #[test]
    fn a_stiff_harmonic_matches_its_moments() {
        let kappa = [1.0, 1.0e4];
        let mut target = Harmonic {
            kappa: kappa.to_vec(),
        };
        let plan = GlePlan::new(0.05, 1.0)
            .unwrap()
            .with_scale(unit_scale())
            .unwrap()
            .with_probes(1)
            .unwrap()
            .with_equilibration(20);
        let mut rng = StdRng::seed_from_u64(7);
        let mut frozen = plan.warm(&[0.0, 0.0], &mut target, &mut rng).unwrap();
        let mass_bits: Vec<u64> = frozen.masses().iter().map(|m| m.to_bits()).collect();
        assert!((frozen.masses()[1] / frozen.masses()[0] - 1.0e4).abs() < 1.0);
        for _ in 0..400 {
            frozen.step(&mut target, &mut rng).unwrap();
        }
        let mut sum = [0.0; 2];
        let mut square = [0.0; 2];
        let batches = 16;
        let per = 500;
        let mut batch_var = vec![[0.0; 2]; batches];
        for row in &mut batch_var {
            let mut local_sum = [0.0; 2];
            let mut local_sq = [0.0; 2];
            for _ in 0..per {
                frozen.step(&mut target, &mut rng).unwrap();
                for i in 0..2 {
                    let q = frozen.position()[i];
                    local_sum[i] += q;
                    local_sq[i] += q * q;
                }
            }
            for i in 0..2 {
                sum[i] += local_sum[i];
                square[i] += local_sq[i];
                let mean = local_sum[i] / per as f64;
                row[i] = local_sq[i] / per as f64 - mean * mean;
            }
        }
        let n = (batches * per) as f64;
        for i in 0..2 {
            let mean = sum[i] / n;
            let variance = square[i] / n - mean * mean;
            let truth = 1.0 / kappa[i];
            let var_mean = batch_var.iter().map(|row| row[i]).sum::<f64>() / batches as f64;
            let var_se = (batch_var
                .iter()
                .map(|row| (row[i] - var_mean).powi(2))
                .sum::<f64>()
                / (batches as f64 - 1.0)
                / batches as f64)
                .sqrt();
            assert!(
                (variance - truth).abs() < 4.0 * var_se.max(1e-6),
                "coordinate {i} variance {variance} truth {truth} se {var_se}"
            );
            assert!(var_se < 0.25 * truth);
            assert!(mean.abs() < 4.0 * (truth / n).sqrt() * 4.0);
        }
        assert_eq!(
            mass_bits,
            frozen
                .masses()
                .iter()
                .map(|m| m.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(frozen.time_step().to_bits(), 0.05_f64.to_bits());
    }

    #[test]
    fn growing_curvature_matches_its_moments() {
        let lambda = 0.3;
        let (truth_mean, truth_var) = growing_truth(lambda);
        let mut target = Growing { lambda };
        let plan = GlePlan::new(0.05, 1.0)
            .unwrap()
            .with_scale(unit_scale())
            .unwrap()
            .with_probes(4)
            .unwrap()
            .with_equilibration(50);
        let mut rng = StdRng::seed_from_u64(11);
        let mut frozen = plan.warm(&[0.0], &mut target, &mut rng).unwrap();
        let mode_mass = (0.05_f64 / PHASE).powi(2);
        let mut far = Growing { lambda: 1.0 };
        let far_plan = GlePlan::new(0.05, 1.0)
            .unwrap()
            .with_scale(unit_scale())
            .unwrap()
            .with_probes(1)
            .unwrap()
            .with_equilibration(0);
        let mut far_rng = StdRng::seed_from_u64(5);
        let far_chain = far_plan.warm(&[2.0], &mut far, &mut far_rng).unwrap();
        assert!(far_chain.masses()[0] > 3.0 * mode_mass);
        for _ in 0..500 {
            frozen.step(&mut target, &mut rng).unwrap();
        }
        let batches = 16;
        let per = 400;
        let mut sum = 0.0;
        let mut square = 0.0;
        let mut batch_mean = vec![0.0; batches];
        let mut batch_var = vec![0.0; batches];
        for batch in 0..batches {
            let mut local_sum = 0.0;
            let mut local_sq = 0.0;
            for _ in 0..per {
                frozen.step(&mut target, &mut rng).unwrap();
                let q = frozen.position()[0];
                local_sum += q;
                local_sq += q * q;
            }
            sum += local_sum;
            square += local_sq;
            let mean = local_sum / per as f64;
            batch_mean[batch] = mean;
            batch_var[batch] = local_sq / per as f64 - mean * mean;
        }
        let n = (batches * per) as f64;
        let mean = sum / n;
        let variance = square / n - mean * mean;
        let mean_se = batch_se(&batch_mean);
        let var_se = batch_se(&batch_var);
        assert!((mean - truth_mean).abs() < 4.0 * mean_se.max(1e-4));
        assert!((variance - truth_var).abs() < 4.0 * var_se.max(1e-4));
        assert!(var_se < 0.25 * truth_var);
    }

    #[test]
    fn rescaling_a_coordinate_leaves_the_reduced_trajectory() {
        let soft = reduced_run(1.0);
        let stiff = reduced_run(1.0e6);
        for (left, right) in soft.iter().zip(&stiff) {
            assert!((left - right).abs() < 1e-6, "{left} {right}");
        }
    }

    fn reduced_run(kappa: f64) -> Vec<f64> {
        let mut target = Harmonic { kappa: vec![kappa] };
        let plan = GlePlan::new(0.05, 1.0)
            .unwrap()
            .with_scale(unit_scale())
            .unwrap()
            .with_probes(1)
            .unwrap()
            .with_equilibration(0);
        let mut rng = StdRng::seed_from_u64(7);
        let mut frozen = plan.warm(&[0.0], &mut target, &mut rng).unwrap();
        let mut out = Vec::new();
        for _ in 0..200 {
            frozen.step(&mut target, &mut rng).unwrap();
            out.push(frozen.position()[0] * kappa.sqrt());
        }
        out
    }

    fn batch_se(values: &[f64]) -> f64 {
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let var = values
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / (n - 1.0);
        (var / n).sqrt()
    }

    fn growing_truth(lambda: f64) -> (f64, f64) {
        let n = 4_000;
        let lo = -4.0;
        let hi = 4.0;
        let h = (hi - lo) / n as f64;
        let mut weight = 0.0;
        let mut mean = 0.0;
        let mut square = 0.0;
        for i in 0..=n {
            let q = lo + i as f64 * h;
            let coeff = if i == 0 || i == n {
                1.0
            } else if i % 2 == 0 {
                2.0
            } else {
                4.0
            };
            let u = (lambda * q).cosh() / (lambda * lambda);
            let w = coeff * (-u).exp();
            weight += w;
            mean += w * q;
            square += w * q * q;
        }
        (mean / weight, square / weight - (mean / weight).powi(2))
    }

    struct Tape {
        values: Vec<f64>,
        at: usize,
    }

    impl crate::momentum::UnitNormal for Tape {
        fn unit_normal(&mut self) -> f64 {
            let value = self.values[self.at];
            self.at += 1;
            value
        }
    }

    /// `U = q + exp(-q)`. The standard Gumbel mean is Euler's constant.
    struct Gumbel;

    impl Target for Gumbel {
        fn dim(&self) -> usize {
            1
        }

        fn evaluate(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<Evaluation> {
            let q = position[0];
            let tail = (-q).exp();
            gradient[0] = 1.0 - tail;
            Ok(Evaluation::Energy(q + tail))
        }
    }

    fn plant(chain: &mut FrozenGle, state: &[f64], kappa: f64) {
        chain.position[0] = state[0];
        chain.velocity[0] = state[1];
        chain.gradient[0] = kappa * state[0];
        chain.gle.test_set_auxiliaries(&state[2..], true);
    }

    fn harvest(chain: &FrozenGle) -> Vec<f64> {
        let mut state = vec![chain.position[0], chain.velocity[0]];
        state.extend_from_slice(chain.gle.test_auxiliaries());
        state
    }

    fn exact_variance(kappa: f64, phase: f64) -> f64 {
        let mut target = Harmonic { kappa: vec![kappa] };
        let plan = GlePlan::new(0.05, 1.0)
            .unwrap()
            .with_phase(phase)
            .unwrap()
            .with_scale(covering_scale(0.05, phase).unwrap())
            .unwrap()
            .with_probes(1)
            .unwrap()
            .with_equilibration(0);
        let mut rng = StdRng::seed_from_u64(1);
        let mut chain = plan.warm(&[0.0], &mut target, &mut rng).unwrap();
        let naux = chain.gle.test_auxiliaries().len();
        let nstate = 2 + naux;
        let zero = vec![0.0; nstate];
        plant(&mut chain, &zero, kappa);
        let mut counter = Tape {
            values: vec![0.0; 64],
            at: 0,
        };
        chain.step(&mut target, &mut counter).unwrap();
        let nnoise = counter.at;
        let mut columns = vec![vec![0.0; nstate]; nstate];
        for column in 0..nstate {
            let mut state = vec![0.0; nstate];
            state[column] = 1.0;
            plant(&mut chain, &state, kappa);
            let mut tape = Tape {
                values: vec![0.0; nnoise],
                at: 0,
            };
            chain.step(&mut target, &mut tape).unwrap();
            columns[column] = harvest(&chain);
        }
        let mut noise_cols = vec![vec![0.0; nstate]; nnoise];
        for column in 0..nnoise {
            plant(&mut chain, &zero, kappa);
            let mut values = vec![0.0; nnoise];
            values[column] = 1.0;
            let mut tape = Tape { values, at: 0 };
            chain.step(&mut target, &mut tape).unwrap();
            noise_cols[column] = harvest(&chain);
        }
        let n2 = nstate * nstate;
        let mut matrix = vec![0.0; n2 * n2];
        let mut rhs = vec![0.0; n2];
        for i in 0..nstate {
            for j in 0..nstate {
                let row = i * nstate + j;
                let mut noise = 0.0;
                for column in &noise_cols {
                    noise += column[i] * column[j];
                }
                rhs[row] = noise;
                for k in 0..nstate {
                    for l in 0..nstate {
                        let col = k * nstate + l;
                        matrix[row * n2 + col] -= columns[k][i] * columns[l][j];
                    }
                }
                matrix[row * n2 + row] += 1.0;
            }
        }
        for col in 0..n2 {
            let mut pivot = col;
            let mut best = matrix[col * n2 + col].abs();
            for row in (col + 1)..n2 {
                let value = matrix[row * n2 + col].abs();
                if value > best {
                    best = value;
                    pivot = row;
                }
            }
            if pivot != col {
                for k in col..n2 {
                    matrix.swap(col * n2 + k, pivot * n2 + k);
                }
                rhs.swap(col, pivot);
            }
            let diag = matrix[col * n2 + col];
            for row in (col + 1)..n2 {
                let factor = matrix[row * n2 + col] / diag;
                for k in col..n2 {
                    matrix[row * n2 + k] -= factor * matrix[col * n2 + k];
                }
                rhs[row] -= factor * rhs[col];
            }
        }
        let mut cov = vec![0.0; n2];
        for row in (0..n2).rev() {
            let mut acc = rhs[row];
            for k in (row + 1)..n2 {
                acc -= matrix[row * n2 + k] * cov[k];
            }
            cov[row] = acc / matrix[row * n2 + row];
        }
        cov[0]
    }

    #[test]
    fn the_linear_step_matches_unequal_masses() {
        for kappa in [1.0_f64, 100.0] {
            let variance = exact_variance(kappa, 0.2);
            let truth = 1.0 / kappa;
            assert!(
                (variance - truth).abs() / truth < 1.0e-8,
                "kappa {kappa} variance {variance} truth {truth}"
            );
        }
    }

    struct NarrowWell;

    impl Target for NarrowWell {
        fn dim(&self) -> usize {
            1
        }

        fn evaluate(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<Evaluation> {
            let kappa = 1.0e4;
            gradient[0] = kappa * position[0];
            Ok(Evaluation::Energy(0.5 * kappa * position[0] * position[0]))
        }
    }

    #[test]
    fn a_narrow_slice_keeps_its_mean_when_the_sample_is_far() {
        let mut target = NarrowWell;
        let mut trial = vec![0.0];
        let mut gradient = vec![0.0];
        let (mean, width, used) = slice_moments(
            &mut target,
            SliceQuery {
                base: &[0.0],
                coord: 0,
                kappa: 1.0e4,
                thermal: 1.0,
                sample_mean: 2.0,
                sample_sd: 1.0,
                trial: &mut trial,
                gradient: &mut gradient,
            },
        )
        .unwrap();
        assert!(used >= SLICE_POINTS as u64, "used {used}");
        assert!(mean.abs() < 1.0e-3, "mean {mean}");
        assert!((width - 0.01).abs() < 1.0e-3, "width {width}");
    }

    struct Wall;

    impl Target for Wall {
        fn dim(&self) -> usize {
            1
        }

        fn evaluate(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<Evaluation> {
            if position[0].abs() > 0.2 {
                return Ok(Evaluation::Outside);
            }
            gradient[0] = position[0];
            Ok(Evaluation::Energy(0.5 * position[0] * position[0]))
        }
    }

    #[test]
    fn a_harmonic_warmup_spends_the_probes() {
        let mut target = Harmonic { kappa: vec![1.0] };
        let plan = GlePlan::new(0.05, 1.0).unwrap();
        let mut rng = StdRng::seed_from_u64(1);
        let frozen = plan.warm(&[0.0], &mut target, &mut rng).unwrap();
        assert!(frozen.evaluations() < 40, "evals {}", frozen.evaluations());
        assert!((frozen.phase() - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn a_rejected_step_restores_the_position() {
        let mut target = Wall;
        let plan = GlePlan::new(0.05, 1.0)
            .unwrap()
            .with_phase(0.2)
            .unwrap()
            .with_equilibration(0);
        let mut rng = StdRng::seed_from_u64(1);
        let mut frozen = plan.warm(&[0.0], &mut target, &mut rng).unwrap();
        frozen.velocity[0] = 20.0;
        let advanced = frozen.try_advance(&mut target, &mut rng).unwrap();
        assert!(!advanced);
        assert_eq!(frozen.position()[0], 0.0);
    }

    #[test]
    fn a_large_phase_biases_the_skewed_mean() {
        let phase = 1.0;
        let mut target = Gumbel;
        let plan = GlePlan::new(0.05, 1.0)
            .unwrap()
            .with_phase(phase)
            .unwrap()
            .with_scale(covering_scale(0.05, phase).unwrap())
            .unwrap()
            .with_probes(1)
            .unwrap()
            .with_equilibration(0);
        let mut rng = StdRng::seed_from_u64(4);
        let mut frozen = plan.warm(&[0.0], &mut target, &mut rng).unwrap();
        let mut square = 0.0;
        let steps = 2_000;
        for _ in 0..steps {
            if frozen.step(&mut target, &mut rng).is_err() {
                return;
            }
            square += frozen.position()[0].powi(2);
        }
        let second = square / steps as f64;
        assert!(
            second > 5.0,
            "phase 1 stayed near equilibrium, second moment {second}"
        );
    }

    #[test]
    fn the_default_phase_keeps_the_skewed_mean() {
        let mut target = Gumbel;
        let plan = GlePlan::new(0.05, 1.0)
            .unwrap()
            .with_budget(200_000)
            .unwrap();
        let mut rng = StdRng::seed_from_u64(4);
        let mut frozen = plan.warm(&[0.0], &mut target, &mut rng).unwrap();
        let phase = frozen.phase();
        assert!(phase < 0.8, "phase {phase}");
        for _ in 0..2_000 {
            frozen.step(&mut target, &mut rng).unwrap();
        }
        let mut sum = 0.0;
        let steps = 20_000;
        for _ in 0..steps {
            frozen.step(&mut target, &mut rng).unwrap();
            sum += frozen.position()[0];
        }
        let mean = sum / steps as f64;
        let truth = 0.5772156649015329;
        assert!((mean - truth).abs() < 0.08, "phase {phase} mean {mean}");
        let mass_before = frozen.masses()[0].to_bits();
        let step_before = frozen.time_step().to_bits();
        frozen.step(&mut target, &mut rng).unwrap();
        assert_eq!(frozen.masses()[0].to_bits(), mass_before);
        assert_eq!(frozen.time_step().to_bits(), step_before);
    }

    #[test]
    fn shared_chains_keep_one_mass_and_one_phase() {
        let mut target = Gumbel;
        let plan = GlePlan::new(0.05, 1.0)
            .unwrap()
            .with_budget(200_000)
            .unwrap();
        let mut noise = [StdRng::seed_from_u64(11), StdRng::seed_from_u64(12)];
        let mut chains = plan
            .warm_shared(&[&[0.0], &[0.2]], &mut target, &mut noise)
            .unwrap();
        assert!(chains[0].phase() < 0.8);
        assert_eq!(chains[0].phase().to_bits(), chains[1].phase().to_bits());
        assert_eq!(
            chains[0].masses()[0].to_bits(),
            chains[1].masses()[0].to_bits()
        );
        let phase = chains[0].phase();
        let mut sum = 0.0;
        let steps = 4_000.0;
        for _ in 0..4_000 {
            chains[0].step(&mut target, &mut noise[0]).unwrap();
            sum += chains[0].position()[0];
        }
        let mean = sum / steps;
        assert!(
            (mean - 0.5772156649015329).abs() < 0.12,
            "phase {phase} mean {mean}"
        );
    }
}
