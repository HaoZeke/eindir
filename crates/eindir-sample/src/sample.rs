//! Warmup, then a frozen kernel, across one or more chains.
//!
//! Chains take their transitions together. Adaptation is applied afterwards,
//! in chain order. The default warmup is 1000 trajectories per chain, which
//! is Stan's warmup length. A caller can instead set a gradient budget.
//! The default window schedule is Stan's. A caller can pass two metric
//! shares and a step-only tail. The step adapts on every transition. The
//! metric is estimated only inside a slow window and written when that
//! window closes. A frozen sampler has no way to keep learning.

use rand::Rng;

use crate::adapt::{DualAverage, STAN_TARGET_ACCEPT};
use crate::constraint::{Constraint, Tangent};
use crate::error::Error;
use crate::hmc::{Chain, DEFAULT_TREE_DEPTH, Drawing, Kernel, NutsConfig, Setup};
use crate::metric::{Estimator, EstimatorKind, Metric};
use crate::target::Target;
use crate::warmup::{WindowMarkers, WindowShape};

/// Sampling transitions between kept draws of [`SamplePlan::standard`].
///
/// The default kernel is the no-U-turn sampler, so the plan keeps every
/// transition. [`stride_for_budget`] turns a gradient budget, a draw limit,
/// and the evaluations in one transition into a thinning stride, rounded up.
pub const DEFAULT_STRIDE: usize = 1;

/// Seed for one chain.
///
/// SplitMix64 (Steele, Lea and Flood, OOPSLA 2014) mixes `seed` with the
/// chain index. Adding the index and stopping there leaves the generator
/// keys of neighboring chains almost the same.
#[must_use]
pub fn chain_seed(seed: u64, chain: u64) -> u64 {
    let mut mixed = seed.wrapping_add(chain.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^ (mixed >> 31)
}

/// Transitions between kept draws so a gradient budget can hold `draws`.
///
/// One transition spends `per_transition` gradient evaluations. The stride
/// is rounded up, so `draws * stride * per_transition` is at least the
/// budget. A budget of 1_000_000 gradients, 4000 draws and 15 evaluations
/// returns 17. A budget smaller than one full round still returns 1.
#[must_use]
pub fn stride_for_budget(gradients: u64, draws: u64, per_transition: u64) -> usize {
    let each = per_transition.max(1);
    let need = draws.saturating_mul(each);
    if need == 0 || gradients == 0 {
        return 1;
    }
    let stride = gradients.div_ceil(need);
    usize::try_from(stride).unwrap_or(usize::MAX).max(1)
}

/// Keep the even indices of `store` and drop the rest.
///
/// Index 0 stays. Call this when each element is one draw. A packed chain
/// of several columns uses [`thin_every_other`], so a dropped index is a
/// draw and not a coordinate.
pub fn drop_every_other<T>(store: &mut Vec<T>) {
    if store.len() < 2 {
        return;
    }
    let mut write = 0usize;
    for read in (0..store.len()).step_by(2) {
        if write != read {
            store.swap(write, read);
        }
        write += 1;
    }
    store.truncate(write);
}

/// What to do with the draw from one sampling transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    /// Leave the store as it is.
    Skip,
    /// Append this draw.
    Store,
    /// Drop every other stored draw, then append this one.
    HalveThenStore,
}

/// Which sampling transitions are stored.
///
/// [`Self::advance`] moves the transition index, the stride and the stored
/// count. Progressive thinning doubles the stride when the store is full.
/// It has no gradient budget of its own: [`sample`] refuses a progressive
/// plan that never set [`SamplePlan::with_sample_budget`].
#[derive(Clone, Debug)]
pub struct DrawSchedule {
    capacity: usize,
    stride: usize,
    index: usize,
    stored: usize,
    progressive: bool,
}

impl DrawSchedule {
    /// Keep every `stride` transition, and stop after `capacity` draws.
    ///
    /// A capacity of zero stores nothing. A stride of zero is read as 1.
    #[must_use]
    pub fn fixed(capacity: usize, stride: usize) -> Self {
        Self {
            capacity,
            stride: stride.max(1),
            index: 0,
            stored: 0,
            progressive: false,
        }
    }

    /// Stride 1, doubling when `capacity` draws are already stored.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `capacity` is below 2. Halving a single slot
    /// cannot free room for the draw that filled it.
    pub fn progressive(capacity: usize) -> Result<Self, Error> {
        if capacity < 2 {
            return Err(Error::Invalid(
                "progressive thinning needs at least two draws",
            ));
        }
        Ok(Self {
            capacity,
            stride: 1,
            index: 0,
            stored: 0,
            progressive: true,
        })
    }

    /// Draws stored so far.
    #[must_use]
    pub fn stored(&self) -> usize {
        self.stored
    }

    /// Transitions between stored draws.
    #[must_use]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Decide this transition and move to the next one.
    ///
    /// Progressive thinning doubles the stride when the store is full and
    /// this index lies on that doubled stride. The older draws are thinned
    /// and this one is kept. An index between those marks is skipped, and
    /// the store stays full until the next aligned index.
    pub fn advance(&mut self) -> Keep {
        let index = self.index;
        self.index += 1;
        let on_stride = if self.progressive {
            index.is_multiple_of(self.stride)
        } else {
            (index + 1).is_multiple_of(self.stride)
        };
        if !on_stride || (self.stored >= self.capacity && !self.progressive) {
            return Keep::Skip;
        }
        if self.progressive && self.stored >= self.capacity {
            let next = self.stride.saturating_mul(2).max(2);
            if !index.is_multiple_of(next) {
                return Keep::Skip;
            }
            self.stored = self.stored.div_ceil(2) + 1;
            self.stride = next;
            return Keep::HalveThenStore;
        }
        self.stored += 1;
        Keep::Store
    }
}

/// Keep every other row of a chain and return the number of rows left.
///
/// `values` is row-major, `dim` columns per draw. Row 0 stays. The caller
/// doubles the stride. A store that fills again is thinned the same way.
#[must_use]
pub fn thin_every_other(values: &mut Vec<f64>, dim: usize) -> usize {
    if dim == 0 || values.is_empty() {
        values.clear();
        return 0;
    }
    let rows = values.len() / dim;
    let mut write = 0usize;
    for row in (0..rows).step_by(2) {
        if write != row {
            let from = row * dim;
            values.copy_within(from..from + dim, write * dim);
        }
        write += 1;
    }
    values.truncate(write * dim);
    write
}

/// One chain, its target and its generator.
///
/// The three fields are separate so a transition can borrow them together.
pub struct Slot<T, R> {
    /// Density this chain samples.
    pub target: T,
    /// Position, velocity and cached gradient.
    pub chain: Chain,
    /// Generator for this chain alone.
    pub rng: R,
}

impl<T, R> Slot<T, R> {
    /// Bundle a target, a chain and a generator.
    #[must_use]
    pub fn new(target: T, chain: Chain, rng: R) -> Self {
        Self { target, chain, rng }
    }
}

/// How long to warm up, how many draws to keep, and how the step is shared.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SamplePlan {
    kernel: Kernel,
    constraint: Option<Constraint>,
    warmup_trajectories: usize,
    warmup_gradients: Option<u64>,
    draws: usize,
    stride: usize,
    progressive: bool,
    sample_budget: Option<u64>,
    adapt_block: usize,
    threads: usize,
    shared_step: bool,
    search_step: bool,
    estimator: EstimatorKind,
    max_evaluations: Option<u64>,
    target_accept: Option<f64>,
    /// Stan's windows, or two explicit metric shares.
    windows: WindowShape,
    scale_floor: Option<f64>,
}

impl SamplePlan {
    /// A plan that takes one draw with the identity metric and no warmup.
    ///
    /// The step search is on. The estimator, used only when warmup is long
    /// enough to open a window, is the gradient-informed diagonal.
    #[must_use]
    pub fn new(kernel: Kernel) -> Self {
        Self {
            kernel,
            constraint: None,
            warmup_trajectories: 0,
            warmup_gradients: None,
            draws: 1,
            stride: 1,
            progressive: false,
            sample_budget: None,
            adapt_block: 1,
            threads: 1,
            shared_step: false,
            search_step: true,
            estimator: EstimatorKind::DiagonalGradient,
            max_evaluations: None,
            target_accept: None,
            windows: WindowShape::Stan,
            scale_floor: None,
        }
    }

    /// No-U-turn sampler with Stan's windowed warmup.
    ///
    /// Hoffman and Gelman, Journal of Machine Learning Research 15 (2014)
    /// 1593-1623, and the Stan reference manual ("Warmup", "Automatic
    /// parameter tuning"). The depth cap is
    /// [`DEFAULT_TREE_DEPTH`]. The acceptance target is [`STAN_TARGET_ACCEPT`].
    /// Each chain adapts its own step. The warmup is 1000 trajectories per
    /// chain, Stan's default, on [`WindowShape::Stan`]. A caller who wants a
    /// gradient budget uses [`Self::with_warmup_gradients`]. Sampling keeps
    /// every transition unless the caller sets a stride.
    ///
    /// # Errors
    ///
    /// [`Error`] when the starting kernel is not a valid configuration.
    pub fn standard() -> Result<Self, Error> {
        let config = NutsConfig::new(0.1, DEFAULT_TREE_DEPTH)?;
        Self::new(Kernel::Nuts(config))
            .with_warmup_trajectories(1_000)
            .with_draws(1_000)
            .with_stride(DEFAULT_STRIDE)
            .with_target_accept(STAN_TARGET_ACCEPT)
    }

    /// Warmup length in trajectories per chain.
    ///
    /// One trajectory is one transition of every chain. A one-step kernel
    /// spends one gradient per chain per trajectory, so 1000 trajectories
    /// on four chains are 4000 gradients. This clears a gradient budget.
    /// Zero leaves only the initial step search.
    #[must_use]
    pub fn with_warmup_trajectories(mut self, trajectories: usize) -> Self {
        self.warmup_trajectories = trajectories;
        self.warmup_gradients = None;
        self
    }

    /// Warmup gradient evaluations for the whole run.
    ///
    /// The count is shared by every chain. It is not a trajectory count.
    /// This clears a trajectory count. Zero leaves only the initial step
    /// search. An evaluation limit, when the caller sets one, can stop the
    /// budget early. A round that spends no evaluations does not end the
    /// warmup by itself.
    #[must_use]
    pub fn with_warmup_gradients(mut self, gradients: u64) -> Self {
        self.warmup_gradients = Some(gradients);
        self.warmup_trajectories = 0;
        self
    }

    /// Warmup gradient budget. See [`Self::with_warmup_gradients`].
    ///
    /// The name states the unit on the other method. This one is the same
    /// budget, kept so a gradient count reads as warmup.
    #[must_use]
    pub fn with_warmup(self, gradients: u64) -> Self {
        self.with_warmup_gradients(gradients)
    }

    /// Sampling transitions per chain, after warmup.
    #[must_use]
    pub fn with_draws(mut self, draws: usize) -> Self {
        self.draws = draws;
        self
    }

    /// Keep one position every `stride` sampling transitions.
    ///
    /// A stride of 0 is read as 1.
    #[must_use]
    pub fn with_stride(mut self, stride: usize) -> Self {
        self.stride = stride.max(1);
        self
    }

    /// Start at stride 1 and double it whenever the draw store is full.
    ///
    /// [`Self::draws`] is the store capacity, in draws per chain. Transition
    /// 0 is kept. When the store is full, the next draw is kept only if its
    /// index lies on the doubled stride. That draw is stored after the older
    /// ones are thinned. An odd capacity puts the first overflow index
    /// between those marks, so that index is skipped. Progressive thinning
    /// has no other stop, so the plan also needs [`Self::with_sample_budget`].
    /// A run that stops early keeps the draws it has.
    #[must_use]
    pub fn with_progressive(mut self, enabled: bool) -> Self {
        self.progressive = enabled;
        if enabled {
            self.stride = 1;
        }
        self
    }

    /// How many transitions share one step update.
    ///
    /// `1` updates the step after every transition. A larger block learns
    /// from the mean acceptance of the block. On generalized Hamiltonian
    /// Monte Carlo the first transition of each block replaces the whole
    /// velocity. A metric window that closes writes the metric and searches
    /// for a step again.
    #[must_use]
    pub fn with_adapt_block(mut self, block: usize) -> Self {
        self.adapt_block = block.max(1);
        self
    }

    /// Stop the sampling phase after this many gradient evaluations.
    ///
    /// The count is shared by every chain. Warmup is not cut by it.
    #[must_use]
    pub fn with_sample_budget(mut self, gradients: u64) -> Self {
        self.sample_budget = Some(gradients);
        self
    }

    /// Worker threads. `0` and `1` both run on the calling thread.
    #[must_use]
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    /// One step size for every chain, learned from the mean acceptance.
    #[must_use]
    pub fn with_shared_step(mut self, shared: bool) -> Self {
        self.shared_step = shared;
        self
    }

    /// Turn the Hoffman-Gelman initial step search on or off.
    #[must_use]
    pub fn with_search(mut self, search: bool) -> Self {
        self.search_step = search;
        self
    }

    /// Which metric to estimate during the slow warmup windows.
    #[must_use]
    pub fn with_estimator(mut self, estimator: EstimatorKind) -> Self {
        self.estimator = estimator;
        self
    }

    /// Stan's windows, or two metric shares and a step-only tail.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when the shares are not positive or they fill the budget.
    pub fn with_windows(mut self, shape: WindowShape) -> Result<Self, Error> {
        if shape.check() {
            self.windows = shape;
            Ok(self)
        } else {
            Err(Error::Invalid(
                "window shares must be positive and sum to less than 1",
            ))
        }
    }

    /// Lift each learned diagonal scale `L_ii` to `fraction` times the median.
    ///
    /// The floor is off unless the caller sets it. It is not a library
    /// default. On a strongly anisotropic target it trades mixing for a
    /// smaller shared step when one learned scale sits far below the rest.
    /// The median is the middle scale, or the mean of the two middle scales
    /// when the dimension is even. A scale already above the floor stays.
    /// The lift runs inside the diagonal estimator, after that estimator's
    /// condition cap. Dense and low-rank metrics are left as written.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `fraction` is not finite and inside `(0, 1]`.
    pub fn with_scale_floor(mut self, fraction: f64) -> Result<Self, Error> {
        if fraction.is_finite() && fraction > 0.0 && fraction <= 1.0 {
            self.scale_floor = Some(fraction);
            Ok(self)
        } else {
            Err(Error::Invalid("the scale floor must lie in (0, 1]"))
        }
    }

    /// Stop warmup once this many gradient evaluations have been spent.
    ///
    /// The count includes the initial step search. The sampling phase is not
    /// cut by this limit.
    #[must_use]
    pub fn with_evaluation_limit(mut self, limit: u64) -> Self {
        self.max_evaluations = Some(limit);
        self
    }

    /// Hold this linear constraint on every chain.
    #[must_use]
    pub fn with_constraint(mut self, constraint: Constraint) -> Self {
        self.constraint = Some(constraint);
        self
    }

    /// Target acceptance in `(0, 1)`.
    ///
    /// The default is Stan's 0.8. Beskos et al. (2013) give 0.65 as the
    /// optimum for fixed-length HMC on a Gaussian; pass that here when the
    /// kernel is fixed-length HMC and the target is close to Gaussian.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `delta` is not strictly inside `(0, 1)`.
    pub fn with_target_accept(mut self, delta: f64) -> Result<Self, Error> {
        if delta.is_finite() && delta > 0.0 && delta < 1.0 {
            self.target_accept = Some(delta);
            Ok(self)
        } else {
            Err(Error::Invalid(
                "the target acceptance must lie strictly between 0 and 1",
            ))
        }
    }

    /// Kernel.
    #[must_use]
    pub fn kernel(&self) -> &Kernel {
        &self.kernel
    }

    /// Warmup trajectories per chain.
    #[must_use]
    pub fn warmup_trajectories(&self) -> usize {
        self.warmup_trajectories
    }

    /// Warmup gradient budget, when the caller set one.
    #[must_use]
    pub fn warmup_gradients(&self) -> Option<u64> {
        self.warmup_gradients
    }

    /// Warmup gradient budget. Zero when warmup is counted in trajectories.
    #[must_use]
    pub fn warmup(&self) -> u64 {
        self.warmup_gradients.unwrap_or(0)
    }

    /// Window shape.
    #[must_use]
    pub fn windows(&self) -> WindowShape {
        self.windows
    }

    /// Whether the chains share one step.
    #[must_use]
    pub fn shared_step(&self) -> bool {
        self.shared_step
    }

    /// Sampling transitions.
    #[must_use]
    pub fn draws(&self) -> usize {
        self.draws
    }

    /// Sampling transitions between kept positions.
    #[must_use]
    pub fn stride(&self) -> usize {
        self.stride.max(1)
    }
}

/// What one sampling transition did. Warmup does not produce records.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SampleRecord {
    /// Chain index.
    pub chain: usize,
    /// Sampling transition index, from zero.
    pub draw: usize,
    /// The proposal was kept.
    pub accepted: bool,
    /// Acceptance statistic.
    pub accept_stat: f64,
    /// `(H_new - H_old) / kT`.
    pub energy_error: f64,
    /// Numerical divergence.
    pub divergence: bool,
    /// The proposal left the support.
    pub boundary: bool,
    /// Gradient evaluations.
    pub evaluations: u32,
    /// NUTS doublings. Zero for HMC and generalized HMC.
    pub depth: u32,
    /// Draws stored on this chain after this transition.
    pub stored: usize,
}

/// Positions kept after warmup.
///
/// `draws[(chain * kept + t) * dim + i]` is coordinate `i` of kept draw `t`
/// on chain `chain`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Sample {
    /// Chain-major kept positions.
    pub draws: Vec<f64>,
    /// Chains.
    pub chains: usize,
    /// Coordinates.
    pub dim: usize,
    /// Kept draws per chain.
    pub kept: usize,
    /// Gradient evaluations during the step search and warmup.
    pub warmup_gradients: u64,
    /// Gradient evaluations during the sampling phase.
    pub sample_gradients: u64,
    /// Numerical divergences during sampling.
    pub divergences: u64,
    /// Boundary rejections during sampling.
    pub boundaries: u64,
    /// Metric the sampling phase used.
    pub metric: Metric,
    /// Step each chain sampled with.
    pub step: Vec<f64>,
}

/// A sampler that has finished the windowed warmup and can be frozen.
///
/// The constructor runs the warmup.
#[derive(Clone, Debug)]
pub struct Adapting {
    steps: Vec<DualAverage>,
    estimator: Estimator,
    metric: Metric,
    tangent: Tangent,
    constraint: Option<Constraint>,
    kernel: Kernel,
    threads: usize,
    gradients: u64,
    round: u64,
    block_sum: Vec<f64>,
}

impl Adapting {
    /// Run the windowed warmup, then leave the sampler ready to freeze.
    ///
    /// The caller supplies the starts. The warmup does not move them.
    /// A shared step is searched on chain 0 and copied. Separate steps are
    /// searched on each chain, in index order. A plan with no warmup only
    /// searches a step. `warmup` is a gradient budget on one schedule. Stan's
    /// windows open with a fast buffer, double the slow windows, and finish
    /// fast (the reference manual, "Warmup"). Two shares instead write the
    /// metric at each share and leave the tail to the step. The step adapts
    /// on every transition. A caller evaluation limit can stop the budget
    /// early. The budget itself is not clamped.
    ///
    /// # Errors
    ///
    /// [`Error`] when a chain dimension disagrees, the search fails, or the
    /// target stops the run.
    pub fn new<T, R>(slots: &mut [Slot<T, R>], plan: &SamplePlan) -> Result<Self, Error>
    where
        T: Target,
        R: Rng,
    {
        checked(slots, plan)?;
        if plan.warmup_trajectories == 0 && plan.warmup_gradients.unwrap_or(0) == 0 {
            return bare(slots, plan);
        }
        windowed(slots, plan)
    }

    /// Gradient evaluations spent so far, including the step search.
    #[must_use]
    pub fn gradients(&self) -> u64 {
        self.gradients
    }

    /// Stop learning. The metric from warmup is already installed.
    ///
    /// # Errors
    ///
    /// [`Error`] when the metric factorisation fails.
    pub fn freeze(mut self) -> Result<Frozen, Error> {
        if self.estimator.samples() >= 2 {
            self.install_metric()?;
        }
        for step in &mut self.steps {
            step.freeze();
        }
        let chains = self.steps.len();
        Ok(Frozen {
            steps: self.steps,
            metric: self.metric,
            tangent: self.tangent,
            constraint: self.constraint,
            kernel: self.kernel,
            threads: self.threads,
            eps: vec![0.0; chains],
            drawings: Vec::with_capacity(chains),
        })
    }

    fn install_metric(&mut self) -> Result<(), Error> {
        let metric = self.estimator.metric()?;
        self.tangent = bind(metric.dim(), &metric, self.constraint.as_ref())?;
        self.metric = metric;
        self.estimator.reset();
        Ok(())
    }
}

/// A sampler that can no longer adapt.
#[derive(Clone, Debug)]
pub struct Frozen {
    steps: Vec<DualAverage>,
    metric: Metric,
    tangent: Tangent,
    constraint: Option<Constraint>,
    kernel: Kernel,
    threads: usize,
    eps: Vec<f64>,
    drawings: Vec<Drawing>,
}

impl Frozen {
    /// Metric used for every following transition.
    #[must_use]
    pub fn metric(&self) -> &Metric {
        &self.metric
    }

    /// Step of one chain.
    #[must_use]
    pub fn epsilon(&self, chain: usize) -> Option<f64> {
        self.steps.get(chain).map(DualAverage::epsilon)
    }

    /// Kernel the sampling phase runs, including the trajectory length.
    #[must_use]
    pub fn kernel(&self) -> &Kernel {
        &self.kernel
    }

    /// One sampling round. Nothing is learned.
    ///
    /// One worker runs in the calling thread and reuses the buffers reserved
    /// in [`Adapting::freeze`]. More workers split the chains. Each chain
    /// keeps its own generator, so the draws do not depend on the thread count.
    ///
    /// # Errors
    ///
    /// [`Error`] when the number of chains disagrees or a chain stops the run.
    pub fn step<T, R>(&mut self, slots: &mut [Slot<T, R>]) -> Result<&[Drawing], Error>
    where
        T: Target + Send,
        R: Rng + Send,
    {
        if slots.len() != self.steps.len() {
            return Err(Error::Invalid("the number of chains changed"));
        }
        self.eps.clear();
        self.eps.extend(self.steps.iter().map(DualAverage::epsilon));
        // One thread reuses the buffer reserved in `freeze`.
        step_all(
            slots,
            &Fill {
                eps: &self.eps,
                kernel: &self.kernel,
                metric: &self.metric,
                constraint: self.constraint.as_ref(),
                tangent: &self.tangent,
                full_refresh: false,
            },
            self.threads,
            &mut self.drawings,
        )?;
        Ok(&self.drawings)
    }
}

/// Warm up, freeze, then draw.
///
/// `stop` is called once per chain per sampling transition, in chain order,
/// after that transition has been stored. [`SampleRecord::stored`] is the
/// number of draws kept on the chain. Returning `true` ends the sampling
/// phase after the current round, so the chains stay in step.
///
/// # Errors
///
/// [`Error`] when the plan or a chain cannot run.
pub fn sample<T, R>(
    slots: &mut [Slot<T, R>],
    plan: &SamplePlan,
    mut stop: impl FnMut(&SampleRecord) -> bool,
) -> Result<Sample, Error>
where
    T: Target + Send,
    R: Rng + Send,
{
    if plan.progressive && plan.sample_budget.is_none() {
        return Err(Error::Invalid("progressive thinning needs a sample budget"));
    }
    let adapting = Adapting::new(slots, plan)?;
    let warmup_gradients = adapting.gradients();
    let mut frozen = adapting.freeze()?;
    let chains = slots.len();
    let dim = slots[0].chain.dim();
    let mut per_chain = vec![Vec::<f64>::new(); chains];
    let mut sample_gradients = 0u64;
    let mut divergences = 0u64;
    let mut boundaries = 0u64;
    let mut schedule = if plan.draws == 0 {
        DrawSchedule::fixed(0, plan.stride)
    } else if plan.progressive {
        DrawSchedule::progressive(plan.draws)?
    } else {
        DrawSchedule::fixed(plan.draws, plan.stride)
    };
    let sample_cap = plan.sample_budget.unwrap_or(u64::MAX);
    let transition_limit = if plan.progressive && plan.draws > 0 {
        usize::MAX
    } else {
        plan.draws
    };
    let mut produced = 0usize;
    while produced < transition_limit && sample_gradients < sample_cap {
        let drawings = frozen.step(slots)?;
        if drawings.iter().any(|drawing| drawing.exhausted) {
            return Err(Error::Exhausted);
        }
        match schedule.advance() {
            Keep::Skip => {}
            Keep::HalveThenStore => {
                for store in &mut per_chain {
                    let _ = thin_every_other(store, dim);
                }
                for (chain, slot) in slots.iter().enumerate() {
                    per_chain[chain].extend_from_slice(slot.chain.position());
                }
            }
            Keep::Store => {
                for (chain, slot) in slots.iter().enumerate() {
                    per_chain[chain].extend_from_slice(slot.chain.position());
                }
            }
        }
        let stored = schedule.stored();
        let mut halt = false;
        for (chain, drawing) in drawings.iter().enumerate() {
            sample_gradients += u64::from(drawing.evaluations);
            if drawing.divergence {
                divergences += 1;
            }
            if drawing.boundary {
                boundaries += 1;
            }
            let record = SampleRecord {
                chain,
                draw: produced,
                accepted: drawing.accepted,
                accept_stat: drawing.accept_stat,
                energy_error: drawing.energy_error,
                divergence: drawing.divergence,
                boundary: drawing.boundary,
                evaluations: drawing.evaluations,
                depth: drawing.depth,
                stored,
            };
            if stop(&record) {
                halt = true;
            }
        }
        produced += 1;
        if halt {
            break;
        }
    }
    let kept = schedule.stored();
    let mut draws = Vec::with_capacity(chains * kept * dim);
    for chain in per_chain {
        draws.extend(chain);
    }
    let step = (0..chains).filter_map(|i| frozen.epsilon(i)).collect();
    Ok(Sample {
        draws,
        chains,
        dim,
        kept,
        warmup_gradients,
        sample_gradients,
        divergences,
        boundaries,
        metric: frozen.metric().clone(),
        step,
    })
}

fn windowed<T, R>(slots: &mut [Slot<T, R>], plan: &SamplePlan) -> Result<Adapting, Error>
where
    T: Target,
    R: Rng,
{
    let mut adapting = bare(slots, plan)?;
    let cap = plan.max_evaluations.unwrap_or(u64::MAX);
    let trajectories = plan.warmup_trajectories;
    let gradient_budget = plan.warmup_gradients.map(|budget| budget.min(cap));
    let mut drawings = Vec::with_capacity(slots.len());
    let by_trajectory = trajectories > 0;
    let budget = if by_trajectory {
        trajectories as u64
    } else {
        gradient_budget.unwrap_or(0).min(cap)
    };
    if budget == 0 {
        return Ok(adapting);
    }
    let markers: WindowMarkers = plan.windows.markers(budget);
    let mut next = 0usize;
    let mut rounds = 0u64;
    while rounds < budget {
        if by_trajectory && adapting.gradients >= cap {
            break;
        }
        if by_trajectory && gradient_budget.is_some_and(|limit| adapting.gradients >= limit) {
            break;
        }
        if !by_trajectory && adapting.gradients >= budget {
            break;
        }
        let passed = if by_trajectory {
            rounds
        } else {
            adapting.gradients
        };
        let watch = passed >= markers.init && passed < markers.slow_end;
        transition(&mut adapting, slots, plan, watch, &mut drawings)?;
        rounds += 1;
        let spent = if by_trajectory {
            rounds
        } else {
            adapting.gradients
        };
        let mut close = false;
        while next < markers.closes.len() && spent >= markers.closes[next] {
            close = true;
            next += 1;
        }
        if close && adapting.estimator.samples() >= 2 {
            adapting.install_metric()?;
            reseed(&mut adapting, slots, plan)?;
        }
    }
    Ok(adapting)
}

fn transition<T, R>(
    adapting: &mut Adapting,
    slots: &mut [Slot<T, R>],
    plan: &SamplePlan,
    watch: bool,
    drawings: &mut Vec<Drawing>,
) -> Result<(), Error>
where
    T: Target,
    R: Rng,
{
    let eps: Vec<f64> = adapting.steps.iter().map(DualAverage::epsilon).collect();
    let full_refresh =
        plan.adapt_block > 1 && adapting.round.is_multiple_of(plan.adapt_block as u64);
    fill_steps(
        slots,
        &Fill {
            eps: &eps,
            kernel: &adapting.kernel,
            metric: &adapting.metric,
            constraint: adapting.constraint.as_ref(),
            tangent: &adapting.tangent,
            full_refresh,
        },
        drawings,
    )?;
    if drawings.iter().any(|drawing| drawing.exhausted) {
        for drawing in drawings.iter() {
            adapting.gradients += u64::from(drawing.evaluations);
        }
        return Err(Error::Exhausted);
    }
    let mean = drawings
        .iter()
        .map(|drawing| drawing.accept_stat)
        .sum::<f64>()
        / drawings.len() as f64;
    adapting.round += 1;
    let close_block = adapting.round.is_multiple_of(plan.adapt_block as u64);
    for (index, drawing) in drawings.iter().enumerate() {
        adapting.gradients += u64::from(drawing.evaluations);
        if watch && (plan.adapt_block == 1 || close_block) {
            adapting
                .estimator
                .observe(slots[index].chain.position(), slots[index].chain.gradient());
        }
        let alpha = if plan.shared_step {
            mean
        } else {
            drawing.accept_stat
        };
        adapting.block_sum[index] += alpha;
        if close_block {
            let learned = adapting.block_sum[index] / plan.adapt_block as f64;
            adapting.steps[index].learn(learned);
            adapting.block_sum[index] = 0.0;
        }
    }
    Ok(())
}

fn reseed<T, R>(
    adapting: &mut Adapting,
    slots: &mut [Slot<T, R>],
    plan: &SamplePlan,
) -> Result<(), Error>
where
    T: Target,
    R: Rng,
{
    let target = plan.target_accept;
    if plan.shared_step {
        let (eps, spent) = slots[0].chain.initial_step(
            &mut slots[0].target,
            &Setup {
                metric: &adapting.metric,
                constraint: adapting.constraint.as_ref(),
                tangent: &adapting.tangent,
            },
            &mut slots[0].rng,
        )?;
        adapting.gradients += u64::from(spent);
        adapting.steps = vec![adapter(eps, target)?; slots.len()];
        return Ok(());
    }
    let mut found = Vec::with_capacity(slots.len());
    for slot in slots.iter_mut() {
        found.push(slot.chain.initial_step(
            &mut slot.target,
            &Setup {
                metric: &adapting.metric,
                constraint: adapting.constraint.as_ref(),
                tangent: &adapting.tangent,
            },
            &mut slot.rng,
        )?);
    }
    for (step, (eps, spent)) in adapting.steps.iter_mut().zip(found) {
        adapting.gradients += u64::from(spent);
        *step = adapter(eps, target)?;
    }
    Ok(())
}

fn checked<T, R>(slots: &[Slot<T, R>], plan: &SamplePlan) -> Result<(), Error>
where
    T: Target,
{
    if slots.is_empty() {
        return Err(Error::Invalid("sampling needs at least one chain"));
    }
    let dim = slots[0].chain.dim();
    for slot in &slots[1..] {
        if slot.chain.dim() != dim || slot.target.dim() != dim {
            return Err(Error::Invalid("every chain must have the same dimension"));
        }
    }
    if slots[0].target.dim() != dim {
        return Err(Error::Invalid(
            "the target dimension and the chain disagree",
        ));
    }
    if let Some(constraint) = &plan.constraint
        && constraint.dim() != dim
    {
        return Err(Error::Invalid(
            "the constraint dimension and the chain disagree",
        ));
    }
    Ok(())
}

fn bare<T, R>(slots: &mut [Slot<T, R>], plan: &SamplePlan) -> Result<Adapting, Error>
where
    T: Target,
    R: Rng,
{
    let dim = slots[0].chain.dim();
    let metric = Metric::identity(dim)?;
    let tangent = bind(dim, &metric, plan.constraint.as_ref())?;
    let mut estimator = Estimator::new(plan.estimator, dim)?;
    if let Some(fraction) = plan.scale_floor {
        estimator = estimator.with_scale_floor(fraction)?;
    }
    let mut gradients = 0u64;
    let mut steps = Vec::with_capacity(slots.len());
    if plan.search_step && plan.shared_step {
        let found = slots[0].chain.initial_step(
            &mut slots[0].target,
            &Setup {
                metric: &metric,
                constraint: plan.constraint.as_ref(),
                tangent: &tangent,
            },
            &mut slots[0].rng,
        )?;
        gradients += u64::from(found.1);
        steps = vec![adapter(found.0, plan.target_accept)?; slots.len()];
    } else if plan.search_step {
        for slot in slots.iter_mut() {
            let found = slot.chain.initial_step(
                &mut slot.target,
                &Setup {
                    metric: &metric,
                    constraint: plan.constraint.as_ref(),
                    tangent: &tangent,
                },
                &mut slot.rng,
            )?;
            gradients += u64::from(found.1);
            steps.push(adapter(found.0, plan.target_accept)?);
        }
    } else {
        steps = vec![adapter(plan.kernel.step(), plan.target_accept)?; slots.len()];
    }
    Ok(Adapting {
        steps,
        estimator,
        metric,
        tangent,
        constraint: plan.constraint.clone(),
        kernel: plan.kernel.clone(),
        threads: plan.threads.max(1),
        gradients,
        round: 0,
        block_sum: vec![0.0; slots.len()],
    })
}

pub(crate) fn adapter(eps: f64, target: Option<f64>) -> Result<DualAverage, Error> {
    let adapter = DualAverage::new(eps)?;
    match target {
        Some(delta) => adapter.with_target(delta),
        None => Ok(adapter),
    }
}

pub(crate) fn bind(
    dim: usize,
    metric: &Metric,
    constraint: Option<&Constraint>,
) -> Result<Tangent, Error> {
    match constraint {
        Some(constraint) => constraint.bind(metric),
        None => Tangent::free(dim),
    }
}

struct Fill<'a> {
    eps: &'a [f64],
    kernel: &'a Kernel,
    metric: &'a Metric,
    constraint: Option<&'a Constraint>,
    tangent: &'a Tangent,
    full_refresh: bool,
}

fn step_all<T, R>(
    slots: &mut [Slot<T, R>],
    fill: &Fill<'_>,
    threads: usize,
    drawings: &mut Vec<Drawing>,
) -> Result<(), Error>
where
    T: Target + Send,
    R: Rng + Send,
{
    let workers = if threads <= 1 || slots.len() <= 1 {
        1
    } else {
        threads.min(slots.len())
    };
    if workers == 1 {
        return fill_steps(slots, fill, drawings);
    }
    let parts = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut rest = slots;
        let mut rest_eps = fill.eps;
        let chunk = rest.len().div_ceil(workers);
        for worker in 0..workers {
            let take = if worker + 1 == workers {
                rest.len()
            } else {
                chunk.min(rest.len())
            };
            if take == 0 {
                break;
            }
            let (head, tail) = rest.split_at_mut(take);
            rest = tail;
            let (head_eps, tail_eps) = rest_eps.split_at(take);
            rest_eps = tail_eps;
            let piece = Fill {
                eps: head_eps,
                kernel: fill.kernel,
                metric: fill.metric,
                constraint: fill.constraint,
                tangent: fill.tangent,
                full_refresh: fill.full_refresh,
            };
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(head.len());
                fill_steps(head, &piece, &mut local)?;
                Ok(local)
            }));
        }
        let mut joined = Vec::with_capacity(fill.eps.len());
        for handle in handles {
            let part = handle
                .join()
                .map_err(|_| Error::Invalid("a sampling thread stopped"))??;
            joined.extend(part);
        }
        Ok(joined)
    })?;
    drawings.clear();
    drawings.extend(parts);
    Ok(())
}

fn fill_steps<T, R>(
    slots: &mut [Slot<T, R>],
    fill: &Fill<'_>,
    drawings: &mut Vec<Drawing>,
) -> Result<(), Error>
where
    T: Target,
    R: Rng,
{
    drawings.clear();
    for (slot, step) in slots.iter_mut().zip(fill.eps.iter().copied()) {
        let Slot { target, chain, rng } = slot;
        let setup = Setup {
            metric: fill.metric,
            constraint: fill.constraint,
            tangent: fill.tangent,
        };
        let drawing = match fill.kernel {
            Kernel::Hmc(config) => chain.hmc(target, &setup, config, step, rng)?,
            Kernel::Ghmc(config) => {
                let tuned = config.at_step(step)?;
                let tuned = if fill.full_refresh {
                    tuned.with_refresh(1.0)?
                } else {
                    tuned
                };
                chain.ghmc(target, &setup, &tuned, step, rng)?
            }
            Kernel::Nuts(config) => chain.nuts(target, &setup, config, step, rng)?,
        };
        drawings.push(drawing);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{DrawSchedule, Keep, thin_every_other};

    fn replay(capacity: usize, steps: usize) -> (Vec<usize>, usize) {
        let mut schedule = DrawSchedule::progressive(capacity).unwrap();
        let mut store = Vec::new();
        for index in 0..steps {
            match schedule.advance() {
                Keep::Skip => {}
                Keep::Store => store.push(index),
                Keep::HalveThenStore => {
                    let mut flat: Vec<f64> = store.iter().map(|kept| *kept as f64).collect();
                    let _ = thin_every_other(&mut flat, 1);
                    store = flat.iter().map(|kept| *kept as usize).collect();
                    store.push(index);
                }
            }
            assert_eq!(store.len(), schedule.stored());
        }
        (store, schedule.stride())
    }

    #[test]
    fn an_odd_capacity_stays_on_the_doubled_stride() {
        let (even, even_stride) = replay(4, 13);
        assert_eq!(even, vec![0, 4, 8, 12]);
        assert_eq!(even_stride, 4);
        let (odd, odd_stride) = replay(5, 13);
        assert_eq!(odd, vec![0, 4, 8, 12]);
        assert_eq!(odd_stride, 4);
        let (three, three_stride) = replay(3, 9);
        assert_eq!(three, vec![0, 4, 8]);
        assert_eq!(three_stride, 4);
    }

    #[test]
    fn the_schedule_keeps_these_indices() {
        let mut progressive = DrawSchedule::progressive(4).unwrap();
        let mut kept = Vec::new();
        for index in 0..13 {
            match progressive.advance() {
                Keep::Skip => {}
                Keep::Store | Keep::HalveThenStore => kept.push(index),
            }
        }
        assert_eq!(kept, vec![0, 1, 2, 3, 4, 6, 8, 12]);
        assert_eq!(progressive.stride(), 4);
        assert_eq!(progressive.stored(), 4);

        let mut fixed = DrawSchedule::fixed(3, 2);
        let mut kept = Vec::new();
        for index in 0..8 {
            if fixed.advance() == Keep::Store {
                kept.push(index);
            }
        }
        assert_eq!(kept, vec![1, 3, 5]);
        assert_eq!(DrawSchedule::fixed(0, 1).advance(), Keep::Skip);
        assert!(DrawSchedule::progressive(1).is_err());
    }
}
