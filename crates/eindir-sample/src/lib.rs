//! Whitened-velocity sampling kernels.
//!
//! The velocity is `v ~ N(0, kT I)` and the mass matrix acts through a
//! factor `L` with `M^{-1} = L L^T`. Gaussian kinetic energy is `|v|^2 / 2`.
//! A proposal is accepted with probability `min(1, exp(-(H_new - H_old) / kT))`.
//! The step `h` here corresponds to an anneal step of `h * sqrt(kT)`.
//!
//! [`gle`] is the colored-noise propagator. [`langevin`] is the split Langevin
//! step on the same metric and constraints. The crate does not depend on a consumer.

#![warn(missing_docs)]
#![cfg_attr(not(test), deny(clippy::disallowed_methods))]

/// Step-size dual averaging.
pub mod adapt;
/// Linear constraints on the position.
pub mod constraint;
/// Effective sample size, R-hat and batch means.
pub mod diagnostics;
/// Failures that stop a run.
pub mod error;
/// Colored-noise propagator.
pub mod gle;
/// Curvature masses for the colored-noise warmup.
pub mod gle_mass;
/// Fixed-length HMC, generalized HMC and the chain state.
pub mod hmc;
/// Leapfrog and the Omelyan minimum-norm integrator.
pub mod integrator;
/// Split Langevin step.
pub mod langevin;
/// Identity, diagonal, dense and low-rank metrics.
pub mod metric;
/// Metropolis-Hastings acceptance.
pub mod metropolis;
/// Gaussian and q-Gaussian momentum.
pub mod momentum;
/// Multinomial NUTS.
pub mod nuts;
/// Multi-chain warmup and sampling.
pub mod sample;
/// Energy and gradient of the target.
pub mod target;
/// Bound maps and the truncated-normal quantile map.
pub mod transform;
/// Windowed warmup schedule.
pub mod warmup;

pub use adapt::{
    DualAverage, DualConstants, STAN_DUAL_GAMMA, STAN_DUAL_KAPPA, STAN_DUAL_T0, STAN_TARGET_ACCEPT,
};
pub use constraint::{Constraint, Tangent};
pub use diagnostics::{
    BatchEstimate, ClassicalRhat, CorrelationReport, StatsConfig, batch_means, bulk_ess, bulk_rhat,
    classical_rhat_components, effective_sample_size, split_rhat, tail_ess,
};
pub use error::Error;
pub use gle_mass::{
    FrozenGle, GlePlan, MASS_CONDITION, PHASE, PROBE_BUDGET, covering_scale, diagonal_curvature,
    masses_from_curvature,
};
pub use hmc::{
    Chain, DEFAULT_TREE_DEPTH, DEPTH_GROWTH_BOUND, Drawing, GhmcConfig, HmcConfig, Kernel,
    MAX_TREE_DEPTH, NutsConfig, Setup, Trajectory,
};
pub use integrator::{
    Integrator, OMELYAN_LAMBDA, Scratch, StepResult, integrate, leapfrog, omelyan,
};
pub use metric::{
    CONDITION_CAP, Estimator, EstimatorKind, MASS_CONDITION_CAP, Metric, ORTHONORMAL_TOL,
};
pub use metropolis::{
    EnergyCap, EnergySide, MAX_ENERGY_ERROR, accept, acceptance_statistic, log_acceptance,
    probability,
};
pub use momentum::{
    Draw, FromFn, UnitNormal, kinetic, max_dimension, refresh, sample_into, velocity,
};
pub use sample::{
    Adapting, DEFAULT_STRIDE, DrawSchedule, Frozen, Keep, Sample, SamplePlan, SampleRecord, Slot,
    chain_seed, drop_every_other, sample, stride_for_budget, thin_every_other,
};
pub use target::{Evaluation, FnTarget, LogDensity, Potential, Slope, Target};
pub use warmup::{WarmupSchedule, WindowShape};
