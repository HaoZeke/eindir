//! Effective sample size, R-hat, and the batch-means error.
//!
//! The batch-means estimators and the split R-hat are the rgflux estimators,
//! moved so a caller can delegate without changing a result.
//! [`crate::diagnostics::bulk_ess`], [`crate::diagnostics::tail_ess`], and
//! [`crate::diagnostics::rank_rhat`] follow Vehtari, Gelman,
//! Simpson, Carpenter, and Burkner, Bayesian Analysis 16, 667 (2021),
//! doi:10.1214/20-BA1221, in the form implemented by ArviZ.

mod batch;
mod convergence;
mod ess;

pub use batch::{
    BatchEstimate, CorrelationReport, DEFAULT_FIRST_FRACTION, DEFAULT_LAST_FRACTION,
    DEFAULT_MAX_Z_SCORE, DEFAULT_MIN_BATCHES, MIN_STATIONARITY_SAMPLES, SERIES_FLAT_TOL,
    StationarityReport, StatsConfig, VARIANCE_REL_FLOOR, batch_means, check_correlation_time,
    check_stationarity, chi_square_survival, effective_sample_size,
};
pub use convergence::{
    ClassicalRhat, LONG_CHAIN_HALF, LONG_CHAIN_RHAT, block_standard_error, chain_mean_error,
    chains_disagree, classical_rhat_components, f_quantile, folded_split_rhat,
    integrated_correlation, lugsail_factor, rhat_limit, scale_deviations, split_rhat,
};
pub use ess::{TAIL_ESS_PROBABILITY, bulk_ess, bulk_rhat, folded_rank_rhat, rank_rhat, tail_ess};
