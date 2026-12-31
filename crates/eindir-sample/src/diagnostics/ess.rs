//! Rank-normalized effective sample size and split R-hat.
//!
//! The autocorrelation sum is Geyer's initial monotone sequence, averaged
//! across chains the way ArviZ 0.21 implements Vehtari, Gelman, Simpson,
//! Carpenter, and Burkner, Bayesian Analysis 16, 667 (2021),
//! doi:10.1214/20-BA1221. Bulk effective sample size is that estimator on
//! the rank-normalized split chains. Tail effective sample size is the
//! minimum of the same estimator on the indicators of the pooled `5%` and
//! `95%` quantiles. Rank-normalized split R-hat is the Gelman-Rubin statistic
//! on those rank-normalized halves, and the folded form uses the absolute
//! deviation from the pooled median.
//!
//! On an even number of draws [`bulk_rhat`] matches [`super::split_rhat`].
//! An odd length differs: ArviZ drops the middle draw, and the moved rgflux
//! estimator drops the last draw.

use rgsafemath_core::normal_quantile_certified;

use crate::Error;

use super::convergence::{classical_rhat_parts, split_halves_arviz};

/// Tail probability used for tail effective sample size.
///
/// Vehtari et al. (2021) take the minimum of the effective sample sizes of
/// the indicators `x <= q` at `q = 0.05` and `q = 0.95`.
pub const TAIL_ESS_PROBABILITY: f64 = 0.05;

/// Absolute spread ArviZ treats as a constant series.
///
/// NumPy `numpy.finfo(float).resolution` is `10^-15`. ArviZ `_ess` returns
/// the draw count when `max(x) - min(x)` is below that spread.
const ARVIZ_CONSTANT_SPREAD: f64 = 1e-15;

/// Blom plotting-position offset `3/8`.
///
/// The normal score is `Phi^{-1}((rank - 3/8) / (count + 1/4))`.
/// `count - 2*(3/8) + 1 = count + 1/4`. Blom, G. (1958), *Statistical
/// Estimates and Transformed Beta-Variables*, Wiley. Vehtari et al. (2021)
/// and ArviZ use this offset.
const BLOM_OFFSET: f64 = 0.375;

/// Bulk effective sample size of one or more chains.
///
/// Each chain is split in half, the halves are rank-normalized together, and
/// the multi-chain Geyer estimator is evaluated on those halves. Chains must
/// share a length of at least four finite draws.
pub fn bulk_ess(chains: &[&[f64]]) -> Result<f64, Error> {
    let halves = prepare_halves(chains)?;
    let mut z = vec![0.0; flat_len(&halves)];
    rank_normalize_flat(&halves, &mut z);
    let owned = pack_rows(&halves, &z);
    let refs: Vec<&[f64]> = owned.iter().map(Vec::as_slice).collect();
    geyer_ess(&refs)
}

/// Tail effective sample size, the minimum of the two tail indicators.
///
/// The quantile is the R type 7 quantile of the pooled draws, which is the
/// quantile ArviZ requests from SciPy (`alphap = 1`, `betap = 1`).
pub fn tail_ess(chains: &[&[f64]]) -> Result<f64, Error> {
    let _length = rectangular(chains)?;
    let pooled = pool(chains);
    let low = indicator_ess(chains, &pooled, TAIL_ESS_PROBABILITY)?;
    let high = indicator_ess(chains, &pooled, 1.0 - TAIL_ESS_PROBABILITY)?;
    Ok(low.min(high))
}

/// Rank-normalized split R-hat, without the folded comparison.
///
/// This is ArviZ `rhat(..., method="z_scale")`. [`rank_rhat`] is the maximum
/// of this value and [`folded_rank_rhat`], which is what `arviz.rhat` returns
/// by default.
pub fn bulk_rhat(chains: &[&[f64]]) -> Result<f64, Error> {
    if chains.len() < 2 {
        return Err(Error::Invalid(
            "rank-normalized R-hat needs at least two chains",
        ));
    }
    let halves = prepare_halves(chains)?;
    let mut z = vec![0.0; flat_len(&halves)];
    rank_normalize_flat(&halves, &mut z);
    let owned = pack_rows(&halves, &z);
    Ok(classical_rhat_rows(&owned))
}

/// Folded rank-normalized split R-hat.
///
/// Chains are split, folded about the median of the split draws, then
/// rank-normalized. This is ArviZ `rhat(..., method="folded")`.
pub fn folded_rank_rhat(chains: &[&[f64]]) -> Result<f64, Error> {
    if chains.len() < 2 {
        return Err(Error::Invalid("folded R-hat needs at least two chains"));
    }
    let halves = prepare_halves(chains)?;
    let mut values = Vec::with_capacity(flat_len(&halves));
    for half in &halves {
        values.extend_from_slice(half);
    }
    let median = quantile_type7(&values, 0.5);
    let folded: Vec<Vec<f64>> = halves
        .iter()
        .map(|half| half.iter().map(|value| (value - median).abs()).collect())
        .collect();
    let mut z = vec![0.0; values.len()];
    rank_normalize_flat(&folded, &mut z);
    let owned = pack_rows(&folded, &z);
    Ok(classical_rhat_rows(&owned))
}

/// Rank R-hat, the maximum of the bulk and folded rank-normalized values.
///
/// ArviZ `rhat` returns this maximum. A value near `1` is the stationary
/// comparison. The long-chain recommendation is [`super::LONG_CHAIN_RHAT`].
pub fn rank_rhat(chains: &[&[f64]]) -> Result<f64, Error> {
    Ok(bulk_rhat(chains)?.max(folded_rank_rhat(chains)?))
}

fn indicator_ess(chains: &[&[f64]], pooled: &[f64], probability: f64) -> Result<f64, Error> {
    let threshold = quantile_type7(pooled, probability);
    let flags: Vec<Vec<f64>> = chains
        .iter()
        .map(|chain| {
            chain
                .iter()
                .map(|value| if *value <= threshold { 1.0 } else { 0.0 })
                .collect()
        })
        .collect();
    let refs: Vec<&[f64]> = flags.iter().map(Vec::as_slice).collect();
    let halves = split_halves_arviz(&refs);
    let hrefs: Vec<&[f64]> = halves.iter().map(Vec::as_slice).collect();
    geyer_ess(&hrefs)
}

fn prepare_halves(chains: &[&[f64]]) -> Result<Vec<Vec<f64>>, Error> {
    rectangular(chains)?;
    if chains.iter().any(|chain| chain.len() < 4) {
        return Err(Error::Invalid("a chain needs at least 4 draws to split"));
    }
    Ok(split_halves_arviz(chains))
}

fn rectangular(chains: &[&[f64]]) -> Result<usize, Error> {
    if chains.is_empty() {
        return Err(Error::EmptySeries);
    }
    let length = chains[0].len();
    if length == 0 {
        return Err(Error::EmptySeries);
    }
    for chain in chains {
        if chain.len() != length {
            return Err(Error::Dimension {
                expected: length,
                got: chain.len(),
            });
        }
        if chain.iter().any(|value| !value.is_finite()) {
            return Err(Error::Invalid("diagnostics chain"));
        }
    }
    Ok(length)
}

fn pool(chains: &[&[f64]]) -> Vec<f64> {
    let mut pooled = Vec::new();
    for chain in chains {
        pooled.extend_from_slice(chain);
    }
    pooled
}

fn flat_len(chains: &[Vec<f64>]) -> usize {
    chains.iter().map(Vec::len).sum()
}

fn pack_rows(template: &[Vec<f64>], flat: &[f64]) -> Vec<Vec<f64>> {
    let mut rows = Vec::with_capacity(template.len());
    let mut offset = 0;
    for chain in template {
        let end = offset + chain.len();
        rows.push(flat[offset..end].to_vec());
        offset = end;
    }
    rows
}

/// Write rank-normalized scores into `out`, in chain-major order.
fn rank_normalize_flat(chains: &[Vec<f64>], out: &mut [f64]) {
    let mut order = Vec::with_capacity(out.len());
    let mut base = 0;
    for chain in chains {
        for (local, value) in chain.iter().enumerate() {
            order.push((*value, base + local));
        }
        base += chain.len();
    }
    order.sort_by(|left, right| left.0.total_cmp(&right.0));
    let total = order.len();
    let mut start = 0;
    while start < total {
        let mut end = start;
        while end + 1 < total && order[end + 1].0 == order[start].0 {
            end += 1;
        }
        // Average of the 1-based ranks, so ties share one score.
        let rank = 0.5 * ((start + 1) + (end + 1)) as f64;
        let probability = (rank - BLOM_OFFSET) / (total as f64 + 0.25);
        let score = normal_quantile_certified(probability);
        for item in &order[start..=end] {
            out[item.1] = score;
        }
        start = end + 1;
    }
}

fn classical_rhat_rows(chains: &[Vec<f64>]) -> f64 {
    let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
    classical_rhat_parts(&refs)
}

/// Geyer initial-monotone-sequence effective sample size.
///
/// `chains` are the series the autocorrelation is computed on. They already
/// include the split, when the caller splits. The floor
/// `tau >= 1 / log10(draw count)` is the one in ArviZ `_ess`.
pub(crate) fn geyer_ess(chains: &[&[f64]]) -> Result<f64, Error> {
    if chains.is_empty() || chains[0].is_empty() {
        return Err(Error::EmptySeries);
    }
    let n_draw = chains[0].len();
    let n_chain = chains.len();
    if n_draw < 2 {
        return Err(Error::Invalid(
            "effective sample size needs at least 2 draws per chain",
        ));
    }
    let (lo, hi) = min_max(chains);
    if hi - lo < ARVIZ_CONSTANT_SPREAD {
        return Ok((n_chain * n_draw) as f64);
    }
    let means: Vec<f64> = chains
        .iter()
        .map(|chain| chain.iter().sum::<f64>() / n_draw as f64)
        .collect();
    let acov0 = mean_autocov(chains, &means, 0);
    let mean_var = acov0 * n_draw as f64 / (n_draw as f64 - 1.0);
    let mut var_plus = mean_var * (n_draw as f64 - 1.0) / n_draw as f64;
    if n_chain > 1 {
        var_plus += sample_variance(&means);
    }
    if var_plus.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Ok((n_chain * n_draw) as f64);
    }
    let mut rho = vec![0.0; n_draw];
    let mut rho_even = 1.0;
    rho[0] = rho_even;
    let acov1 = mean_autocov(chains, &means, 1);
    let mut rho_odd = 1.0 - (mean_var - acov1) / var_plus;
    rho[1] = rho_odd;

    let mut t = 1usize;
    while t < n_draw.saturating_sub(3) && rho_even + rho_odd > 0.0 {
        rho_even = 1.0 - (mean_var - mean_autocov(chains, &means, t + 1)) / var_plus;
        rho_odd = 1.0 - (mean_var - mean_autocov(chains, &means, t + 2)) / var_plus;
        if rho_even + rho_odd >= 0.0 {
            rho[t + 1] = rho_even;
            rho[t + 2] = rho_odd;
        }
        t += 2;
    }
    let max_t = t as isize - 2;
    if rho_even > 0.0 {
        let index = max_t + 1;
        if index >= 0 {
            let index = index as usize;
            if index < rho.len() {
                rho[index] = rho_even;
            }
        }
    }
    let mut pair = 1isize;
    while pair <= max_t - 2 {
        let left = (rho[(pair - 1) as usize] + rho[pair as usize]) * 0.5;
        let right_index = (pair + 1) as usize;
        if rho[right_index] + rho[right_index + 1] > rho[(pair - 1) as usize] + rho[pair as usize] {
            rho[right_index] = left;
            rho[right_index + 1] = left;
        }
        pair += 2;
    }

    let total = (n_chain * n_draw) as f64;
    let head_end = max_t + 1;
    let head = if head_end <= 0 {
        0.0
    } else {
        rho[..head_end as usize].iter().copied().sum::<f64>()
    };
    let extra = if head_end >= 0 && (head_end as usize) < rho.len() {
        rho[head_end as usize]
    } else {
        0.0
    };
    let mut tau = -1.0 + 2.0 * head + extra;
    let floor = 1.0 / rgsafemath_core::log10_certified(total);
    if tau < floor {
        tau = floor;
    }
    if !tau.is_finite() || tau <= 0.0 {
        return Err(Error::Invalid("effective sample size"));
    }
    let ess = total / tau;
    if !ess.is_finite() {
        return Err(Error::Invalid("effective sample size"));
    }
    Ok(ess)
}

/// Lag-`lag` autocovariance of one series, divided by the series length.
pub(crate) fn lag_covariance(samples: &[f64], mean: f64, lag: usize) -> f64 {
    let n = samples.len();
    if lag >= n {
        return 0.0;
    }
    let mut acc = 0.0;
    for index in 0..(n - lag) {
        acc += (samples[index] - mean) * (samples[index + lag] - mean);
    }
    acc / n as f64
}

fn mean_autocov(chains: &[&[f64]], means: &[f64], lag: usize) -> f64 {
    let mut total = 0.0;
    for (chain, mean) in chains.iter().zip(means) {
        total += lag_covariance(chain, *mean, lag);
    }
    total / chains.len() as f64
}

fn sample_variance(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let mut square = 0.0;
    for value in values {
        let delta = value - mean;
        square += delta * delta;
    }
    square / (n - 1.0)
}

fn min_max(chains: &[&[f64]]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for chain in chains {
        for value in *chain {
            lo = lo.min(*value);
            hi = hi.max(*value);
        }
    }
    (lo, hi)
}

/// R type 7 quantile, `numpy.quantile(..., method="linear")`.
///
/// Hyndman and Fan (1996), The American Statistician 50, 361–365,
/// doi:10.1080/00031305.1996.10473566, definition 7. The position is
/// `1 + (n - 1) p` on the 1-based order statistics.
pub(crate) fn quantile_type7(values: &[f64], probability: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|left, right| left.total_cmp(right));
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let position = (n - 1) as f64 * probability;
    let lower = position.floor() as usize;
    let upper = (lower + 1).min(n - 1);
    let weight = position - lower as f64;
    sorted[lower] * (1.0 - weight) + sorted[upper] * weight
}

#[cfg(test)]
mod tests {
    use super::*;

    fn column(chains: &[Vec<f64>]) -> Vec<&[f64]> {
        chains.iter().map(Vec::as_slice).collect()
    }

    #[test]
    fn a_constant_series_uses_every_draw() {
        let chains = vec![vec![1.25; 40], vec![1.25; 40]];
        let refs = column(&chains);
        assert_eq!(bulk_ess(&refs).unwrap(), 80.0);
        assert_eq!(tail_ess(&refs).unwrap(), 80.0);
    }

    #[test]
    fn separated_chains_have_a_large_rank_rhat() {
        let mut chains = Vec::new();
        for chain in 0..4 {
            let mut draws = Vec::new();
            let mut state = 0.2 * chain as f64;
            for step in 0..80 {
                state = 0.2 * state + ((step * 17 + chain * 13) % 10) as f64 / 10.0 - 0.45;
                draws.push(state + if chain < 2 { -3.0 } else { 3.0 });
            }
            chains.push(draws);
        }
        let refs = column(&chains);
        let rank = rank_rhat(&refs).unwrap();
        assert!(rank > 1.2, "{rank}");
    }

    #[test]
    fn the_type_7_quantile_interpolates() {
        let values = [1.0, 2.0, 3.0, 4.0];
        let quantile = quantile_type7(&values, 0.05);
        assert!((quantile - 1.15).abs() < 1e-15, "{quantile}");
    }
}
