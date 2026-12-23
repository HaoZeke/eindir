//! Box bounds on N-dimensional points with sampling and clipping.

use ndarray::{Array1, ArrayView1};
use num_traits::Float;
use rand::Rng;
use rand_distr::uniform::SampleUniform;
use rand_distr::{Distribution, Uniform};

use crate::Error;

/// Box bounds on an N-dimensional position.
///
/// `Bounds` represents the hyperrectangle `[low, high]` inflated by `slack`
/// for membership tests, supporting uniform sampling and clipping. The
/// dimensionality `dims` matches `low.len() == high.len()`.
#[derive(Clone, Debug)]
pub struct Bounds<T: Float> {
    /// Lower corner of the box.
    pub low: Array1<T>,
    /// Upper corner of the box.
    pub high: Array1<T>,
    /// Tolerance for membership tests; a point is considered in-bounds if
    /// each coordinate is within `slack` of the corresponding `low`/`high`.
    pub slack: T,
    /// Number of dimensions, equal to `low.len()`.
    pub dims: usize,
}

impl<T> Bounds<T>
where
    T: Float + SampleUniform + 'static,
    Uniform<T>: Distribution<T>,
{
    /// Constructs the box `[low, high]` with membership tolerance `slack`.
    ///
    /// `low[i] == high[i]` is accepted. `slack` widens [`Bounds::contains`]
    /// only; [`Bounds::clip`] and [`Bounds::mkpoint`] use the box without it.
    ///
    /// # Panics
    ///
    /// Panics when `low` and `high` differ in length, when `slack` is
    /// negative, and when `low[i]` exceeds `high[i]` for any `i`.
    pub fn new(low: Array1<T>, high: Array1<T>, slack: T) -> Self {
        let dims = low.len();
        assert_eq!(low.len(), high.len(), "low and high have different shapes");
        assert!(slack >= T::zero(), "slack must be non-negative");
        if let Some(index) = low.iter().zip(high.iter()).position(|(&lo, &hi)| lo > hi) {
            panic!(
                "low[{index}] must be at most high[{index}]: low must not exceed high in any coordinate"
            );
        }
        Self {
            low,
            high,
            slack,
            dims,
        }
    }

    /// True if every coordinate of `x` lies within `slack` of the box.
    pub fn contains(&self, x: ArrayView1<T>) -> bool {
        x.len() == self.dims
            && x.iter()
                .enumerate()
                .all(|(i, &xi)| xi >= self.low[i] - self.slack && xi <= self.high[i] + self.slack)
    }

    /// Draws a uniform random point inside the box.
    ///
    /// A coordinate with `low[i] == high[i]` gets that value and takes nothing
    /// from `rng`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::OutOfBounds`] with the first `i` for which a bound is
    /// not finite, `low[i]` exceeds `high[i]` or `high[i] - low[i]` overflows.
    /// The coordinates before it are drawn by then, so `rng` has moved on.
    pub fn try_mkpoint<R: Rng>(&self, rng: &mut R) -> Result<Array1<T>, Error> {
        let mut point = Vec::with_capacity(self.dims);
        for i in 0..self.dims {
            let (low, high) = (self.low[i], self.high[i]);
            // `Uniform::new` excludes `high`, so it finds this interval empty.
            if low == high && low.is_finite() {
                point.push(low);
                continue;
            }
            let interval = Uniform::new(low, high).map_err(|reason| {
                Error::OutOfBounds(format!(
                    "low[{i}] and high[{i}] give no interval to sample: {reason:?}"
                ))
            })?;
            point.push(interval.sample(rng));
        }
        Ok(Array1::from_vec(point))
    }

    /// Draws the same point as [`Bounds::try_mkpoint`].
    ///
    /// # Panics
    ///
    /// Panics where [`Bounds::try_mkpoint`] returns an error, with its message:
    /// when a bound is not finite and when `high[i] - low[i]` overflows.
    pub fn mkpoint<R: Rng>(&self, rng: &mut R) -> Array1<T> {
        self.try_mkpoint(rng)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Clips each coordinate of `x` to the closed `[low, high]` interval.
    pub fn clip(&self, x: ArrayView1<T>) -> Array1<T> {
        assert_eq!(x.len(), self.dims, "point has the wrong dimension");
        Array1::from_iter(
            x.iter()
                .enumerate()
                .map(|(i, &xi)| xi.max(self.low[i]).min(self.high[i])),
        )
    }
}
