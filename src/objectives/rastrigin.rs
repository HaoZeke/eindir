//! N-dimensional Rastrigin: highly multimodal benchmark.

use crate::{Bounds, DifferentiableObjective, FPair, Objective, gradient::Gradient};
use ndarray::{Array1, ArrayView1};
use std::sync::OnceLock;

/// N-dimensional Rastrigin: `A * D + sum_i (x_i^2 - A * cos(2 * pi * x_i))`
/// with `A = 10`. Domain `[-5.12, 5.12]^D`. Global minimum at the origin
/// with value `0`.
pub struct Rastrigin<const D: usize> {
    bounds: Bounds<f64>,
    min: OnceLock<FPair<f64>>,
}

impl<const D: usize> Rastrigin<D> {
    const A: f64 = 10.0;

    /// Constructs a Rastrigin objective in `D` dimensions.
    pub fn new() -> Self {
        Self {
            bounds: Bounds::new(
                Array1::from_vec(vec![-5.12; D]),
                Array1::from_vec(vec![5.12; D]),
                1e-9,
            ),
            min: OnceLock::new(),
        }
    }
}

impl<const D: usize> Default for Rastrigin<D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const D: usize> Objective<f64> for Rastrigin<D> {
    fn dim(&self) -> usize {
        D
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        // Exact non-negative half-angle form:
        // A * (1 - cos(2 * pi * xi)) = 2 * A * sin^2(pi * xi)
        // Eliminates A*D - A*sum(cos) catastrophic cancellation near integer minima,
        // and compensated Sum2 eliminates summation drift in high dimension.
        let mut acc = rgsafemath_core::Sum2::new();
        for &xi in x.iter() {
            let sp = rgsafemath_core::sinpi_certified(xi);
            acc.add_prod(xi, xi);
            acc.add(2.0 * Self::A * sp * sp);
        }
        super::nonnegative_total(&acc)
    }

    fn global_min(&self) -> Option<&FPair<f64>> {
        Some(self.min.get_or_init(|| FPair {
            pos: Array1::zeros(D),
            val: 0.0,
        }))
    }
}

impl<const D: usize> Gradient<f64> for Rastrigin<D> {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        // grad_i = 2 x_i + 2 π A sin(2 π x_i); sinpi_certified gives exact 0 at integers.
        x.mapv(|xi| {
            2.0 * xi
                + 2.0 * std::f64::consts::PI * Self::A * rgsafemath_core::sinpi_certified(2.0 * xi)
        })
    }
    fn dim(&self) -> usize {
        D
    }
}

impl<const D: usize> DifferentiableObjective<f64> for Rastrigin<D> {}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn rastrigin_tiny_displacement_no_cancellation() {
        let obj = Rastrigin::<4>::new();
        let eps = 1e-10_f64;
        let x = array![eps, -eps, eps, -eps];
        let val = obj.eval(x.view());
        // Exact asymptotic: 4 * eps^2 * (1 + 2 * 10 * pi^2)
        let expected = 4.0 * eps * eps * (1.0 + 20.0 * std::f64::consts::PI * std::f64::consts::PI);
        assert!(
            (val - expected).abs() / expected < 1e-14,
            "val={val:e}, expected={expected:e}"
        );
        let origin = Array1::<f64>::zeros(4);
        assert_eq!(obj.eval(origin.view()), 0.0);
        assert_eq!(obj.grad(origin.view()), Array1::<f64>::zeros(4));
    }
}
