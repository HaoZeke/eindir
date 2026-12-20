//! N-dimensional Ackley: nearly flat outer region with a deep central well.

use crate::{Bounds, DifferentiableObjective, FPair, Objective, gradient::Gradient};
use ndarray::{Array1, ArrayView1};
use std::sync::OnceLock;

/// N-dimensional Ackley: a multi-modal benchmark with a sharp central well.
/// Domain `[-32.768, 32.768]^D`. Global minimum at the origin with value `0`.
pub struct Ackley<const D: usize> {
    bounds: Bounds<f64>,
    min: OnceLock<FPair<f64>>,
}

impl<const D: usize> Ackley<D> {
    const A: f64 = 20.0;
    const B: f64 = 0.2;

    /// Constructs an Ackley objective in `D` dimensions.
    pub fn new() -> Self {
        assert!(D > 0, "Ackley requires at least one dimension");
        Self {
            bounds: Bounds::new(
                Array1::from_vec(vec![-32.768; D]),
                Array1::from_vec(vec![32.768; D]),
                1e-9,
            ),
            min: OnceLock::new(),
        }
    }
}

impl<const D: usize> Default for Ackley<D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const D: usize> Objective<f64> for Ackley<D> {
    fn dim(&self) -> usize {
        D
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        let n = D as f64;
        let s = if let Some(xs) = x.as_slice() {
            rgsafemath_core::blue_norm2(xs) / n.sqrt()
        } else {
            let mut sum_sq = rgsafemath_core::Sum2::new();
            for &xi in x.iter() {
                sum_sq.add_prod(xi, xi);
            }
            (sum_sq.value() / n).sqrt()
        };
        // Exact half-angle identity: cos(2*pi*x) - 1 = -2 * sin^2(pi*x), avoiding
        // catastrophic cancellation near all integer coordinates where cos(2*pi*x) ~ 1.
        let mut sum_cos_m1 = rgsafemath_core::Sum2::new();
        for &xi in x.iter() {
            let sp = rgsafemath_core::sinpi_certified(xi);
            sum_cos_m1.add(-2.0 * sp * sp);
        }
        // Cancellation-free form: -A * expm1(-B * s) - e * expm1(avg(cos(2pi x) - 1))
        -Self::A * rgsafemath_core::expm1_certified(-Self::B * s)
            - std::f64::consts::E * rgsafemath_core::expm1_certified(sum_cos_m1.value() / n)
    }

    fn global_min(&self) -> Option<&FPair<f64>> {
        Some(self.min.get_or_init(|| FPair {
            pos: Array1::zeros(D),
            val: 0.0,
        }))
    }
}

impl<const D: usize> Gradient<f64> for Ackley<D> {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        let n = D as f64;
        let s = if let Some(xs) = x.as_slice() {
            rgsafemath_core::blue_norm2(xs) / n.sqrt()
        } else {
            let mut sum_sq = rgsafemath_core::Sum2::new();
            for &xi in x.iter() {
                sum_sq.add_prod(xi, xi);
            }
            (sum_sq.value() / n).sqrt()
        };
        let mut sum_cos_m1 = rgsafemath_core::Sum2::new();
        for &xi in x.iter() {
            let sp = rgsafemath_core::sinpi_certified(xi);
            sum_cos_m1.add(-2.0 * sp * sp);
        }

        let exp_term1 = rgsafemath_core::exp_certified(-Self::B * s);
        let exp_term2 = std::f64::consts::E * rgsafemath_core::exp_certified(sum_cos_m1.value() / n);

        let mut g = Array1::<f64>::zeros(D);
        let scale1 = if s > 1e-300 {
            Self::A * Self::B / (s * n) * exp_term1
        } else {
            0.0
        };
        let scale2 = (2.0 * std::f64::consts::PI / n) * exp_term2;

        for (i, &xi) in x.iter().enumerate() {
            g[i] = scale1 * xi + scale2 * rgsafemath_core::sinpi_certified(2.0 * xi);
        }
        g
    }
    fn dim(&self) -> usize {
        D
    }
}

impl<const D: usize> DifferentiableObjective<f64> for Ackley<D> {}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn ackley_tiny_displacement_no_cancellation() {
        let obj = Ackley::<4>::new();
        let eps = 1e-10_f64;
        let x = array![eps, -eps, eps, -eps];
        let val = obj.eval(x.view());
        // Exact Taylor expansion at x_i = +/- eps:
        //   f(x) = A*B*eps + (2*e*pi^2 - A*B^2/2)*eps^2 + O(eps^3)
        //        = 4e-10 + 5.3256740057e-19 + O(1e-30)
        let pi = std::f64::consts::PI;
        let expected =
            4.0 * eps + (2.0 * std::f64::consts::E * pi * pi - 0.4) * eps * eps;
        assert!(
            (val - expected).abs() / expected < 1e-14,
            "val={val:.17e}, expected={expected:.17e}"
        );
        let origin = Array1::<f64>::zeros(4);
        assert_eq!(obj.eval(origin.view()), 0.0);
        assert_eq!(obj.grad(origin.view()), Array1::<f64>::zeros(4));
    }
}
