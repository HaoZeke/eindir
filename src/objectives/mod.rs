//! Builtin objective-function implementations for benchmarking and tests.

pub mod ackley;
pub mod rastrigin;
pub mod rosenbrock;
pub mod styblinski_tang;

pub use ackley::Ackley;
pub use rastrigin::Rastrigin;
pub use rosenbrock::Rosenbrock;
pub use styblinski_tang::StybTang2D;

/// Value of a compensated sum whose terms are all at least zero.
///
/// The correction of an overflowed sum is NaN, while its running part is `+inf`,
/// which is the value of the objective there. A NaN term makes both parts NaN.
fn nonnegative_total(acc: &rgsafemath_core::Sum2) -> f64 {
    let value = acc.value();
    if value.is_nan() { acc.raw_sum() } else { value }
}
