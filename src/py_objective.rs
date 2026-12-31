//! Adapter wrapping a Python callable into the Rust `Objective<f64>` trait.
//!
//! A point crosses as a contiguous slice of `f64` and is copied into an owned
//! array. A gradient may be a view with a stride, so its elements are copied
//! in order.

use crate::{Bounds, DifferentiableObjective, FPair, Objective, gradient::Gradient};
use ndarray::{Array1, ArrayView1};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Copies a point into a new NumPy array.
fn to_numpy<'py>(py: Python<'py>, point: ArrayView1<'_, f64>) -> Bound<'py, PyArray1<f64>> {
    match point.as_slice() {
        Some(slice) => PyArray1::from_slice(py, slice),
        None => PyArray1::from_vec(py, point.to_vec()),
    }
}

/// Copies a NumPy vector, which may be a view with a stride, in its order.
fn from_numpy(vector: numpy::ndarray::ArrayView1<'_, f64>) -> Array1<f64> {
    vector.iter().copied().collect()
}

fn validate_bounds_inputs(low: &[f64], high: &[f64], slack: f64) -> PyResult<()> {
    if low.len() != high.len() {
        return Err(PyValueError::new_err(
            "low and high must have the same length",
        ));
    }
    if low.is_empty() {
        return Err(PyValueError::new_err(
            "bounds must have at least one dimension",
        ));
    }
    if !slack.is_finite() || slack < 0.0 {
        return Err(PyValueError::new_err(
            "slack must be finite and non-negative",
        ));
    }
    for (index, (&lo, &hi)) in low.iter().zip(high.iter()).enumerate() {
        if !lo.is_finite() || !hi.is_finite() {
            return Err(PyValueError::new_err(format!(
                "bounds must be finite at index {index}: low={lo}, high={hi}"
            )));
        }
        if lo > hi {
            return Err(PyValueError::new_err(format!(
                "each upper bound must be greater than or equal to the lower bound (index {index}: low={lo} > high={hi})"
            )));
        }
    }
    Ok(())
}

/// pyo3-exposed wrapper around `Bounds<f64>` constructed from numpy arrays.
#[pyclass(name = "Bounds", from_py_object)]
#[derive(Clone)]
pub struct PyBounds {
    pub(crate) inner: Bounds<f64>,
}

#[pymethods]
impl PyBounds {
    #[new]
    #[pyo3(signature = (low, high, slack = 1e-6))]
    fn new(
        low: PyReadonlyArray1<'_, f64>,
        high: PyReadonlyArray1<'_, f64>,
        slack: f64,
    ) -> PyResult<Self> {
        let low_slice = low.as_slice()?;
        let high_slice = high.as_slice()?;
        validate_bounds_inputs(low_slice, high_slice, slack)?;
        let low = Array1::from_vec(low_slice.to_vec());
        let high = Array1::from_vec(high_slice.to_vec());
        let inner = Bounds::try_new(low, high, slack)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Ok(Self { inner })
    }

    #[getter]
    fn dims(&self) -> usize {
        self.inner.dims
    }

    #[getter]
    fn slack(&self) -> f64 {
        self.inner.slack
    }

    fn contains<'py>(&self, x: PyReadonlyArray1<'py, f64>) -> PyResult<bool> {
        let slice = x.as_slice()?;
        Ok(self.inner.contains(ArrayView1::from(slice)))
    }

    fn clip<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let slice = x.as_slice()?;
        if slice.len() != self.inner.dims {
            return Err(PyValueError::new_err(format!(
                "point has length {}, expected {}",
                slice.len(),
                self.inner.dims
            )));
        }
        let clipped = self.inner.clip(ArrayView1::from(slice));
        Ok(to_numpy(py, clipped.view()))
    }
}

/// pyo3-exposed wrapper around `FPair<f64>`.
#[pyclass(name = "FPair", from_py_object)]
#[derive(Clone)]
pub struct PyFPair {
    pub(crate) inner: FPair<f64>,
}

#[pymethods]
impl PyFPair {
    #[new]
    fn new(pos: PyReadonlyArray1<'_, f64>, val: f64) -> PyResult<Self> {
        let pos = Array1::from_vec(pos.as_slice()?.to_vec());
        Ok(Self {
            inner: FPair::new(pos, val),
        })
    }

    #[getter]
    fn pos<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        to_numpy(py, self.inner.pos.view())
    }

    #[getter]
    fn val(&self) -> f64 {
        self.inner.val
    }
}

/// Wraps a Python callable into the Rust `Objective<f64>` trait so the
/// SA driver loop can call user-defined Python objectives without leaving
/// Rust per evaluation.
///
/// When `grad_fn` is supplied at construction the object also implements
/// `Gradient<f64>` (native / analytic gradient, Ceres-style). Without a
/// supplied gradient, callers use `FiniteDiffGradient` explicitly.
#[pyclass(name = "PyObjective", unsendable)]
pub struct PyObjective {
    inner: Py<PyAny>,
    grad: Option<Py<PyAny>>,
    bounds: Bounds<f64>,
    dim: usize,
}

impl PyObjective {
    /// Calls the Python objective at `x`.
    ///
    /// # Errors
    ///
    /// Returns the exception that the callable raises, and a `TypeError` when
    /// what it returns is not a float.
    pub fn try_call(&self, x: ArrayView1<f64>) -> PyResult<f64> {
        Python::attach(|py| self.inner.call1(py, (to_numpy(py, x),))?.extract(py))
    }

    /// Calls the Python gradient at `x`.
    ///
    /// # Errors
    ///
    /// Returns the exception that the callable raises, a `TypeError` when what
    /// it returns is not a vector of float64, and a `ValueError` when the
    /// object was constructed without a `grad_fn`.
    pub fn try_call_grad(&self, x: ArrayView1<f64>) -> PyResult<Array1<f64>> {
        Python::attach(|py| {
            let gradient = self.call_grad(py, x)?;
            Ok(from_numpy(gradient.try_readonly()?.as_array()))
        })
    }

    /// The array that `grad_fn` returns at `x`.
    fn call_grad<'py>(
        &self,
        py: Python<'py>,
        x: ArrayView1<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let Some(grad_fn) = &self.grad else {
            return Err(PyValueError::new_err(
                "PyObjective was constructed without a grad_fn; supply grad_fn=... for native gradients (Ceres style) or wrap with FiniteDiffGradient",
            ));
        };
        // `FromPyObject` for an array reports a cast error, which is not `PyErr`.
        grad_fn
            .call1(py, (to_numpy(py, x),))?
            .extract(py)
            .map_err(Into::into)
    }
}

#[pymethods]
impl PyObjective {
    #[new]
    #[pyo3(signature = (fn_, bounds, grad_fn = None))]
    fn new(fn_: Py<PyAny>, bounds: PyBounds, grad_fn: Option<Py<PyAny>>) -> Self {
        let dim = bounds.inner.dims;
        Self {
            inner: fn_,
            grad: grad_fn,
            bounds: bounds.inner,
            dim,
        }
    }

    fn eval(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        self.try_call(ArrayView1::from(x.as_slice()?))
    }

    /// Native gradient (if one was supplied at construction).  Raises if
    /// this PyObjective has no grad_fn; callers should use
    /// FiniteDiffGradient in that case.
    fn grad<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.call_grad(py, ArrayView1::from(x.as_slice()?))
    }

    #[getter]
    fn dim(&self) -> usize {
        self.dim
    }

    #[getter]
    fn bounds(&self) -> PyBounds {
        PyBounds {
            inner: self.bounds.clone(),
        }
    }
}

impl Objective<f64> for PyObjective {
    fn dim(&self) -> usize {
        self.dim
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    /// # Panics
    ///
    /// Panics where [`PyObjective::try_call`] returns an error.
    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.try_call(x)
            .unwrap_or_else(|error| panic!("PyObjective callable gave no float: {error:?}"))
    }
}

impl Gradient<f64> for PyObjective {
    /// # Panics
    ///
    /// Panics where [`PyObjective::try_call_grad`] returns an error.
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.try_call_grad(x)
            .unwrap_or_else(|error| panic!("PyObjective grad callable gave no vector: {error:?}"))
    }
    fn dim(&self) -> usize {
        self.dim
    }
}

impl DifferentiableObjective<f64> for PyObjective {}

// `try_new` allows an empty box. A point set needs a dimension. Shape,
// NaN and ordering faults use the same `BoundsError` text as `Bounds`.
fn bounds_for_points(low: Vec<f64>, high: Vec<f64>) -> PyResult<Bounds<f64>> {
    let bounds = Bounds::try_new(Array1::from_vec(low), Array1::from_vec(high), 0.0)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    if bounds.dims == 0 {
        return Err(PyValueError::new_err(
            "bounds must have at least one dimension",
        ));
    }
    Ok(bounds)
}

/// Low-discrepancy points scaled to the supplied box bounds.
#[pyfunction]
#[pyo3(signature = (low, high, n, skip = 1))]
pub fn low_discrepancy_points(
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    n: usize,
    skip: u64,
) -> PyResult<Vec<Vec<f64>>> {
    let low = low.as_slice()?.to_vec();
    let high = high.as_slice()?.to_vec();
    validate_bounds_inputs(&low, &high, 0.0)?;
    let bounds = bounds_for_points(low, high)?;
    let points = crate::pointset::low_discrepancy_points(&bounds, n, skip);
    Ok(points.outer_iter().map(|row| row.to_vec()).collect())
}

/// Deterministically shifted low-discrepancy points scaled to box bounds.
#[pyfunction]
#[pyo3(signature = (low, high, n, skip = 1, seed = 0))]
pub fn shifted_low_discrepancy_points(
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    n: usize,
    skip: u64,
    seed: u64,
) -> PyResult<Vec<Vec<f64>>> {
    let low = low.as_slice()?.to_vec();
    let high = high.as_slice()?.to_vec();
    validate_bounds_inputs(&low, &high, 0.0)?;
    let bounds = bounds_for_points(low, high)?;
    let points = crate::pointset::shifted_low_discrepancy_points(&bounds, n, skip, seed);
    Ok(points.outer_iter().map(|row| row.to_vec()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gradient_with_a_stride_keeps_its_order() {
        // What `jacobian[:, 0]` is in NumPy.
        let jacobian = numpy::ndarray::arr2(&[[1.0, -1.0], [2.0, -2.0], [3.0, -3.0]]);
        let column = jacobian.column(0);
        assert!(column.as_slice().is_none());
        assert_eq!(from_numpy(column).to_vec(), [1.0, 2.0, 3.0]);
    }
}
