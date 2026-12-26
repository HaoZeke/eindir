"""Round-trip tests for the eindir._core PyObjective / Bounds / FPair classes."""

import numpy as np
import pytest
import eindir
from eindir import _core as core


def test_bounds_construction_and_membership():
    b = core.Bounds(np.array([-1.0, -1.0]), np.array([1.0, 1.0]), 1e-6)
    assert b.dims == 2
    assert b.contains(np.array([0.0, 0.0]))
    assert b.contains(np.array([0.5, -0.5]))
    assert not b.contains(np.array([2.0, 0.0]))


def test_bounds_clip():
    b = core.Bounds(np.array([-1.0, -1.0]), np.array([1.0, 1.0]), 0.0)
    out = b.clip(np.array([2.0, -3.0]))
    assert np.allclose(out, np.array([1.0, -1.0]))


def test_fpair_round_trip():
    pos = np.array([0.5, -0.5])
    fp = core.FPair(pos, 3.14)
    assert np.allclose(fp.pos, pos)
    assert fp.val == 3.14


def test_py_objective_calls_python_callable():
    bounds = core.Bounds(np.array([-5.0, -5.0]), np.array([5.0, 5.0]), 1e-9)
    obj = core.PyObjective(lambda x: float(np.sum(x ** 2)), bounds)
    assert obj.dim == 2
    assert abs(obj.eval(np.array([0.0, 0.0])) - 0.0) < 1e-9
    assert abs(obj.eval(np.array([1.0, 2.0])) - 5.0) < 1e-9
    assert abs(obj.eval(np.array([3.0, 4.0])) - 25.0) < 1e-9


def test_py_objective_passes_on_what_goes_wrong_in_the_callables():
    import pytest

    bounds = core.Bounds(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    x = np.array([0.5, -0.5])

    def fail(x):
        raise RuntimeError("no value here")

    obj = core.PyObjective(fail, bounds, grad_fn=fail)
    with pytest.raises(RuntimeError, match="no value here"):
        obj.eval(x)
    with pytest.raises(RuntimeError, match="no value here"):
        obj.grad(x)

    obj = core.PyObjective(lambda x: "one", bounds, grad_fn=lambda x: [1.0, 2.0])
    with pytest.raises(TypeError):
        obj.eval(x)
    with pytest.raises(TypeError):
        obj.grad(x)

    with pytest.raises(ValueError, match="without a grad_fn"):
        core.PyObjective(lambda x: 0.0, bounds).grad(x)


def test_py_objective_bounds_round_trip():
    bounds = core.Bounds(np.array([-1.0, -1.0]), np.array([1.0, 1.0]), 1e-3)
    obj = core.PyObjective(lambda x: 0.0, bounds)
    b = obj.bounds
    assert b.dims == 2
    assert abs(b.slack - 1e-3) < 1e-9


def test_bounds_validation_raises_value_error_instead_of_panicking():
    import pytest

    with pytest.raises(ValueError, match="same length"):
        core.Bounds(np.array([0.0]), np.array([1.0, 2.0]))

    with pytest.raises(ValueError, match="at least one dimension"):
        core.Bounds(np.array([], dtype=np.float64), np.array([], dtype=np.float64))

    with pytest.raises(ValueError, match="slack"):
        core.Bounds(np.array([0.0]), np.array([1.0]), -0.1)

    with pytest.raises(ValueError, match="slack"):
        core.Bounds(np.array([0.0]), np.array([1.0]), float("nan"))

    with pytest.raises(ValueError, match="finite"):
        core.Bounds(np.array([float("nan")]), np.array([1.0]))

    with pytest.raises(ValueError, match="finite"):
        core.Bounds(np.array([0.0]), np.array([float("inf")]))

    with pytest.raises(ValueError, match="upper bound"):
        core.Bounds(np.array([2.0, 0.0]), np.array([1.0, 1.0]))

    b = core.Bounds(np.array([-1.0, -1.0]), np.array([1.0, 1.0]), 0.0)
    with pytest.raises(ValueError, match="length"):
        b.clip(np.array([0.0]))

    with pytest.raises(ValueError, match="finite"):
        core.low_discrepancy_points(np.array([float("nan")]), np.array([1.0]), 4)

    with pytest.raises(ValueError, match="finite"):
        core.shifted_low_discrepancy_points(np.array([0.0]), np.array([float("inf")]), 4)
