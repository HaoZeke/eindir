import numpy as np
import pytest

from eindir.core.tvm_ffi import (
    TvmFfiObjective,
    TvmFfiTensorMetadata,
    tvm_ffi_tensor,
    tvm_ffi_tensor_metadata,
)


class _FakeTvmFfi:
    def __init__(self):
        self.arrays = []

    def from_dlpack(self, array):
        self.arrays.append(array)
        return ("tvm", array)


def test_tvm_ffi_tensor_uses_dlpack_provider_without_required_dependency():
    array = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)
    fake = _FakeTvmFfi()

    converted = tvm_ffi_tensor(array, tvm_ffi=fake)

    assert converted == ("tvm", array)
    assert fake.arrays == [array]


def test_tvm_ffi_tensor_metadata_reports_dlpack_boundary():
    array = np.asarray([[1.0, 2.0]], dtype=np.float32)

    metadata = tvm_ffi_tensor_metadata(array)

    assert isinstance(metadata, TvmFfiTensorMetadata)
    assert metadata.shape == (1, 2)
    assert metadata.dtype == "float32"
    assert metadata.dlpack_device == (1, 0)


def test_tvm_ffi_tensor_rejects_non_dlpack_objects():
    with pytest.raises(TypeError, match="__dlpack__"):
        tvm_ffi_tensor([1.0, 2.0], tvm_ffi=_FakeTvmFfi())


CPU, CUDA = 1, 2


@pytest.fixture
def tvm_ffi():
    return pytest.importorskip("tvm_ffi")


def sum_of_squares(x):
    return float(np.sum(np.from_dlpack(x) ** 2))


def twice(x, out):
    np.from_dlpack(out)[:] = 2.0 * np.from_dlpack(x)


def test_objective_calls_tvm_ffi_functions_on_the_memory_of_the_point(tvm_ffi):
    x = np.array([3.0, -4.0])

    def value(tensor):
        assert isinstance(tensor, tvm_ffi.Tensor)
        assert np.shares_memory(np.from_dlpack(tensor), x)
        return sum_of_squares(tensor)

    objective = TvmFfiObjective(value, twice)

    assert objective.eval(x) == 25.0
    gradient = objective.grad(x)
    assert isinstance(gradient, np.ndarray)
    assert gradient.tolist() == [6.0, -8.0]
    assert x.tolist() == [3.0, -4.0]


def test_objective_finds_functions_by_their_global_name(tvm_ffi):
    tvm_ffi.register_global_func("eindir.test.value", sum_of_squares, override=True)
    tvm_ffi.register_global_func("eindir.test.gradient", twice, override=True)
    objective = TvmFfiObjective({CPU: "eindir.test.value"}, {CPU: "eindir.test.gradient"})

    assert objective.eval(np.array([1.0, 2.0])) == 5.0
    assert objective.grad(np.array([1.0, 2.0])).tolist() == [2.0, 4.0]
    with pytest.raises(ValueError, match="eindir.test.missing"):
        TvmFfiObjective("eindir.test.missing")


@pytest.mark.parametrize(
    ("x", "error", "message"),
    [
        ([1.0, 2.0], TypeError, "__dlpack_device__"),
        (np.array([1.0, 2.0], dtype=np.float32), TypeError, "float32"),
        (np.array([[1.0, 2.0]]), TypeError, r"shape \(1, 2\)"),
        # tvm-ffi documents ValueError and raises RuntimeError.
        (np.arange(6.0)[::2], (ValueError, RuntimeError), "contiguous"),
    ],
)
def test_objective_refuses_a_point_that_is_no_contiguous_float64_vector(
    tvm_ffi, x, error, message
):
    def value(_):
        pytest.fail("the function got a point that it cannot read")

    with pytest.raises(error, match=message):
        TvmFfiObjective(value).eval(x)


class _CudaVector:
    """A vector that says it is on the second CUDA device."""

    class _Namespace:
        float64 = np.dtype(np.float64)

        @staticmethod
        def empty_like(x):
            return _CudaVector(np.empty_like(x.memory))

    def __init__(self, values):
        self.memory = np.asarray(values)
        self.ndim, self.shape, self.dtype = (
            self.memory.ndim,
            self.memory.shape,
            self.memory.dtype,
        )

    def __array_namespace__(self, api_version=None):
        return self._Namespace

    def __dlpack_device__(self):
        return (CUDA, 1)


class _PassThroughTvmFfi:
    """No tensor can be made for a device that is not there."""

    @staticmethod
    def from_dlpack(array, *, require_contiguous=False):
        return array


def test_objective_picks_the_function_for_the_device_of_the_point():
    def cuda_twice(x, out):
        assert isinstance(x, _CudaVector) and isinstance(out, _CudaVector)
        out.memory[:] = 2.0 * x.memory

    objective = TvmFfiObjective(
        {CPU: lambda x: x.sum(), CUDA: lambda x: -x.memory.sum()},
        {CUDA: cuda_twice},
        tvm_ffi=_PassThroughTvmFfi(),
    )

    assert objective.eval(np.array([1.0, 2.0])) == 3.0
    assert objective.eval(_CudaVector([1.0, 2.0])) == -3.0
    gradient = objective.grad(_CudaVector([1.0, 2.0]))
    assert isinstance(gradient, _CudaVector)
    assert gradient.memory.tolist() == [2.0, 4.0]
    with pytest.raises(ValueError, match="no gradient for DLPack device type 1"):
        objective.grad(np.array([1.0, 2.0]))


def test_objective_without_a_function_for_the_point_says_so():
    objective = TvmFfiObjective({CUDA: abs}, tvm_ffi=_PassThroughTvmFfi())
    with pytest.raises(ValueError, match="no value for DLPack device type 1"):
        objective.eval(np.array([1.0]))
    with pytest.raises(ValueError, match="no gradient for DLPack device type 2"):
        objective.grad(_CudaVector([1.0]))
