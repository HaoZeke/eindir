from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from typing import Any

from eindir.core.array_api import array_device, array_namespace, dlpack_device


@dataclass(frozen=True)
class TvmFfiTensorMetadata:
    shape: tuple[int, ...]
    dtype: str
    device: Any
    dlpack_device: tuple[int, int] | None


def _require_dlpack(array: Any) -> None:
    if not hasattr(array, "__dlpack__"):
        raise TypeError("array does not implement __dlpack__")


def _array_device(array: Any) -> Any:
    try:
        return array_device(array)
    except (AttributeError, TypeError, ValueError):
        return getattr(array, "device", None)


def _dlpack_device(array: Any) -> tuple[int, int] | None:
    device = getattr(array, "__dlpack_device__", None)
    if device is None:
        return None
    return device()


def _tvm_ffi_module(tvm_ffi: Any | None) -> Any:
    if tvm_ffi is not None:
        return tvm_ffi
    try:
        return import_module("tvm_ffi")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "tvm_ffi is optional; install apache-tvm-ffi or pass a module-like "
            "object with from_dlpack"
        ) from exc


def tvm_ffi_tensor(array: Any, *, tvm_ffi: Any | None = None) -> Any:
    _require_dlpack(array)
    module = _tvm_ffi_module(tvm_ffi)
    from_dlpack = getattr(module, "from_dlpack", None)
    if from_dlpack is None:
        raise TypeError("tvm_ffi object must provide from_dlpack")
    return from_dlpack(array)


def tvm_ffi_tensor_metadata(array: Any) -> TvmFfiTensorMetadata:
    _require_dlpack(array)
    return TvmFfiTensorMetadata(
        shape=tuple(int(dim) for dim in getattr(array, "shape", ())),
        dtype=str(getattr(array, "dtype", "")),
        device=_array_device(array),
        dlpack_device=_dlpack_device(array),
    )


class TvmFfiObjective:
    """An objective made of tvm-ffi functions, evaluated where its points live.

    ``value`` is called as ``f(x)`` and returns a number. ``gradient`` is called
    as ``g(x, out)`` and writes into ``out``. Both get tvm-ffi tensors on the
    memory of the arrays, so a point in device memory stays there. The library
    that defines the functions brings the runtime of the device.

    Each of the two is one function for every device, or a mapping from DLPack
    device types to functions (1 is the CPU, 2 is CUDA). A function is a callable
    or the name of a global function of tvm-ffi. In C++,
    ``eindir::tvm_ffi_objective`` makes an objective from the same functions.

    A point is a contiguous vector of float64, as in the C interface.
    """

    def __init__(
        self, value: Any, gradient: Any = None, *, tvm_ffi: Any | None = None
    ) -> None:
        self._tvm_ffi = _tvm_ffi_module(tvm_ffi)
        self._value = self._by_device(value)
        self._gradient = {} if gradient is None else self._by_device(gradient)

    def _by_device(self, functions: Any) -> dict[int | None, Any]:
        """Functions by device type. The one under None takes every device."""
        if not isinstance(functions, Mapping):
            functions = {None: functions}
        return {
            device: self._tvm_ffi.get_global_func(function)
            if isinstance(function, str)
            else function
            for device, function in functions.items()
        }

    def _call(self, functions: dict[int | None, Any], what: str, *arrays: Any) -> Any:
        x = arrays[0]
        device, _ = dlpack_device(x)
        function = functions.get(device, functions.get(None))
        if function is None:
            raise ValueError(f"no {what} for DLPack device type {device}")
        if x.ndim != 1 or x.dtype != array_namespace(x).float64:
            raise TypeError(
                f"x must be a float64 vector, got {x.dtype} of shape {tuple(x.shape)}"
            )
        return function(
            *(self._tvm_ffi.from_dlpack(a, require_contiguous=True) for a in arrays)
        )

    def eval(self, x: Any) -> float:
        """Value at ``x``."""
        return float(self._call(self._value, "value", x))

    def grad(self, x: Any) -> Any:
        """Gradient at ``x``, in a new array like ``x`` on its device."""
        out = array_namespace(x).empty_like(x)
        self._call(self._gradient, "gradient", x, out)
        return out


__all__ = [
    "TvmFfiObjective",
    "TvmFfiTensorMetadata",
    "tvm_ffi_tensor",
    "tvm_ffi_tensor_metadata",
]
