#pragma once

/**
 * \file eindir-tvm-ffi.hpp
 * \brief Makes an `eindir_objective_t` from tvm-ffi functions.
 *
 * The objective picks a function by the device in the DLPack tensor that it is
 * called with and passes that tensor on, so a point in device memory is
 * evaluated there. The library that defines the function brings the runtime of
 * the device. eindir-core links neither that runtime nor tvm-ffi: only a
 * program that includes this header links tvm_ffi.
 *
 * Needs C++17 and the headers of tvm-ffi 0.1, which contain DLPack.
 */

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <string>
#include <utility>

#include "eindir-core.h"

namespace eindir {

/// Functions by the DLPack device type of the tensors that they take. The entry
/// under `EINDIR_TENSOR_DEVICE_ANY` takes the tensors that no other entry does.
using TvmFfiFunctions = std::map<std::int32_t, tvm::ffi::Function>;

namespace detail {

struct TvmFfiObjective {
    TvmFfiFunctions value;
    TvmFfiFunctions gradient;
    eindir_objective_descriptor_t descriptor;

    /// Runs `use(function, x)` with the function for the device of `x`. No
    /// exception may cross the C ABI, so it becomes a status and a message.
    template <typename Use>
    static eindir_status_t dispatch(const TvmFfiFunctions& functions,
                                    const DLManagedTensorVersioned* x,
                                    Use&& use) noexcept {
        try {
            const std::int32_t device = x->dl_tensor.device.device_type;
            auto entry = functions.find(device);
            if (entry == functions.end()) {
                entry = functions.find(EINDIR_TENSOR_DEVICE_ANY);
            }
            if (entry == functions.end()) {
                const std::string message =
                    "tvm_ffi_objective: no function for DLPack device type " +
                    std::to_string(device);
                eindir_set_last_error(message.c_str());
                return EINDIR_INVALID_PARAMETER;
            }
            // Functions take DLTensor* also for tensors that they only read.
            use(entry->second, const_cast<DLTensor*>(&x->dl_tensor));
            return EINDIR_SUCCESS;
        } catch (const std::exception& error) {
            eindir_set_last_error(error.what());
        } catch (...) {
            eindir_set_last_error("tvm_ffi_objective: unknown exception");
        }
        return EINDIR_INTERNAL_ERROR;
    }

    static eindir_status_t eval(void* self, const DLManagedTensorVersioned* x,
                                double* value_out) {
        return dispatch(static_cast<TvmFfiObjective*>(self)->value, x,
                        [&](const tvm::ffi::Function& f, DLTensor* point) {
                            *value_out = f(point).cast<double>();
                        });
    }

    static eindir_status_t grad(void* self, const DLManagedTensorVersioned* x,
                                DLManagedTensorVersioned* grad_out) {
        return dispatch(static_cast<TvmFfiObjective*>(self)->gradient, x,
                        [&](const tvm::ffi::Function& f, DLTensor* point) {
                            f(point, &grad_out->dl_tensor);
                        });
    }

    static void destroy(void* self) {
        delete static_cast<TvmFfiObjective*>(self);
    }
};

}  // namespace detail

/**
 * Makes an objective from tvm-ffi functions.
 *
 * - `low` and `high` are the bounds, as in `eindir_objective_new`.
 * - A function in `value` is called as `f(DLTensor* x)` and returns a number.
 * - A function in `gradient` is called as `g(DLTensor* x, DLTensor* grad_out)`
 *   and writes into `grad_out`, which is on the device of `x`. Without entries
 *   the objective has no gradient.
 * - `descriptor` states the producer, the units and the signs. It is copied, but
 *   its strings must outlive the objective. Its `operations` and
 *   `tensor_device_type` are replaced by what the functions offer: the device
 *   of the only entry in `value`, or `EINDIR_TENSOR_DEVICE_ANY` for several.
 *
 * Returns NULL and sets `eindir_last_error()` when `value` is empty or
 * `eindir_objective_new` refuses the bounds. `eindir_objective_free` frees the
 * objective and lets go of the functions.
 */
inline eindir_objective_t* tvm_ffi_objective(
    std::size_t dim, const DLManagedTensorVersioned* low,
    const DLManagedTensorVersioned* high, TvmFfiFunctions value,
    TvmFfiFunctions gradient, const eindir_objective_descriptor_t& descriptor) {
    if (value.empty()) {
        eindir_set_last_error("tvm_ffi_objective: value has no function");
        return nullptr;
    }
    std::unique_ptr<detail::TvmFfiObjective> state(new detail::TvmFfiObjective{
        std::move(value), std::move(gradient), descriptor});
    state->descriptor.tensor_device_type = state->value.size() == 1
                                               ? state->value.begin()->first
                                               : EINDIR_TENSOR_DEVICE_ANY;
    state->descriptor.operations = EINDIR_OBJECTIVE_OPERATION_ENERGY;
    if (!state->gradient.empty()) {
        state->descriptor.operations |= EINDIR_OBJECTIVE_OPERATION_FORCES;
    }
    eindir_objective_t* objective = eindir_objective_new(
        dim, low, high, detail::TvmFfiObjective::eval,
        state->gradient.empty() ? nullptr : detail::TvmFfiObjective::grad,
        state.get(), detail::TvmFfiObjective::destroy);
    if (objective != nullptr) {
        objective->descriptor = &state.release()->descriptor;
    }
    return objective;
}

}  // namespace eindir
