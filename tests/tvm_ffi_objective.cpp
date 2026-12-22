// An objective made of tvm-ffi functions evaluates each tensor on its device.
//
// The second device is made up: its tensors carry a slot number as `data`, so
// code that reads them as host memory faults.
#include <eindir-tvm-ffi.hpp>
#include <tvm/ffi/reflection/registry.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

using tvm::ffi::Function;

int failures = 0;

void check(bool holds, const char* what) {
    if (!holds) {
        std::fprintf(stderr, "FAIL: %s (eindir_last_error: %s)\n", what,
                     eindir_last_error());
        ++failures;
    }
}

bool last_error_has(const char* text) {
    return std::strstr(eindir_last_error(), text) != nullptr;
}

std::array<std::array<double, 2>, 4> far_memory{};

void* far(std::uintptr_t slot) { return reinterpret_cast<void*>(slot); }

double* on_host(const DLTensor* x) { return static_cast<double*>(x->data); }

double* on_far_device(const DLTensor* x) {
    return far_memory.at(reinterpret_cast<std::uintptr_t>(x->data)).data();
}

double sum_of_squares(const double* x) { return x[0] * x[0] + x[1] * x[1]; }

void twice(const double* x, double* out) {
    out[0] = 2.0 * x[0];
    out[1] = 2.0 * x[1];
}

/// What a library does that has kernels for one device each.
TVM_FFI_STATIC_INIT_BLOCK() {
    namespace refl = tvm::ffi::reflection;
    refl::GlobalDef()
        .def("test.energy.cpu", [](DLTensor* x) { return sum_of_squares(on_host(x)); })
        .def("test.energy.cuda", [](DLTensor* x) { return sum_of_squares(on_far_device(x)); })
        .def("test.gradient.cpu", [](DLTensor* x, DLTensor* out) { twice(on_host(x), on_host(out)); })
        .def("test.gradient.cuda", [](DLTensor* x, DLTensor* out) {
            twice(on_far_device(x), on_far_device(out));
        });
}

struct Vector {
    std::int64_t length = 2;
    DLManagedTensorVersioned tensor{};

    Vector(void* data, DLDeviceType device) {
        tensor.version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
        tensor.dl_tensor.data = data;
        tensor.dl_tensor.device = {device, 0};
        tensor.dl_tensor.ndim = 1;
        tensor.dl_tensor.dtype = {kDLFloat, 64, 1};
        tensor.dl_tensor.shape = &length;
    }
    Vector(const Vector&) = delete;
    Vector& operator=(const Vector&) = delete;

    operator DLManagedTensorVersioned*() { return &tensor; }
};

eindir_objective_descriptor_t units() {
    eindir_objective_descriptor_t descriptor{};
    descriptor.schema_id = "eindir.objective-descriptor.v1";
    descriptor.producer_id = "test";
    descriptor.length_unit = "angstrom";
    descriptor.energy_unit = "eV";
    descriptor.energy_sign = 1;
    descriptor.gradient_sign = 1;
    descriptor.tensor_dtype_code = EINDIR_TENSOR_DTYPE_FLOAT;
    descriptor.tensor_dtype_bits = 64;
    descriptor.tensor_dtype_lanes = 1;
    descriptor.tensor_layout = EINDIR_TENSOR_LAYOUT_CONTIGUOUS;
    descriptor.callback_lifetime = EINDIR_CALLBACK_LIFETIME_BORROWED_SYNC;
    return descriptor;
}

struct Objective {
    eindir_objective_t* handle;

    Objective(eindir::TvmFfiFunctions value, eindir::TvmFfiFunctions gradient) {
        double low[] = {-5.0, -5.0};
        double high[] = {5.0, 5.0};
        handle = eindir::tvm_ffi_objective(2, Vector(low, kDLCPU),
                                           Vector(high, kDLCPU), std::move(value),
                                           std::move(gradient), units());
    }
    Objective(const Objective&) = delete;
    Objective& operator=(const Objective&) = delete;
    ~Objective() { eindir_objective_free(handle); }
};

void both_devices() {
    Objective objective({{kDLCPU, Function::GetGlobalRequired("test.energy.cpu")},
                         {kDLCUDA, Function::GetGlobalRequired("test.energy.cuda")}},
                        {{kDLCPU, Function::GetGlobalRequired("test.gradient.cpu")},
                         {kDLCUDA, Function::GetGlobalRequired("test.gradient.cuda")}});
    check(objective.handle != nullptr, "an objective for two devices");
    const eindir_objective_descriptor_t* offers = eindir_objective_descriptor(objective.handle);
    check(offers->tensor_device_type == EINDIR_TENSOR_DEVICE_ANY, "it takes any device");
    check(offers->operations ==
              (EINDIR_OBJECTIVE_OPERATION_ENERGY | EINDIR_OBJECTIVE_OPERATION_FORCES),
          "it offers a value and a gradient");
    check(std::string(offers->energy_unit) == "eV", "it keeps the units");

    double point[] = {3.0, -4.0};
    double slope[] = {0.0, 0.0};
    double value = NAN;
    check(eindir_objective_eval(objective.handle, Vector(point, kDLCPU), &value) ==
                  EINDIR_SUCCESS &&
              value == 25.0,
          "the value on the host");
    check(eindir_objective_grad(objective.handle, Vector(point, kDLCPU),
                                Vector(slope, kDLCPU)) == EINDIR_SUCCESS &&
              slope[0] == 6.0 && slope[1] == -8.0,
          "the gradient on the host");

    far_memory[1] = {1.0, 2.0};
    check(eindir_objective_eval(objective.handle, Vector(far(1), kDLCUDA), &value) ==
                  EINDIR_SUCCESS &&
              value == 5.0,
          "the value on the device");
    check(eindir_objective_grad(objective.handle, Vector(far(1), kDLCUDA),
                                Vector(far(2), kDLCUDA)) == EINDIR_SUCCESS &&
              far_memory[2][0] == 2.0 && far_memory[2][1] == 4.0,
          "the gradient on the device");

    check(eindir_objective_eval(objective.handle, Vector(far(1), kDLROCM), &value) ==
                  EINDIR_INVALID_PARAMETER &&
              last_error_has("no function for DLPack device type 10"),
          "a device without a function");
}

void one_device() {
    Objective objective({{kDLCUDA, Function::GetGlobalRequired("test.energy.cuda")}}, {});
    const eindir_objective_descriptor_t* offers = eindir_objective_descriptor(objective.handle);
    check(offers->tensor_device_type == kDLCUDA, "it takes the one device");
    check(offers->operations == EINDIR_OBJECTIVE_OPERATION_ENERGY, "it offers a value only");
    check(eindir_objective_has_grad(objective.handle) == 0, "it has no gradient");
    double point[] = {3.0, -4.0};
    double value = NAN;
    check(eindir_objective_eval(objective.handle, Vector(point, kDLCPU), &value) ==
                  EINDIR_INVALID_PARAMETER &&
              last_error_has("x device_type must be kDLCUDA, got CPU"),
          "a host tensor for it");
}

void one_function_for_every_device() {
    Function energy = Function::FromTyped([](DLTensor* x) {
        return sum_of_squares(x->device.device_type == kDLCPU ? on_host(x) : on_far_device(x));
    });
    Objective objective({{EINDIR_TENSOR_DEVICE_ANY, energy}}, {});
    double point[] = {3.0, -4.0};
    double value = NAN;
    check(eindir_objective_eval(objective.handle, Vector(point, kDLCPU), &value) ==
                  EINDIR_SUCCESS &&
              value == 25.0,
          "one function on the host");
    far_memory[3] = {2.0, 2.0};
    check(eindir_objective_eval(objective.handle, Vector(far(3), kDLCUDA), &value) ==
                  EINDIR_SUCCESS &&
              value == 8.0,
          "one function on the device");
}

void errors_become_statuses() {
    Objective objective(
        {{kDLCPU, Function::FromTyped([](DLTensor*) -> double {
              TVM_FFI_THROW(ValueError) << "the atoms overlap";
              TVM_FFI_UNREACHABLE();
          })},
         {kDLCUDA, Function::FromTyped([](DLTensor*) { return tvm::ffi::String("no number"); })}},
        {{kDLCPU, Function::FromTyped([](DLTensor*, DLTensor*) {
              throw std::runtime_error("the device is out of memory");
          })}});
    double point[] = {3.0, -4.0};
    double slope[] = {0.0, 0.0};
    double value = NAN;
    check(eindir_objective_eval(objective.handle, Vector(point, kDLCPU), &value) ==
                  EINDIR_INTERNAL_ERROR &&
              last_error_has("the atoms overlap") && std::isnan(value),
          "an error in the value");
    check(eindir_objective_eval(objective.handle, Vector(far(1), kDLCUDA), &value) ==
                  EINDIR_INTERNAL_ERROR &&
              std::isnan(value),
          "a value that is no number");
    check(eindir_objective_grad(objective.handle, Vector(point, kDLCPU),
                                Vector(slope, kDLCPU)) == EINDIR_INTERNAL_ERROR &&
              last_error_has("the device is out of memory"),
          "an error in the gradient");
}

void the_functions_live_as_long_as_the_objective() {
    auto owned = std::make_shared<int>(0);
    const auto counting = [&owned] {
        return Function::FromTyped([owned](DLTensor*) { return ++*owned; });
    };
    {
        Objective objective({{kDLCPU, counting()}}, {});
        check(owned.use_count() == 2, "the objective holds its function");
        double point[] = {3.0, -4.0};
        double value = NAN;
        eindir_objective_eval(objective.handle, Vector(point, kDLCPU), &value);
        check(value == 1.0, "an integer is a number");
    }
    check(owned.use_count() == 1, "a freed objective lets go of its function");

    double low[] = {1.0, 1.0};
    double high[] = {0.0, 0.0};
    check(eindir::tvm_ffi_objective(2, Vector(low, kDLCPU), Vector(high, kDLCPU),
                                    {{kDLCPU, counting()}}, {}, units()) == nullptr &&
              last_error_has("bounds_low[0] (1) > bounds_high[0] (0)"),
          "refused bounds");
    check(owned.use_count() == 1, "a refused objective lets go of its function");
    check(Objective({}, {}).handle == nullptr && last_error_has("value has no function"),
          "an objective without a value");
}

}  // namespace

int main() {
    both_devices();
    one_device();
    one_function_for_every_device();
    errors_become_statuses();
    the_functions_live_as_long_as_the_objective();
    return failures == 0 ? 0 : 1;
}
