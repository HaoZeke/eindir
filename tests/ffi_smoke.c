#include <eindir-core.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static enum eindir_status_t noop_eval(void *user_data,
                                      const struct DLManagedTensorVersioned *x,
                                      double *value_out) {
    (void)user_data;
    (void)x;
    (void)value_out;
    return EINDIR_SUCCESS;
}

static int fail(const char *what) {
    const char *err = eindir_last_error();
    fprintf(stderr, "FAIL: %s (eindir_last_error: %s)\n", what,
            err != NULL ? err : "(null)");
    return 1;
}

static double from_bits(uint64_t bits) {
    double value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

/* Borrowed 1-D tensor. shape and strides must outlive the returned value. */
static struct DLManagedTensorVersioned make_tensor(void *data, int64_t *shape,
                                                   int64_t *strides,
                                                   DLDeviceType device,
                                                   DLDataTypeCode code,
                                                   uint8_t bits, uint16_t lanes,
                                                   uint64_t byte_offset) {
    struct DLManagedTensorVersioned tensor;
    memset(&tensor, 0, sizeof tensor);
    tensor.version.major = DLPACK_MAJOR_VERSION;
    tensor.version.minor = DLPACK_MINOR_VERSION;
    tensor.dl_tensor.data = data;
    tensor.dl_tensor.device.device_type = device;
    tensor.dl_tensor.device.device_id = 0;
    tensor.dl_tensor.ndim = 1;
    tensor.dl_tensor.dtype.code = code;
    tensor.dl_tensor.dtype.bits = bits;
    tensor.dl_tensor.dtype.lanes = lanes;
    tensor.dl_tensor.shape = shape;
    tensor.dl_tensor.strides = strides;
    tensor.dl_tensor.byte_offset = byte_offset;
    return tensor;
}

static struct DLManagedTensorVersioned f64_vector(double *data, int64_t *shape) {
    return make_tensor(data, shape, NULL, kDLCPU, kDLFloat, 64, 1, 0);
}

static int expect_reject(uintptr_t dim, struct DLManagedTensorVersioned *low,
                         struct DLManagedTensorVersioned *high,
                         const char *needle) {
    struct eindir_objective_t *obj;
    const char *err;
    obj = eindir_objective_new(dim, low, high, noop_eval, NULL, NULL, NULL);
    if (obj != NULL) {
        eindir_objective_free(obj);
        fprintf(stderr, "FAIL: expected NULL for \"%s\"\n", needle);
        return 1;
    }
    err = eindir_last_error();
    if (err == NULL || strstr(err, needle) == NULL) {
        fprintf(stderr, "FAIL: error \"%s\" does not contain \"%s\"\n",
                err != NULL ? err : "(null)", needle);
        return 1;
    }
    return 0;
}

struct objective_align_probe {
    char pad;
    struct eindir_objective_t obj;
};

static int abi_check(void) {
    const eindir_abi_stamp_t stamp = eindir_core_abi_stamp();
    eindir_abi_stamp_t probe;
    const size_t expected_align = offsetof(struct objective_align_probe, obj);
    uint32_t minor;

    if (strcmp(eindir_core_abi_family(), "eindir.objective") != 0 ||
        stamp.abi_major != EINDIR_ABI_MAJOR ||
        stamp.abi_minor != EINDIR_ABI_MINOR ||
        stamp.objective_layout != EINDIR_OBJECTIVE_LAYOUT ||
        stamp.objective_size != sizeof(struct eindir_objective_t) ||
        stamp.objective_align != expected_align ||
        stamp.dlpack_major != EINDIR_DLPACK_MAJOR ||
        stamp.dlpack_minor != EINDIR_DLPACK_MINOR ||
        stamp.features != EINDIR_ABI_FEATURES ||
        eindir_core_abi_compatible(&stamp) != 1) {
        return fail("runtime ABI stamp disagrees with header constants or layout");
    }

    if (eindir_core_abi_compatible(NULL) != 0) {
        return fail("NULL ABI stamp was accepted");
    }

    /* Additive minor revisions up to EINDIR_ABI_MINOR must be compatible. */
    for (minor = 0; minor <= stamp.abi_minor; ++minor) {
        probe = stamp;
        probe.abi_minor = minor;
        if (eindir_core_abi_compatible(&probe) != 1) {
            return fail("compatible additive ABI minor was rejected");
        }
    }

    /* Required feature subsets must be accepted. */
    probe = stamp;
    probe.features = 0;
    if (eindir_core_abi_compatible(&probe) != 1) {
        return fail("zero feature bitset was rejected");
    }
    probe.features = EINDIR_ABI_FEATURE_GRADIENT;
    if (eindir_core_abi_compatible(&probe) != 1) {
        return fail("gradient feature subset was rejected");
    }
    probe.features = EINDIR_ABI_FEATURE_GRADIENT | EINDIR_ABI_FEATURE_BATCH;
    if (eindir_core_abi_compatible(&probe) != 1) {
        return fail("gradient|batch feature subset was rejected");
    }

    /* Incompatible majors, newer minors, layout/size/align, DLPack, and unknown features must be rejected. */
    probe = stamp;
    probe.abi_major = stamp.abi_major + 1;
    if (eindir_core_abi_compatible(&probe) != 0) {
        return fail("incompatible ABI major was accepted");
    }
    probe = stamp;
    probe.abi_minor = stamp.abi_minor + 1;
    if (eindir_core_abi_compatible(&probe) != 0) {
        return fail("unsupported future ABI minor was accepted");
    }
    probe = stamp;
    probe.objective_layout = stamp.objective_layout + 1;
    if (eindir_core_abi_compatible(&probe) != 0) {
        return fail("mismatched objective_layout was accepted");
    }
    probe = stamp;
    probe.objective_size = stamp.objective_size + 1;
    if (eindir_core_abi_compatible(&probe) != 0) {
        return fail("mismatched objective_size was accepted");
    }
    probe = stamp;
    probe.objective_align = stamp.objective_align * 2;
    if (eindir_core_abi_compatible(&probe) != 0) {
        return fail("mismatched objective_align was accepted");
    }
    probe = stamp;
    probe.dlpack_major = stamp.dlpack_major + 1;
    if (eindir_core_abi_compatible(&probe) != 0) {
        return fail("incompatible DLPack major was accepted");
    }
    probe = stamp;
    probe.dlpack_minor = stamp.dlpack_minor + 1;
    if (eindir_core_abi_compatible(&probe) != 0) {
        return fail("unsupported future DLPack minor was accepted");
    }
    probe = stamp;
    probe.features = stamp.features | (UINT64_C(1) << 60);
    if (eindir_core_abi_compatible(&probe) != 0) {
        return fail("unknown ABI feature bit was accepted");
    }

    printf("%s abi=%u.%u layout=%u dlpack=%u.%u features=%llu\n",
           eindir_core_version(), stamp.abi_major, stamp.abi_minor,
           stamp.objective_layout, stamp.dlpack_major, stamp.dlpack_minor,
           (unsigned long long)stamp.features);
    return 0;
}

/* Non-zero, f64-aligned byte_offset selects the values after the first. */
static int accept_aligned_byte_offset(void) {
    double low_storage[3] = {42.0, -3.0, -4.0};
    double high_storage[3] = {42.0, 5.0, 6.0};
    double out_low[2];
    double out_high[2];
    int64_t shape = 2;
    int64_t out_shape = 2;
    struct DLManagedTensorVersioned low;
    struct DLManagedTensorVersioned high;
    struct DLManagedTensorVersioned out;
    struct eindir_objective_t *obj;
    low = make_tensor(low_storage, &shape, NULL, kDLCPU, kDLFloat, 64, 1,
                      sizeof(double));
    high = make_tensor(high_storage, &shape, NULL, kDLCPU, kDLFloat, 64, 1,
                       sizeof(double));
    obj = eindir_objective_new(2, &low, &high, noop_eval, NULL, NULL, NULL);
    if (obj == NULL) {
        return fail("aligned non-zero byte_offset was rejected");
    }
    out = f64_vector(out_low, &out_shape);
    if (eindir_objective_bounds_low(obj, &out) != EINDIR_SUCCESS ||
        out_low[0] != -3.0 || out_low[1] != -4.0) {
        eindir_objective_free(obj);
        return fail("byte_offset did not select the low window");
    }
    out = f64_vector(out_high, &out_shape);
    if (eindir_objective_bounds_high(obj, &out) != EINDIR_SUCCESS ||
        out_high[0] != 5.0 || out_high[1] != 6.0) {
        eindir_objective_free(obj);
        return fail("byte_offset did not select the high window");
    }
    eindir_objective_free(obj);
    return 0;
}

static int bounds_checks(void) {
    double low_data[2] = {-1.0, -2.0};
    double high_data[2] = {1.0, 2.0};
    double nan_data[2];
    double inf_data[2];
    double above[2] = {0.0, 5.0};
    double below[2] = {1.0, 4.0};
    int64_t shape = 2;
    int64_t negative = -1;
    int64_t stride_one = 1;
    int64_t stride_two = 2;
    struct DLManagedTensorVersioned low;
    struct DLManagedTensorVersioned high;

    if (accept_aligned_byte_offset() != 0) {
        return 1;
    }

    low = f64_vector(low_data, &shape);
    high = f64_vector(high_data, &shape);
    low.dl_tensor.shape = NULL;
    if (expect_reject(2, &low, &high, "bounds_low shape is NULL") != 0) {
        return 1;
    }

    low = f64_vector(low_data, &negative);
    high = f64_vector(high_data, &shape);
    if (expect_reject(2, &low, &high, "bounds_low shape[0] is negative") != 0) {
        return 1;
    }

    low = make_tensor(low_data, &shape, NULL, kDLCPU, kDLFloat, 32, 1, 0);
    high = f64_vector(high_data, &shape);
    if (expect_reject(2, &low, &high, "got f32") != 0) {
        return 1;
    }

    low = make_tensor(low_data, &shape, NULL, kDLCPU, kDLInt, 64, 1, 0);
    high = f64_vector(high_data, &shape);
    if (expect_reject(2, &low, &high, "got i64") != 0) {
        return 1;
    }

    low = make_tensor(low_data, &shape, NULL, kDLCPU, kDLFloat, 64, 2, 0);
    high = f64_vector(high_data, &shape);
    if (expect_reject(2, &low, &high, "got f64x2") != 0) {
        return 1;
    }

    low = f64_vector(low_data, &shape);
    high = make_tensor(high_data, &shape, NULL, kDLCUDA, kDLFloat, 64, 1, 0);
    if (expect_reject(2, &low, &high,
                      "bounds_high device_type must be kDLCPU, got CUDA") != 0) {
        return 1;
    }

    low = make_tensor(low_data, &shape, &stride_two, kDLCPU, kDLFloat, 64, 1, 0);
    high = make_tensor(high_data, &shape, &stride_one, kDLCPU, kDLFloat, 64, 1, 0);
    if (expect_reject(2, &low, &high, "got 2") != 0) {
        return 1;
    }

    low = make_tensor(low_data, &shape, NULL, kDLCPU, kDLFloat, 64, 1, 1);
    high = f64_vector(high_data, &shape);
    if (expect_reject(2, &low, &high, "not aligned to align_of::<f64>()") != 0) {
        return 1;
    }

    nan_data[0] = from_bits(0x7ff8000000000000ULL);
    nan_data[1] = 0.0;
    low = f64_vector(nan_data, &shape);
    high = f64_vector(high_data, &shape);
    if (expect_reject(2, &low, &high, "bounds_low[0] is not finite") != 0) {
        return 1;
    }

    inf_data[0] = 0.0;
    inf_data[1] = from_bits(0x7ff0000000000000ULL);
    low = f64_vector(low_data, &shape);
    high = f64_vector(inf_data, &shape);
    if (expect_reject(2, &low, &high, "bounds_high[1] is not finite") != 0) {
        return 1;
    }

    low = f64_vector(above, &shape);
    high = f64_vector(below, &shape);
    if (expect_reject(2, &low, &high, "bounds_low[1] (5) > bounds_high[1] (4)") !=
        0) {
        return 1;
    }

    low = f64_vector(low_data, &shape);
    high = f64_vector(high_data, &shape);
    if (expect_reject(0, &low, &high, "dim must be greater than 0") != 0) {
        return 1;
    }
    return 0;
}

/* Memory that the host cannot read: a tensor on the device carries a slot
 * number as data. */
static double device_memory[3][2];

static double *in_slot(const struct DLManagedTensorVersioned *x) {
    return device_memory[(uintptr_t)x->dl_tensor.data];
}

static enum eindir_status_t device_eval(void *user_data,
                                        const struct DLManagedTensorVersioned *x,
                                        double *value_out) {
    const double *point = in_slot(x);
    (void)user_data;
    if (point[0] < 0.0) {
        eindir_set_last_error("device_eval: negative coordinate");
        return EINDIR_INTERNAL_ERROR;
    }
    *value_out = point[0] * point[0] + point[1] * point[1];
    return EINDIR_SUCCESS;
}

static enum eindir_status_t device_grad(void *user_data,
                                        const struct DLManagedTensorVersioned *x,
                                        struct DLManagedTensorVersioned *grad_out) {
    (void)user_data;
    in_slot(grad_out)[0] = 2.0 * in_slot(x)[0];
    in_slot(grad_out)[1] = 2.0 * in_slot(x)[1];
    return EINDIR_SUCCESS;
}

static struct DLManagedTensorVersioned device_vector(uintptr_t slot,
                                                     int64_t *shape) {
    return make_tensor((void *)slot, shape, NULL, kDLCUDA, kDLFloat, 64, 1, 0);
}

static int device_checks(void) {
    double low[2] = {-5.0, -5.0};
    double high[2] = {5.0, 5.0};
    double host[2] = {3.0, 4.0};
    double value = 0.0;
    int64_t shape = 2;
    struct DLManagedTensorVersioned x;
    struct DLManagedTensorVersioned grad;
    eindir_objective_descriptor_t descriptor;
    struct eindir_objective_t objective;

    memset(&descriptor, 0, sizeof descriptor);
    descriptor.tensor_device_type = kDLCUDA;
    objective.dim = 2;
    objective.low = low;
    objective.high = high;
    objective.eval_fn = device_eval;
    objective.grad_fn = device_grad;
    objective.user_data = NULL;
    objective.free_fn = NULL;
    objective.descriptor = &descriptor;

    device_memory[1][0] = 3.0;
    device_memory[1][1] = 4.0;
    x = device_vector(1, &shape);
    grad = device_vector(2, &shape);
    if (eindir_objective_eval(&objective, &x, &value) != EINDIR_SUCCESS ||
        value != 25.0) {
        return fail("value of a point on the device");
    }
    if (eindir_objective_grad(&objective, &x, &grad) != EINDIR_SUCCESS ||
        device_memory[2][0] != 6.0 || device_memory[2][1] != 8.0) {
        return fail("gradient of a point on the device");
    }

    device_memory[1][0] = -3.0;
    if (eindir_objective_eval(&objective, &x, &value) != EINDIR_INTERNAL_ERROR ||
        strcmp(eindir_last_error(), "device_eval: negative coordinate") != 0) {
        return fail("the message of a callback did not reach the caller");
    }

    x = f64_vector(host, &shape);
    if (eindir_objective_eval(&objective, &x, &value) != EINDIR_INVALID_PARAMETER ||
        strstr(eindir_last_error(), "must be kDLCUDA, got CPU") == NULL) {
        return fail("a host tensor reached the callback for a device");
    }
    return 0;
}

int main(void) {
    if (abi_check() != 0) {
        return 1;
    }
    if (bounds_checks() != 0) {
        return 1;
    }
    if (device_checks() != 0) {
        return 1;
    }
    return 0;
}
