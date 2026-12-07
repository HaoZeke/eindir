#include <eindir-core.h>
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

static int abi_check(void) {
    const eindir_abi_stamp_t stamp = eindir_core_abi_stamp();
    if (strcmp(eindir_core_abi_family(), "eindir.objective") != 0 ||
        stamp.abi_major != 1 || stamp.objective_layout != 3 ||
        stamp.objective_size == 0 || stamp.objective_align == 0 ||
        stamp.dlpack_major != 1 ||
        eindir_core_abi_compatible(&stamp) != 1) {
        return 1;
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

int main(void) {
    if (abi_check() != 0) {
        return 1;
    }
    if (bounds_checks() != 0) {
        return 1;
    }
    return 0;
}
