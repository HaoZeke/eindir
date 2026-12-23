//! C ABI surface for eindir-core.
//!
//! `eindir_objective_t` is `#[repr(C)]` so consumers (e.g. rgpot-core) can embed
//! it as the first member of a derived struct and cast between pointer types at
//! zero cost -- the C "is-a" pattern. Keep non-C-ABI fields such as `Vec`,
//! `Box`, and `OnceLock` out of this struct; use raw pointers and manage
//! lifetimes in the corresponding constructors and destructors.
//!
//! Heap-allocated lifecycle:
//!
//! - create an objective with `eindir_objective_new`;
//! - evaluate it with `eindir_objective_eval`;
//! - release it with `eindir_objective_free`.
//!
//! Embedded lifecycle:
//!
//! - place `eindir_objective_t` as the first member of the consumer struct;
//! - cast the consumer pointer to `eindir_objective_t*` for evaluation;
//! - call the consumer's own destructor rather than `eindir_objective_free`.

use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};

use dlpk::sys::DLManagedTensorVersioned;

// ---------------------------------------------------------------------------
// Version
// ---------------------------------------------------------------------------

/// Returns the eindir-core package version as a NUL-terminated ASCII string.
#[unsafe(no_mangle)]
pub extern "C" fn eindir_core_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

// ---------------------------------------------------------------------------
// Status codes
// ---------------------------------------------------------------------------

/// Status codes returned by all eindir C API functions.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum eindir_status_t {
    /// The operation completed successfully.
    EINDIR_SUCCESS = 0,
    /// A pointer, shape, callback, or scalar argument is invalid.
    EINDIR_INVALID_PARAMETER = 1,
    /// The operation failed internally or panicked behind the C boundary.
    EINDIR_INTERNAL_ERROR = 2,
}

/// Stable ABI family name for the embeddable objective handle.
pub const EINDIR_ABI_FAMILY: &[u8] = b"eindir.objective\0";
/// Major ABI revision; incompatible layout changes increment this value.
pub const EINDIR_ABI_MAJOR: u32 = 1;
/// Minor ABI revision; additive compatible changes increment this value.
pub const EINDIR_ABI_MINOR: u32 = 3;
/// Revision of the embedded `eindir_objective_t` struct layout.
pub const EINDIR_OBJECTIVE_LAYOUT: u32 = 3;
/// Major DLPack specification version required by callbacks.
pub const EINDIR_DLPACK_MAJOR: u32 = 1;
/// Minor DLPack specification version required by callbacks.
pub const EINDIR_DLPACK_MINOR: u32 = 0;
/// Feature bit indicating that analytic gradients are supported by the handle.
pub const EINDIR_ABI_FEATURE_GRADIENT: u64 = 1 << 0;
/// Feature bit indicating that batched objective evaluation is supported.
pub const EINDIR_ABI_FEATURE_BATCH: u64 = 1 << 1;
/// Feature bit indicating that fallible callbacks with a status code and a
/// message are supported (`eindir_try_objective_t`).
pub const EINDIR_ABI_FEATURE_TRY_CALLBACKS: u64 = 1 << 2;
/// Feature bit indicating that `eindir_objective_t` takes tensors on the device
/// its descriptor names, and that `eindir_set_last_error` exists.
pub const EINDIR_ABI_FEATURE_DEVICE_TENSORS: u64 = 1 << 3;
/// Full bitset of ABI features supported by this eindir-core build.
pub const EINDIR_ABI_FEATURES: u64 = EINDIR_ABI_FEATURE_GRADIENT
    | EINDIR_ABI_FEATURE_BATCH
    | EINDIR_ABI_FEATURE_TRY_CALLBACKS
    | EINDIR_ABI_FEATURE_DEVICE_TENSORS;

/// Objective operation bit indicating that the value callback is available.
pub const EINDIR_OBJECTIVE_OPERATION_ENERGY: u64 = 1 << 0;
/// Objective operation bit indicating that the gradient callback is available.
pub const EINDIR_OBJECTIVE_OPERATION_FORCES: u64 = 1 << 1;
/// DLPack device code for CPU tensors.
pub const EINDIR_TENSOR_DEVICE_CPU: i32 = 1;
/// Descriptor value for callbacks that take a tensor on any device and read
/// the device from the tensor. DLPack codes are positive.
pub const EINDIR_TENSOR_DEVICE_ANY: i32 = -1;
/// DLPack dtype code for floating-point tensors.
pub const EINDIR_TENSOR_DTYPE_FLOAT: i32 = 2;
/// Tensor contract value for compact row-major storage.
pub const EINDIR_TENSOR_LAYOUT_CONTIGUOUS: u32 = 1;
/// Tensor contract value for synchronous borrowed callback inputs/outputs.
pub const EINDIR_CALLBACK_LIFETIME_BORROWED_SYNC: u32 = 1;

/// Machine-readable semantic metadata for an objective handle.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct eindir_objective_descriptor_t {
    /// Descriptor schema identifier, encoded as a NUL-terminated string.
    pub schema_id: *const c_char,
    /// Producer/objective identity, encoded as a NUL-terminated string.
    pub producer_id: *const c_char,
    /// Cartesian length unit, encoded as a NUL-terminated string.
    pub length_unit: *const c_char,
    /// Objective energy unit, encoded as a NUL-terminated string.
    pub energy_unit: *const c_char,
    /// Sign convention for the returned energy (+1 means minimization energy).
    pub energy_sign: i32,
    /// Sign convention for the returned gradient (+1 means dE/dx).
    pub gradient_sign: i32,
    /// Bitset of supported objective operations.
    pub operations: u64,
    /// DLPack device type required by callback tensors:
    /// `EINDIR_TENSOR_DEVICE_ANY` when the callbacks read it from the tensor,
    /// and 0 means CPU.
    pub tensor_device_type: i32,
    /// DLPack dtype code required by callback tensors.
    pub tensor_dtype_code: i32,
    /// DLPack dtype bit width required by callback tensors.
    pub tensor_dtype_bits: u8,
    /// DLPack dtype lane count required by callback tensors.
    pub tensor_dtype_lanes: u8,
    /// Tensor stride/layout contract.
    pub tensor_layout: u32,
    /// Callback ownership/lifetime contract.
    pub callback_lifetime: u32,
}

/// ABI metadata exchanged by native eindir-compatible consumers.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct eindir_abi_stamp_t {
    /// Major ABI revision; incompatible layout changes increment this value.
    pub abi_major: u32,
    /// Minor ABI revision; additive compatible changes increment this value.
    pub abi_minor: u32,
    /// Revision of the embedded objective layout.
    pub objective_layout: u32,
    /// Size of [`eindir_objective_t`] in bytes.
    pub objective_size: usize,
    /// Alignment of [`eindir_objective_t`] in bytes.
    pub objective_align: usize,
    /// Major DLPack version used by callbacks.
    pub dlpack_major: u32,
    /// Minor DLPack version used by callbacks.
    pub dlpack_minor: u32,
    /// Bitset describing supported bridge features.
    pub features: u64,
}

// ---------------------------------------------------------------------------
// Thread-local error message
// ---------------------------------------------------------------------------

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

/// Replace the current thread's diagnostic returned by [`eindir_last_error`].
pub fn set_last_error(msg: &str) {
    LAST_ERROR.with(|cell| {
        let c = CString::new(msg)
            .unwrap_or_else(|_| CString::from(c"(error message contained interior NUL)"));
        *cell.borrow_mut() = c;
    });
}

/// Retrieve the last error message for the current thread.
#[unsafe(no_mangle)]
pub extern "C" fn eindir_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

/// Set the message that `eindir_last_error` returns on this thread.
///
/// A callback of `eindir_objective_t` calls it before it returns a status other
/// than `EINDIR_SUCCESS`, so that the caller can read why. The text is copied.
/// NULL clears the message.
///
/// # Safety
///
/// `message` must be null or point to a NUL-terminated string that stays
/// readable for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eindir_set_last_error(message: *const c_char) {
    let text = if message.is_null() {
        CString::default()
    } else {
        unsafe { CStr::from_ptr(message) }.to_owned()
    };
    LAST_ERROR.with(|cell| *cell.borrow_mut() = text);
}

fn catch_unwind<F>(f: F) -> eindir_status_t
where
    F: FnOnce() -> eindir_status_t + std::panic::UnwindSafe,
{
    match std::panic::catch_unwind(f) {
        Ok(status) => status,
        Err(e) => {
            let msg = if let Some(s) = e.downcast_ref::<&str>() {
                s.to_string()
            } else if let Some(s) = e.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown panic".to_string()
            };
            set_last_error(&msg);
            eindir_status_t::EINDIR_INTERNAL_ERROR
        }
    }
}

// ---------------------------------------------------------------------------
// Callback types
// ---------------------------------------------------------------------------

/// Callback for evaluating the objective value.
pub type EindirEvalFn = unsafe extern "C" fn(
    user_data: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> eindir_status_t;

/// Callback for evaluating the gradient (NULL = no analytic gradient).
pub type EindirGradFn = Option<
    unsafe extern "C" fn(
        user_data: *mut c_void,
        x: *const DLManagedTensorVersioned,
        grad_out: *mut DLManagedTensorVersioned,
    ) -> eindir_status_t,
>;

/// Destructor for `user_data`.
pub type EindirFreeFn = Option<unsafe extern "C" fn(*mut c_void)>;

// ---------------------------------------------------------------------------
// Embeddable objective handle
// ---------------------------------------------------------------------------

/// Embeddable, C-ABI-compatible objective handle.
///
/// `#[repr(C)]` means a consumer can embed this struct as the first member
/// of a derived struct and cast `DerivedStruct*` to `eindir_objective_t*` at
/// zero cost. Keep Rust-specific types such as `Vec`, `Box`, and `OnceLock` out
/// of this layout.
///
/// Lifecycle:
///
/// - Created by [`eindir_objective_new`]: `low` and `high` are heap-allocated
///   (len = `dim`) and freed by [`eindir_objective_free`].
/// - Embedded: the consumer fills the fields directly and calls its own free
///   function; never call [`eindir_objective_free`] on an embedded base.
#[repr(C)]
pub struct eindir_objective_t {
    /// Number of input dimensions.
    pub dim: usize,
    /// Lower bounds: heap-allocated `f64[dim]`, owned by this struct when
    /// created via eindir_objective_new.
    pub low: *mut f64,
    /// Upper bounds: heap-allocated `f64[dim]`, owned by this struct when
    /// created via eindir_objective_new.
    pub high: *mut f64,
    /// Value callback.  Must not be NULL.
    pub eval_fn: EindirEvalFn,
    /// Gradient callback.  NULL when no analytic gradient is available.
    pub grad_fn: EindirGradFn,
    /// Opaque context forwarded verbatim to every callback invocation.
    pub user_data: *mut c_void,
    /// Optional destructor for `user_data`; called by eindir_objective_free.
    /// Set to NULL when embedding; manage cleanup in the derived struct's own
    /// free function.
    pub free_fn: EindirFreeFn,
    /// Optional semantic descriptor owned by the embedding producer.
    pub descriptor: *const eindir_objective_descriptor_t,
}

// Safety: user_data pointer is opaque; caller guarantees thread safety.
unsafe impl Send for eindir_objective_t {}
unsafe impl Sync for eindir_objective_t {}

/// Returns the stable ABI family name as a NUL-terminated ASCII string.
#[unsafe(no_mangle)]
pub extern "C" fn eindir_core_abi_family() -> *const c_char {
    EINDIR_ABI_FAMILY.as_ptr().cast()
}

/// Returns the native ABI metadata for [`eindir_objective_t`].
#[unsafe(no_mangle)]
pub extern "C" fn eindir_core_abi_stamp() -> eindir_abi_stamp_t {
    eindir_abi_stamp_t {
        abi_major: EINDIR_ABI_MAJOR,
        abi_minor: EINDIR_ABI_MINOR,
        objective_layout: EINDIR_OBJECTIVE_LAYOUT,
        objective_size: std::mem::size_of::<eindir_objective_t>(),
        objective_align: std::mem::align_of::<eindir_objective_t>(),
        dlpack_major: EINDIR_DLPACK_MAJOR,
        dlpack_minor: EINDIR_DLPACK_MINOR,
        features: EINDIR_ABI_FEATURES,
    }
}

/// Returns nonzero when `stamp` can be consumed by this eindir ABI.
///
/// # Safety
///
/// `stamp` must be null or point to a readable [`eindir_abi_stamp_t`] for the
/// duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eindir_core_abi_compatible(stamp: *const eindir_abi_stamp_t) -> i32 {
    if stamp.is_null() {
        return 0;
    }
    let expected = eindir_core_abi_stamp();
    let actual = unsafe { *stamp };
    (actual.abi_major == expected.abi_major
        && actual.abi_minor <= expected.abi_minor
        && actual.objective_layout == expected.objective_layout
        && actual.objective_size == expected.objective_size
        && actual.objective_align == expected.objective_align
        && actual.dlpack_major == expected.dlpack_major
        && actual.dlpack_minor <= expected.dlpack_minor
        && actual.features & !expected.features == 0) as i32
}

/// Return the semantic descriptor attached to an objective, or NULL.
///
/// # Safety
///
/// `obj` must be null or point to a live [`eindir_objective_t`]. The returned
/// pointer aliases that objective's descriptor and is not freed here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eindir_objective_descriptor(
    obj: *const eindir_objective_t,
) -> *const eindir_objective_descriptor_t {
    if obj.is_null() {
        return std::ptr::null();
    }
    unsafe { (*obj).descriptor }
}

fn descriptor_string_equal(left: *const c_char, right: *const c_char) -> bool {
    if left.is_null() || right.is_null() {
        return false;
    }
    unsafe { CStr::from_ptr(left) == CStr::from_ptr(right) }
}

fn required_string_matches(actual: *const c_char, required: *const c_char) -> bool {
    required.is_null()
        || unsafe { CStr::from_ptr(required).to_bytes().is_empty() }
        || descriptor_string_equal(actual, required)
}

/// Return nonzero when `actual` satisfies every requirement in `required`.
///
/// A non-empty string or nonzero scalar in `required` is exact; an empty or
/// zero field acts as a wildcard. Operation bits are checked as a subset so a
/// producer may advertise additional capabilities without breaking consumers.
/// An `actual` with `EINDIR_TENSOR_DEVICE_ANY` satisfies every device.
///
/// # Safety
///
/// `actual` and `required` must each be null or point to a readable
/// [`eindir_objective_descriptor_t`]. Every non-null string field must be a
/// readable NUL-terminated string for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eindir_objective_descriptor_compatible(
    actual: *const eindir_objective_descriptor_t,
    required: *const eindir_objective_descriptor_t,
) -> i32 {
    if actual.is_null() || required.is_null() {
        set_last_error("eindir_objective_descriptor_compatible: NULL descriptor");
        return 0;
    }
    let actual = unsafe { &*actual };
    let required = unsafe { &*required };
    let producer_ok = required_string_matches(actual.producer_id, required.producer_id);
    let compatible = descriptor_string_equal(actual.schema_id, required.schema_id)
        && producer_ok
        && required_string_matches(actual.length_unit, required.length_unit)
        && required_string_matches(actual.energy_unit, required.energy_unit)
        && (required.energy_sign == 0 || actual.energy_sign == required.energy_sign)
        && (required.gradient_sign == 0 || actual.gradient_sign == required.gradient_sign)
        && actual.operations & required.operations == required.operations
        && (required.tensor_device_type == 0
            || actual.tensor_device_type == EINDIR_TENSOR_DEVICE_ANY
            || actual.tensor_device_type == required.tensor_device_type)
        && (required.tensor_dtype_code == 0
            || actual.tensor_dtype_code == required.tensor_dtype_code)
        && (required.tensor_dtype_bits == 0
            || actual.tensor_dtype_bits == required.tensor_dtype_bits)
        && (required.tensor_dtype_lanes == 0
            || actual.tensor_dtype_lanes == required.tensor_dtype_lanes)
        && (required.tensor_layout == 0 || actual.tensor_layout == required.tensor_layout)
        && (required.callback_lifetime == 0
            || actual.callback_lifetime == required.callback_lifetime);
    if !compatible {
        set_last_error("eindir objective semantic descriptor mismatch");
    }
    compatible as i32
}

// ---------------------------------------------------------------------------
// DLPack tensor helpers (internal)
// ---------------------------------------------------------------------------

/// Create a non-owning 1-D f64 DLPack tensor wrapping `data`.
///
/// # Safety
/// `data` must point to at least `len` f64 values that outlive the tensor.
pub(crate) unsafe fn create_borrowed_f64_1d(
    data: *mut f64,
    len: usize,
) -> *mut DLManagedTensorVersioned {
    use dlpk::sys::{DLDataType, DLDataTypeCode, DLDevice, DLDeviceType, DLPackVersion, DLTensor};

    struct Ctx {
        shape: [i64; 1],
        strides: [i64; 1],
    }

    unsafe extern "C" fn deleter(ptr: *mut DLManagedTensorVersioned) {
        if ptr.is_null() {
            return;
        }
        let ctx = unsafe { (*ptr).manager_ctx.cast::<Ctx>() };
        if !ctx.is_null() {
            drop(unsafe { Box::from_raw(ctx) });
        }
        drop(unsafe { Box::from_raw(ptr) });
    }

    let mut ctx = Box::new(Ctx {
        shape: [len as i64],
        strides: [1],
    });

    let dl_tensor = DLTensor {
        data: data.cast(),
        device: DLDevice {
            device_type: DLDeviceType::kDLCPU,
            device_id: 0,
        },
        ndim: 1,
        dtype: DLDataType {
            code: DLDataTypeCode::kDLFloat,
            bits: 64,
            lanes: 1,
        },
        shape: ctx.shape.as_mut_ptr(),
        strides: ctx.strides.as_mut_ptr(),
        byte_offset: 0,
    };

    let managed = Box::new(DLManagedTensorVersioned {
        version: DLPackVersion { major: 1, minor: 0 },
        manager_ctx: Box::into_raw(ctx).cast(),
        deleter: Some(deleter),
        flags: 0,
        dl_tensor,
    });

    Box::into_raw(managed)
}

/// Free a DLPack tensor by calling its deleter.
pub(crate) unsafe fn tensor_free(tensor: *mut DLManagedTensorVersioned) {
    if tensor.is_null() {
        return;
    }
    if let Some(deleter) = unsafe { (*tensor).deleter } {
        unsafe { deleter(tensor) };
    }
}

// ---------------------------------------------------------------------------
// Constructor / destructor
// ---------------------------------------------------------------------------

fn bounds_error(message: String) -> Option<Vec<f64>> {
    set_last_error(&message);
    None
}

/// Largest `dim` whose `f64` buffer fits in `isize` bytes.
fn max_f64_dim() -> usize {
    (isize::MAX as usize) / std::mem::size_of::<f64>()
}

/// Require `low[i] <= high[i]` for every coordinate.
///
/// Non-finite values are rejected by [`copy_bounds`] before this runs, so the
/// comparison is a total order.
pub(crate) fn bounds_ordered(caller: &str, low: &[f64], high: &[f64]) -> bool {
    for (index, (lo, hi)) in low.iter().zip(high.iter()).enumerate() {
        if lo > hi {
            set_last_error(&format!(
                "{caller}: bounds_low[{index}] ({lo}) > bounds_high[{index}] ({hi})"
            ));
            return false;
        }
    }
    true
}

/// Device type and index of `tensor`, as the integers that DLPack stores.
///
/// The enum in `dlpk` lists the device types of one DLPack version. A producer
/// may send a later code, which that enum cannot hold.
///
/// # Safety
///
/// `tensor` must point to a readable [`DLManagedTensorVersioned`].
unsafe fn tensor_device(tensor: *const DLManagedTensorVersioned) -> [i32; 2] {
    const { assert!(std::mem::size_of::<dlpk::sys::DLDevice>() == 8) };
    unsafe {
        (&raw const (*tensor).dl_tensor.device)
            .cast::<[i32; 2]>()
            .read()
    }
}

/// DLPack's name for a device type, or the number when `dlpk` has no name.
fn device_name(device: i32) -> String {
    use dlpk::sys::DLDeviceType::*;
    [
        kDLCPU,
        kDLCUDA,
        kDLCUDAHost,
        kDLOpenCL,
        kDLVulkan,
        kDLMetal,
        kDLVPI,
        kDLROCM,
        kDLROCMHost,
        kDLExtDev,
        kDLCUDAManaged,
        kDLOneAPI,
        kDLWebGPU,
        kDLHexagon,
        kDLMAIA,
        kDLTrn,
    ]
    .into_iter()
    .find(|known| *known as i32 == device)
    .map_or_else(|| device.to_string(), |known| known.to_string())
}

/// Type code, bits and lanes of `tensor`, as the integers that DLPack stores.
/// The code may be one that the enum in `dlpk` cannot hold, as in [`tensor_device`].
///
/// # Safety
///
/// `tensor` must point to a readable [`DLManagedTensorVersioned`].
unsafe fn tensor_dtype(tensor: *const DLManagedTensorVersioned) -> (u8, u8, u16) {
    unsafe {
        let dtype = &raw const (*tensor).dl_tensor.dtype;
        let code = (&raw const (*dtype).code).cast::<u8>().read();
        (code, (*dtype).bits, (*dtype).lanes)
    }
}

/// `dlpk`'s name for a dtype, such as `i64`, or the numbers when it has none.
fn dtype_name(code: u8, bits: u8, lanes: u16) -> String {
    use dlpk::sys::{DLDataType, DLDataTypeCode::*};
    [
        kDLInt,
        kDLUInt,
        kDLFloat,
        kDLOpaqueHandle,
        kDLBfloat,
        kDLComplex,
        kDLBool,
        kDLFloat8_e3m4,
        kDLFloat8_e4m3,
        kDLFloat8_e4m3b11fnuz,
        kDLFloat8_e4m3fn,
        kDLFloat8_e4m3fnuz,
        kDLFloat8_e5m2,
        kDLFloat8_e5m2fnuz,
        kDLFloat8_e8m0fnu,
        kDLFloat6_e2m3fn,
        kDLFloat6_e3m2fn,
        kDLFloat4_e2m1fn,
    ]
    .into_iter()
    .find(|known| *known as u8 == code)
    .map_or_else(
        || format!("code={code} bits={bits} lanes={lanes}"),
        |code| DLDataType { code, bits, lanes }.to_string(),
    )
}

/// Check everything about a 1-D contiguous float64 DLPack tensor of length
/// `dim` that holds on every device.
///
/// Rejects a zero or oversized `dim`, a null tensor, a null or negative
/// shape, a shape other than `[dim]`, a device type other than `device` unless
/// that is [`EINDIR_TENSOR_DEVICE_ANY`], a dtype other than IEEE-754 `f64` with
/// one lane, a non-contiguous stride and a null data pointer. It does not
/// interpret `data`, which is an opaque handle on some devices.
///
/// # Safety
///
/// `tensor` must be null or point to a readable [`DLManagedTensorVersioned`].
/// When `shape` or `strides` is non-null, the first `i64` there must be
/// readable.
unsafe fn check_f64_1d_tensor(
    caller: &str,
    tensor: *const DLManagedTensorVersioned,
    name: &str,
    dim: usize,
    device: i32,
) -> Result<(), String> {
    let max_dim = max_f64_dim();
    if dim == 0 || dim > max_dim {
        let why = if dim == 0 {
            "dim must be greater than 0".to_string()
        } else {
            format!("dim {dim} exceeds the maximum allocatable f64 length {max_dim}")
        };
        return Err(format!("{caller}: {why}"));
    }
    if tensor.is_null() {
        return Err(format!("{caller}: {name} is NULL"));
    }
    // Through a raw pointer, since a reference would claim that the device and
    // the dtype are codes that the enums of `dlpk` have.
    let (ndim, shape, strides, data) = unsafe {
        let t = &raw const (*tensor).dl_tensor;
        ((*t).ndim, (*t).shape, (*t).strides, (*t).data)
    };
    if ndim != 1 {
        return Err(format!("{caller}: {name} must be 1-D, got ndim={ndim}"));
    }
    if shape.is_null() {
        return Err(format!("{caller}: {name} shape is NULL"));
    }
    let shape0 = unsafe { *shape };
    if shape0 < 0 {
        return Err(format!("{caller}: {name} shape[0] is negative ({shape0})"));
    }
    if shape0 as usize != dim {
        return Err(format!("{caller}: {name} length {shape0} != dim {dim}"));
    }
    let [actual, _] = unsafe { tensor_device(tensor) };
    if device != EINDIR_TENSOR_DEVICE_ANY && actual != device {
        return Err(format!(
            "{caller}: {name} device_type must be kDL{}, got {}",
            device_name(device),
            device_name(actual)
        ));
    }
    let (code, bits, lanes) = unsafe { tensor_dtype(tensor) };
    if (i32::from(code), bits, lanes) != (EINDIR_TENSOR_DTYPE_FLOAT, 64, 1) {
        return Err(format!(
            "{caller}: {name} dtype must be float64 (kDLFloat bits=64 lanes=1), got {}",
            dtype_name(code, bits, lanes)
        ));
    }
    // DLPack through 1.0: a null stride pointer means compact row-major.
    // A 0- or 1-element vector is contiguous for any stride.
    if dim > 1 && !strides.is_null() {
        let stride = unsafe { *strides };
        if stride != 1 {
            return Err(format!(
                "{caller}: {name} strides must be NULL or 1 for a contiguous vector, got {stride}"
            ));
        }
    }
    if data.is_null() {
        return Err(format!("{caller}: {name} data is NULL"));
    }
    Ok(())
}

/// Validate a 1-D CPU contiguous float64 DLPack tensor of length `dim`.
///
/// Rejects what [`check_f64_1d_tensor`] rejects for the CPU, and a
/// `byte_offset` that overflows or is not aligned to `f64`.
/// Returns the provenance-preserving `*mut f64` pointing to `data + byte_offset`.
///
/// # Safety
///
/// The requirements of [`check_f64_1d_tensor`].
pub(crate) unsafe fn validate_f64_1d_tensor(
    caller: &str,
    tensor: *const DLManagedTensorVersioned,
    name: &str,
    dim: usize,
) -> Result<*mut f64, String> {
    unsafe { check_f64_1d_tensor(caller, tensor, name, dim, EINDIR_TENSOR_DEVICE_CPU) }?;
    let t = unsafe { &(*tensor).dl_tensor };
    let Ok(byte_offset) = usize::try_from(t.byte_offset) else {
        return Err(format!(
            "{caller}: {name} byte_offset {} does not fit in usize",
            t.byte_offset
        ));
    };
    // `<*mut u8>::checked_add` is not available here. Advance the address with
    // `usize::checked_add`, then reattach the original pointer's provenance.
    let Some(addr) = (t.data as usize).checked_add(byte_offset) else {
        return Err(format!(
            "{caller}: {name} data pointer plus byte_offset {byte_offset} overflows"
        ));
    };
    let start = t.data.cast::<u8>().with_addr(addr);
    let align = std::mem::align_of::<f64>();
    if addr % align != 0 {
        return Err(format!(
            "{caller}: {name} data+byte_offset is not aligned to align_of::<f64>() ({align})"
        ));
    }
    let Some(nbytes) = dim.checked_mul(std::mem::size_of::<f64>()) else {
        return Err(format!(
            "{caller}: {name} allocation size for dim {dim} overflows"
        ));
    };
    if addr.checked_add(nbytes).is_none() {
        return Err(format!(
            "{caller}: {name} byte_offset {byte_offset} plus {nbytes} bytes overflows"
        ));
    }
    Ok(start.cast::<f64>())
}

/// DLPack device type of the tensors that the callbacks of `obj` take: the one
/// its descriptor names, and the CPU when it names none.
fn callback_device(obj: &eindir_objective_t) -> i32 {
    // Safety: a producer keeps its descriptor alive as long as the handle.
    match unsafe { obj.descriptor.as_ref() } {
        Some(descriptor) if descriptor.tensor_device_type != 0 => descriptor.tensor_device_type,
        _ => EINDIR_TENSOR_DEVICE_CPU,
    }
}

/// Validate a tensor for the callbacks of `obj` and return its device.
///
/// # Safety
///
/// The requirements of [`check_f64_1d_tensor`].
unsafe fn validate_callback_tensor(
    caller: &str,
    tensor: *const DLManagedTensorVersioned,
    name: &str,
    obj: &eindir_objective_t,
) -> Result<[i32; 2], String> {
    unsafe { check_f64_1d_tensor(caller, tensor, name, obj.dim, callback_device(obj)) }?;
    let device = unsafe { tensor_device(tensor) };
    if device[0] == EINDIR_TENSOR_DEVICE_CPU {
        unsafe { validate_f64_1d_tensor(caller, tensor, name, obj.dim) }?;
    }
    Ok(device)
}

/// Copy a 1-D CPU float64 bounds tensor of `dim` finite doubles.
///
/// Rejects a zero or oversized `dim`, a null tensor, a null or negative
/// shape, a shape other than `[dim]`, a non-CPU device, a dtype other than
/// IEEE-754 `f64` with one lane, a non-contiguous stride, a null data
/// pointer, a `byte_offset` that overflows or is not aligned to `f64`, and
/// any non-finite value. On failure the reason is stored for
/// [`eindir_last_error`] and the return value is `None`.
///
/// # Safety
///
/// `tensor` must be null or point to a readable [`DLManagedTensorVersioned`].
/// When `shape` or `strides` is non-null, the first `i64` there must be
/// readable. When the tensor passes every check below, `dim` finite `f64`
/// values must be readable at `data + byte_offset`.
pub(crate) unsafe fn copy_bounds(
    caller: &str,
    tensor: *const DLManagedTensorVersioned,
    name: &str,
    dim: usize,
) -> Option<Vec<f64>> {
    let start = match unsafe { validate_f64_1d_tensor(caller, tensor, name, dim) } {
        Ok(ptr) => ptr,
        Err(msg) => return bounds_error(msg),
    };
    let values = unsafe { std::slice::from_raw_parts(start as *const f64, dim) };
    if let Some((index, value)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return bounds_error(format!("{caller}: {name}[{index}] is not finite ({value})"));
    }
    Some(values.to_vec())
}

/// Create a new heap-allocated objective handle from C callbacks.
///
/// Bounds data is copied from the DLPack tensors; the caller may free them
/// after this call returns.  Returns NULL on failure.
///
/// The caller must eventually pass the returned pointer to
/// [`eindir_objective_free`].
///
/// # Safety
///
/// Both bounds pointers must be null or point to readable DLPack tensors.
/// A tensor that passes validation must hold `dim` contiguous, finite `f64`
/// values on the CPU at `data + byte_offset`, with `low[i] <= high[i]`.
/// The callbacks and `user_data` must remain valid until the returned handle
/// is freed. On validation failure this returns null and does not call
/// `free_fn`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eindir_objective_new(
    dim: usize,
    bounds_low: *const DLManagedTensorVersioned,
    bounds_high: *const DLManagedTensorVersioned,
    eval_fn: EindirEvalFn,
    grad_fn: EindirGradFn,
    user_data: *mut c_void,
    free_fn: EindirFreeFn,
) -> *mut eindir_objective_t {
    let low_vec =
        match unsafe { copy_bounds("eindir_objective_new", bounds_low, "bounds_low", dim) } {
            Some(v) => v,
            None => return std::ptr::null_mut(),
        };
    let high_vec =
        match unsafe { copy_bounds("eindir_objective_new", bounds_high, "bounds_high", dim) } {
            Some(v) => v,
            None => return std::ptr::null_mut(),
        };
    if !bounds_ordered("eindir_objective_new", &low_vec, &high_vec) {
        return std::ptr::null_mut();
    }

    // Leak the Vecs into raw pointers -- eindir_objective_free reclaims them.
    let low = {
        let mut v = low_vec;
        let ptr = v.as_mut_ptr();
        std::mem::forget(v);
        ptr
    };
    let high = {
        let mut v = high_vec;
        let ptr = v.as_mut_ptr();
        std::mem::forget(v);
        ptr
    };

    Box::into_raw(Box::new(eindir_objective_t {
        dim,
        low,
        high,
        eval_fn,
        grad_fn,
        user_data,
        free_fn,
        descriptor: std::ptr::null(),
    }))
}

/// Free an objective handle created by [`eindir_objective_new`].
///
/// Calls `free_fn(user_data)` if a destructor was registered, frees the bounds
/// arrays, then frees the struct.  Do NOT call this on embedded objectives;
/// call the owning struct's free function (e.g. `rgpot_potential_free`) instead.
///
/// # Safety
///
/// `obj` must be null or a live handle returned by [`eindir_objective_new`],
/// and the handle must not be used or freed again after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eindir_objective_free(obj: *mut eindir_objective_t) {
    if obj.is_null() {
        return;
    }
    let o = unsafe { &*obj };
    if let Some(ff) = o.free_fn
        && !o.user_data.is_null()
    {
        unsafe { ff(o.user_data) };
    }
    // Reclaim the bounds arrays allocated in eindir_objective_new.
    if !o.low.is_null() {
        unsafe { drop(Vec::from_raw_parts(o.low, o.dim, o.dim)) };
    }
    if !o.high.is_null() {
        unsafe { drop(Vec::from_raw_parts(o.high, o.dim, o.dim)) };
    }
    unsafe { drop(Box::from_raw(obj)) };
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

/// Returns the number of input dimensions.
///
/// # Safety
///
/// `obj` must be null or point to a live [`eindir_objective_t`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eindir_objective_dim(obj: *const eindir_objective_t) -> usize {
    if obj.is_null() {
        return 0;
    }
    unsafe { (*obj).dim }
}

/// Writes the lower-bound vector into `out` (pre-allocated DLPack tensor, shape `[dim]`).
///
/// # Safety
///
/// `obj` must point to a live objective and `out` must describe writable,
/// contiguous `f64` CPU storage for `eindir_objective_dim(obj)` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eindir_objective_bounds_low(
    obj: *const eindir_objective_t,
    out: *mut DLManagedTensorVersioned,
) -> eindir_status_t {
    catch_unwind(std::panic::AssertUnwindSafe(|| {
        if obj.is_null() || out.is_null() {
            set_last_error("eindir_objective_bounds_low: NULL argument");
            return eindir_status_t::EINDIR_INVALID_PARAMETER;
        }
        let o = unsafe { &*obj };
        if o.low.is_null() {
            set_last_error("eindir_objective_bounds_low: objective low pointer is NULL");
            return eindir_status_t::EINDIR_INVALID_PARAMETER;
        }
        let dst = match unsafe {
            validate_f64_1d_tensor("eindir_objective_bounds_low", out, "out", o.dim)
        } {
            Ok(ptr) => ptr,
            Err(msg) => {
                set_last_error(&msg);
                return eindir_status_t::EINDIR_INVALID_PARAMETER;
            }
        };
        unsafe { std::ptr::copy_nonoverlapping(o.low, dst, o.dim) };
        eindir_status_t::EINDIR_SUCCESS
    }))
}

/// Writes the upper-bound vector into `out` (pre-allocated DLPack tensor, shape `[dim]`).
///
/// # Safety
///
/// `obj` must point to a live objective and `out` must describe writable,
/// contiguous `f64` CPU storage for `eindir_objective_dim(obj)` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eindir_objective_bounds_high(
    obj: *const eindir_objective_t,
    out: *mut DLManagedTensorVersioned,
) -> eindir_status_t {
    catch_unwind(std::panic::AssertUnwindSafe(|| {
        if obj.is_null() || out.is_null() {
            set_last_error("eindir_objective_bounds_high: NULL argument");
            return eindir_status_t::EINDIR_INVALID_PARAMETER;
        }
        let o = unsafe { &*obj };
        if o.high.is_null() {
            set_last_error("eindir_objective_bounds_high: objective high pointer is NULL");
            return eindir_status_t::EINDIR_INVALID_PARAMETER;
        }
        let dst = match unsafe {
            validate_f64_1d_tensor("eindir_objective_bounds_high", out, "out", o.dim)
        } {
            Ok(ptr) => ptr,
            Err(msg) => {
                set_last_error(&msg);
                return eindir_status_t::EINDIR_INVALID_PARAMETER;
            }
        };
        unsafe { std::ptr::copy_nonoverlapping(o.high, dst, o.dim) };
        eindir_status_t::EINDIR_SUCCESS
    }))
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

/// Evaluate the objective at point `x`.
///
/// `x` is a 1-D contiguous float64 tensor of length `dim` on the device that
/// the descriptor of `obj` names, or on the CPU when it names none. The
/// callback gets `x` itself, so the data stays on its device; eindir reads
/// `data` only in tensors of its own.
///
/// # Safety
///
/// `obj` must point to a live objective, `x` must be readable by its registered
/// callback, and `value_out` must point to writable `f64` storage in host
/// memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eindir_objective_eval(
    obj: *const eindir_objective_t,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> eindir_status_t {
    catch_unwind(std::panic::AssertUnwindSafe(|| {
        if obj.is_null() {
            set_last_error("eindir_objective_eval: obj is NULL");
            return eindir_status_t::EINDIR_INVALID_PARAMETER;
        }
        if x.is_null() {
            set_last_error("eindir_objective_eval: x is NULL");
            return eindir_status_t::EINDIR_INVALID_PARAMETER;
        }
        if value_out.is_null() {
            set_last_error("eindir_objective_eval: value_out is NULL");
            return eindir_status_t::EINDIR_INVALID_PARAMETER;
        }
        let o = unsafe { &*obj };
        if let Err(msg) = unsafe { validate_callback_tensor("eindir_objective_eval", x, "x", o) } {
            set_last_error(&msg);
            return eindir_status_t::EINDIR_INVALID_PARAMETER;
        }
        unsafe { (o.eval_fn)(o.user_data, x, value_out) }
    }))
}

/// Compute the gradient at point `x`.
///
/// `x` follows `eindir_objective_eval`. `grad_out` has the same shape and is
/// on the same device, so the gradient is written next to its point.
/// Returns `EINDIR_INVALID_PARAMETER` when no gradient callback was registered.
///
/// # Safety
///
/// `obj` must point to a live objective; `x` and `grad_out` must satisfy the
/// registered gradient callback's readable-input and writable-output contracts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eindir_objective_grad(
    obj: *const eindir_objective_t,
    x: *const DLManagedTensorVersioned,
    grad_out: *mut DLManagedTensorVersioned,
) -> eindir_status_t {
    catch_unwind(std::panic::AssertUnwindSafe(|| {
        if obj.is_null() {
            set_last_error("eindir_objective_grad: obj is NULL");
            return eindir_status_t::EINDIR_INVALID_PARAMETER;
        }
        if x.is_null() {
            set_last_error("eindir_objective_grad: x is NULL");
            return eindir_status_t::EINDIR_INVALID_PARAMETER;
        }
        if grad_out.is_null() {
            set_last_error("eindir_objective_grad: grad_out is NULL");
            return eindir_status_t::EINDIR_INVALID_PARAMETER;
        }
        let o = unsafe { &*obj };
        let devices = unsafe {
            validate_callback_tensor("eindir_objective_grad", x, "x", o).and_then(|on| {
                validate_callback_tensor("eindir_objective_grad", grad_out, "grad_out", o)
                    .map(|out| (on, out))
            })
        };
        match devices {
            Ok((on, out)) if on == out => {}
            Ok((on, out)) => {
                set_last_error(&format!(
                    "eindir_objective_grad: grad_out is on {} {} and x is on {} {}",
                    device_name(out[0]),
                    out[1],
                    device_name(on[0]),
                    on[1]
                ));
                return eindir_status_t::EINDIR_INVALID_PARAMETER;
            }
            Err(msg) => {
                set_last_error(&msg);
                return eindir_status_t::EINDIR_INVALID_PARAMETER;
            }
        }
        match o.grad_fn {
            Some(gf) => unsafe { gf(o.user_data, x, grad_out) },
            None => {
                set_last_error("eindir_objective_grad: no gradient callback");
                eindir_status_t::EINDIR_INVALID_PARAMETER
            }
        }
    }))
}

/// Returns non-zero if the objective has a gradient callback.
///
/// # Safety
///
/// `obj` must be null or point to a live [`eindir_objective_t`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eindir_objective_has_grad(obj: *const eindir_objective_t) -> i32 {
    if obj.is_null() {
        return 0;
    }
    if unsafe { (*obj).grad_fn.is_some() } {
        1
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// Rust-side wrapper for trait use
//
// eindir_objective_t is #[repr(C)] and must not store Rust-specific types
// (Bounds, OnceLock, etc.).  EindirObjectiveWrapper borrows an
// eindir_objective_t and provides the Objective<f64> / Gradient<f64> surfaces.
// ---------------------------------------------------------------------------

use crate::{Bounds, DifferentiableObjective, Objective};
use ndarray::{Array1, ArrayView1};

/// Rust-side view over a C objective, implementing Objective/Gradient.
///
/// A failed callback is NaN. So is every call to an objective that takes
/// tensors on another device than the CPU, because the traits pass host arrays;
/// [`eindir_last_error`] then names the device.
pub struct EindirObjectiveWrapper<'a> {
    obj: &'a eindir_objective_t,
    bounds: Bounds<f64>,
}

impl<'a> EindirObjectiveWrapper<'a> {
    /// # Safety
    /// `obj.low` and `obj.high` must point to `obj.dim` valid f64 values.
    pub unsafe fn new(obj: &'a eindir_objective_t) -> Self {
        let low = unsafe { std::slice::from_raw_parts(obj.low, obj.dim) };
        let high = unsafe { std::slice::from_raw_parts(obj.high, obj.dim) };
        EindirObjectiveWrapper {
            obj,
            bounds: Bounds::new(
                Array1::from_vec(low.to_vec()),
                Array1::from_vec(high.to_vec()),
                0.0,
            ),
        }
    }

    /// Whether the callbacks take host arrays. Sets the last error if not.
    fn takes_host_arrays(&self) -> bool {
        let device = callback_device(self.obj);
        let host = matches!(device, EINDIR_TENSOR_DEVICE_CPU | EINDIR_TENSOR_DEVICE_ANY);
        if !host {
            set_last_error(&format!(
                "EindirObjectiveWrapper: the objective takes tensors on {}, not host arrays",
                device_name(device)
            ));
        }
        host
    }
}

impl Objective<f64> for EindirObjectiveWrapper<'_> {
    fn dim(&self) -> usize {
        self.obj.dim
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        if !self.takes_host_arrays() {
            return f64::NAN;
        }
        let mut data = x.to_owned();
        let len = data.len();
        let tensor = unsafe { create_borrowed_f64_1d(data.as_mut_ptr(), len) };
        let mut value: f64 = f64::NAN;
        let status = unsafe { (self.obj.eval_fn)(self.obj.user_data, tensor, &mut value) };
        unsafe { tensor_free(tensor) };
        if status != eindir_status_t::EINDIR_SUCCESS {
            return f64::NAN;
        }
        value
    }
}

use crate::gradient::Gradient;

impl Gradient<f64> for EindirObjectiveWrapper<'_> {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        let grad_fn = match self.obj.grad_fn {
            Some(gf) => gf,
            None => return Array1::zeros(self.obj.dim),
        };
        if !self.takes_host_arrays() {
            return Array1::from_elem(self.obj.dim, f64::NAN);
        }
        let mut x_data = x.to_owned();
        let len = x_data.len();
        let x_tensor = unsafe { create_borrowed_f64_1d(x_data.as_mut_ptr(), len) };

        let mut grad_data = vec![0.0f64; self.obj.dim];
        let grad_tensor = unsafe { create_borrowed_f64_1d(grad_data.as_mut_ptr(), self.obj.dim) };

        let status = unsafe { grad_fn(self.obj.user_data, x_tensor, grad_tensor) };
        unsafe {
            tensor_free(x_tensor);
            tensor_free(grad_tensor);
        }
        if status != eindir_status_t::EINDIR_SUCCESS {
            return Array1::from_elem(self.obj.dim, f64::NAN);
        }
        Array1::from_vec(grad_data)
    }

    fn dim(&self) -> usize {
        self.obj.dim
    }
}

impl DifferentiableObjective<f64> for EindirObjectiveWrapper<'_> {}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use dlpk::sys::{DLDataType, DLDataTypeCode, DLDevice, DLDeviceType, DLPackVersion, DLTensor};

    #[test]
    fn version_is_not_empty() {
        let ptr = eindir_core_version();
        let s = unsafe { std::ffi::CStr::from_ptr(ptr) };
        assert!(!s.to_str().unwrap().is_empty());
    }

    #[test]
    fn abi_stamp_describes_the_embedded_objective_contract() {
        let stamp = eindir_core_abi_stamp();
        assert_eq!(stamp.abi_major, EINDIR_ABI_MAJOR);
        assert_eq!(stamp.abi_minor, EINDIR_ABI_MINOR);
        assert_eq!(stamp.objective_layout, EINDIR_OBJECTIVE_LAYOUT);
        assert_eq!(
            stamp.objective_size,
            std::mem::size_of::<eindir_objective_t>()
        );
        assert_eq!(
            stamp.objective_align,
            std::mem::align_of::<eindir_objective_t>()
        );
        assert_eq!(stamp.dlpack_major, EINDIR_DLPACK_MAJOR);
        assert_eq!(stamp.dlpack_minor, EINDIR_DLPACK_MINOR);
        assert_eq!(stamp.features, EINDIR_ABI_FEATURES);
        assert!(stamp.features & EINDIR_ABI_FEATURE_GRADIENT != 0);
        assert!(stamp.features & EINDIR_ABI_FEATURE_BATCH != 0);
        assert!(stamp.features & EINDIR_ABI_FEATURE_TRY_CALLBACKS != 0);
        assert!(stamp.features & EINDIR_ABI_FEATURE_DEVICE_TENSORS != 0);
    }

    #[test]
    fn abi_compatible_accepts_additive_minors_and_feature_subsets() {
        let base = eindir_core_abi_stamp();
        for minor in 0..=base.abi_minor {
            let candidate = eindir_abi_stamp_t {
                abi_minor: minor,
                ..base
            };
            assert_eq!(
                unsafe { eindir_core_abi_compatible(&candidate) },
                1,
                "additive minor {minor} must stay compatible with {}",
                base.abi_minor
            );
        }
        for features in [
            0,
            EINDIR_ABI_FEATURE_GRADIENT,
            EINDIR_ABI_FEATURE_BATCH,
            EINDIR_ABI_FEATURE_TRY_CALLBACKS,
            EINDIR_ABI_FEATURE_DEVICE_TENSORS,
            EINDIR_ABI_FEATURE_GRADIENT | EINDIR_ABI_FEATURE_BATCH,
            EINDIR_ABI_FEATURES,
        ] {
            let candidate = eindir_abi_stamp_t { features, ..base };
            assert_eq!(
                unsafe { eindir_core_abi_compatible(&candidate) },
                1,
                "feature subset {features:#x} must be accepted"
            );
        }
    }

    #[test]
    fn abi_compatible_rejects_null_major_layout_dlpack_and_unknown_features() {
        assert_eq!(unsafe { eindir_core_abi_compatible(std::ptr::null()) }, 0);
        let base = eindir_core_abi_stamp();
        let bad_cases = [
            (
                "major 0",
                eindir_abi_stamp_t {
                    abi_major: 0,
                    ..base
                },
            ),
            (
                "newer major",
                eindir_abi_stamp_t {
                    abi_major: base.abi_major + 1,
                    ..base
                },
            ),
            (
                "newer minor",
                eindir_abi_stamp_t {
                    abi_minor: base.abi_minor + 1,
                    ..base
                },
            ),
            (
                "older layout",
                eindir_abi_stamp_t {
                    objective_layout: base.objective_layout - 1,
                    ..base
                },
            ),
            (
                "newer layout",
                eindir_abi_stamp_t {
                    objective_layout: base.objective_layout + 1,
                    ..base
                },
            ),
            (
                "size mismatch",
                eindir_abi_stamp_t {
                    objective_size: base.objective_size + 1,
                    ..base
                },
            ),
            (
                "align mismatch",
                eindir_abi_stamp_t {
                    objective_align: base.objective_align * 2,
                    ..base
                },
            ),
            (
                "dlpack major mismatch",
                eindir_abi_stamp_t {
                    dlpack_major: base.dlpack_major + 1,
                    ..base
                },
            ),
            (
                "newer dlpack minor",
                eindir_abi_stamp_t {
                    dlpack_minor: base.dlpack_minor + 1,
                    ..base
                },
            ),
            (
                "unknown feature bit",
                eindir_abi_stamp_t {
                    features: base.features | (1 << 60),
                    ..base
                },
            ),
            (
                "next reserved feature bit",
                eindir_abi_stamp_t {
                    features: EINDIR_ABI_FEATURES | (1 << 4),
                    ..base
                },
            ),
        ];
        for (label, candidate) in bad_cases {
            assert_eq!(
                unsafe { eindir_core_abi_compatible(&candidate) },
                0,
                "{label} must be rejected"
            );
        }
    }

    #[test]
    fn cargo_metadata_abi_contract_matches_runtime_stamp() {
        let cargo_toml = include_str!("../Cargo.toml");
        let section = cargo_toml
            .split("[package.metadata.eindir.abi]")
            .nth(1)
            .expect("Cargo.toml must declare [package.metadata.eindir.abi]");
        let section = section.split("\n[").next().unwrap_or(section);
        let stamp = eindir_core_abi_stamp();
        let family = unsafe { CStr::from_ptr(eindir_core_abi_family()) }
            .to_str()
            .expect("ABI family must be valid UTF-8");
        assert!(section.contains(&format!("family = \"{family}\"")));
        assert!(section.contains(&format!("major = {}", stamp.abi_major)));
        assert!(section.contains(&format!("minor = {}", stamp.abi_minor)));
        assert!(section.contains(&format!("objective_layout = {}", stamp.objective_layout)));
        assert!(section.contains(&format!("dlpack_major = {}", stamp.dlpack_major)));
        assert!(section.contains(&format!("dlpack_minor = {}", stamp.dlpack_minor)));
        assert!(section.contains("\"gradient\""));
        assert!(section.contains("\"batch\""));
        assert!(section.contains("\"try_callbacks\""));
        assert!(section.contains("\"device_tensors\""));
    }

    #[test]
    fn semantic_descriptor_compatibility_is_deterministic() {
        let schema = b"eindir.objective-descriptor.v1\0";
        let producer = b"rgpot\0";
        let length = b"angstrom\0";
        let energy = b"eV\0";
        let actual = eindir_objective_descriptor_t {
            schema_id: schema.as_ptr().cast(),
            producer_id: producer.as_ptr().cast(),
            length_unit: length.as_ptr().cast(),
            energy_unit: energy.as_ptr().cast(),
            energy_sign: 1,
            gradient_sign: 1,
            operations: EINDIR_OBJECTIVE_OPERATION_ENERGY | EINDIR_OBJECTIVE_OPERATION_FORCES,
            tensor_device_type: EINDIR_TENSOR_DEVICE_CPU,
            tensor_dtype_code: EINDIR_TENSOR_DTYPE_FLOAT,
            tensor_dtype_bits: 64,
            tensor_dtype_lanes: 1,
            tensor_layout: EINDIR_TENSOR_LAYOUT_CONTIGUOUS,
            callback_lifetime: EINDIR_CALLBACK_LIFETIME_BORROWED_SYNC,
        };
        let mut required = actual;
        required.producer_id = std::ptr::null();
        assert_eq!(
            unsafe { eindir_objective_descriptor_compatible(&actual, &required) },
            1
        );
        required.energy_unit = c"hartree".as_ptr();
        assert_eq!(
            unsafe { eindir_objective_descriptor_compatible(&actual, &required) },
            0
        );
    }

    #[test]
    fn a_descriptor_for_every_device_satisfies_each_one() {
        let compatible = |offered: i32, wanted: i32| {
            let actual = tensors_on(offered);
            let required = tensors_on(wanted);
            unsafe { eindir_objective_descriptor_compatible(&actual, &required) }
        };
        assert_eq!(compatible(CUDA, CUDA), 1);
        assert_eq!(compatible(CUDA, 0), 1);
        assert_eq!(compatible(CUDA, EINDIR_TENSOR_DEVICE_CPU), 0);
        for wanted in [
            0,
            EINDIR_TENSOR_DEVICE_CPU,
            CUDA,
            NOT_IN_DLPK,
            EINDIR_TENSOR_DEVICE_ANY,
        ] {
            assert_eq!(compatible(EINDIR_TENSOR_DEVICE_ANY, wanted), 1);
        }
        // Callbacks for one device do not satisfy a caller that has several.
        assert_eq!(compatible(CUDA, EINDIR_TENSOR_DEVICE_ANY), 0);
    }

    #[test]
    fn a_callback_can_set_and_clear_the_last_error() {
        unsafe { eindir_set_last_error(c"the device is out of memory".as_ptr()) };
        assert_eq!(last_error(), "the device is out of memory");
        unsafe { eindir_set_last_error(std::ptr::null()) };
        assert_eq!(last_error(), "");
    }

    unsafe extern "C" fn sum_eval(
        _ud: *mut c_void,
        x: *const DLManagedTensorVersioned,
        out: *mut f64,
    ) -> eindir_status_t {
        let t = unsafe { &(*x).dl_tensor };
        let n = unsafe { *t.shape } as usize;
        let data = unsafe { std::slice::from_raw_parts(t.data as *const f64, n) };
        unsafe { *out = data.iter().sum() };
        eindir_status_t::EINDIR_SUCCESS
    }

    unsafe extern "C" fn ones_grad(
        _ud: *mut c_void,
        _x: *const DLManagedTensorVersioned,
        grad_out: *mut DLManagedTensorVersioned,
    ) -> eindir_status_t {
        let t = unsafe { &(*grad_out).dl_tensor };
        let n = unsafe { *t.shape } as usize;
        let data = unsafe { std::slice::from_raw_parts_mut(t.data as *mut f64, n) };
        for v in data.iter_mut() {
            *v = 1.0;
        }
        eindir_status_t::EINDIR_SUCCESS
    }

    fn make_test_objective(dim: usize) -> *mut eindir_objective_t {
        let mut low = vec![-5.0f64; dim];
        let mut high = vec![5.0f64; dim];
        let low_t = unsafe { create_borrowed_f64_1d(low.as_mut_ptr(), dim) };
        let high_t = unsafe { create_borrowed_f64_1d(high.as_mut_ptr(), dim) };

        let obj = unsafe {
            eindir_objective_new(
                dim,
                low_t,
                high_t,
                sum_eval,
                Some(ones_grad),
                std::ptr::null_mut(),
                None,
            )
        };
        unsafe {
            tensor_free(low_t);
            tensor_free(high_t);
        }
        obj
    }

    #[test]
    fn test_objective_lifecycle() {
        let obj = make_test_objective(3);
        assert!(!obj.is_null());
        assert_eq!(unsafe { eindir_objective_dim(obj) }, 3);
        assert_eq!(unsafe { eindir_objective_has_grad(obj) }, 1);
        unsafe { eindir_objective_free(obj) };
    }

    #[test]
    fn test_objective_eval() {
        let obj = make_test_objective(3);
        let mut x_data = [1.0, 2.0, 3.0];
        let x_t = unsafe { create_borrowed_f64_1d(x_data.as_mut_ptr(), 3) };
        let mut value = 0.0;
        let status = unsafe { eindir_objective_eval(obj, x_t, &mut value) };
        assert_eq!(status, eindir_status_t::EINDIR_SUCCESS);
        assert_eq!(value, 6.0);
        unsafe {
            tensor_free(x_t);
            eindir_objective_free(obj);
        }
    }

    #[test]
    fn test_objective_grad() {
        let obj = make_test_objective(3);
        let mut x_data = [1.0, 2.0, 3.0];
        let x_t = unsafe { create_borrowed_f64_1d(x_data.as_mut_ptr(), 3) };
        let mut g_data = [0.0f64; 3];
        let g_t = unsafe { create_borrowed_f64_1d(g_data.as_mut_ptr(), 3) };
        let status = unsafe { eindir_objective_grad(obj, x_t, g_t) };
        assert_eq!(status, eindir_status_t::EINDIR_SUCCESS);
        assert_eq!(g_data, [1.0, 1.0, 1.0]);
        unsafe {
            tensor_free(x_t);
            tensor_free(g_t);
            eindir_objective_free(obj);
        }
    }

    #[test]
    fn test_objective_bounds() {
        let obj = make_test_objective(2);
        let mut buf = [0.0f64; 2];
        let t = unsafe { create_borrowed_f64_1d(buf.as_mut_ptr(), 2) };
        let s = unsafe { eindir_objective_bounds_low(obj, t) };
        assert_eq!(s, eindir_status_t::EINDIR_SUCCESS);
        assert_eq!(buf, [-5.0, -5.0]);

        let s = unsafe { eindir_objective_bounds_high(obj, t) };
        assert_eq!(s, eindir_status_t::EINDIR_SUCCESS);
        assert_eq!(buf, [5.0, 5.0]);
        unsafe {
            tensor_free(t);
            eindir_objective_free(obj);
        }
    }

    #[test]
    fn test_null_arguments() {
        assert_eq!(unsafe { eindir_objective_dim(std::ptr::null()) }, 0);
        assert_eq!(unsafe { eindir_objective_has_grad(std::ptr::null()) }, 0);
        unsafe { eindir_objective_free(std::ptr::null_mut()) };

        let mut v = 0.0;
        let s = unsafe { eindir_objective_eval(std::ptr::null(), std::ptr::null(), &mut v) };
        assert_eq!(s, eindir_status_t::EINDIR_INVALID_PARAMETER);
    }

    #[test]
    fn test_no_grad_fn() {
        let dim = 2;
        let mut low = vec![-1.0f64; dim];
        let mut high = vec![1.0f64; dim];
        let low_t = unsafe { create_borrowed_f64_1d(low.as_mut_ptr(), dim) };
        let high_t = unsafe { create_borrowed_f64_1d(high.as_mut_ptr(), dim) };

        let obj = unsafe {
            eindir_objective_new(
                dim,
                low_t,
                high_t,
                sum_eval,
                None,
                std::ptr::null_mut(),
                None,
            )
        };
        unsafe {
            tensor_free(low_t);
            tensor_free(high_t);
        }

        assert_eq!(unsafe { eindir_objective_has_grad(obj) }, 0);

        let mut x_data = [0.5, 0.5];
        let x_t = unsafe { create_borrowed_f64_1d(x_data.as_mut_ptr(), 2) };
        let mut g_data = [0.0f64; 2];
        let g_t = unsafe { create_borrowed_f64_1d(g_data.as_mut_ptr(), 2) };
        let s = unsafe { eindir_objective_grad(obj, x_t, g_t) };
        assert_eq!(s, eindir_status_t::EINDIR_INVALID_PARAMETER);
        unsafe {
            tensor_free(x_t);
            tensor_free(g_t);
            eindir_objective_free(obj);
        }
    }

    #[test]
    fn test_rust_trait_eval() {
        let obj = make_test_objective(3);
        let wrapper = unsafe { EindirObjectiveWrapper::new(&*obj) };
        let x = ndarray::array![1.0, 2.0, 3.0];
        let val = wrapper.eval(x.view());
        assert_eq!(val, 6.0);
        unsafe { eindir_objective_free(obj) };
    }

    #[test]
    fn test_rust_trait_grad() {
        let obj = make_test_objective(3);
        let wrapper = unsafe { EindirObjectiveWrapper::new(&*obj) };
        let x = ndarray::array![1.0, 2.0, 3.0];
        let g = wrapper.grad(x.view());
        assert_eq!(g, ndarray::array![1.0, 1.0, 1.0]);
        unsafe { eindir_objective_free(obj) };
    }

    /// Verify ABI layout: first field at offset 0 (required for embedding).
    #[test]
    fn eindir_objective_t_is_repr_c() {
        use std::mem::offset_of;
        assert_eq!(offset_of!(eindir_objective_t, dim), 0);
        assert_eq!(
            offset_of!(eindir_objective_t, low),
            std::mem::size_of::<usize>()
        );
    }

    fn last_error() -> String {
        let ptr = eindir_last_error();
        unsafe { std::ffi::CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    /// Mutable pieces of a 1-D DLPack tensor. Pointers in [`Self::managed`]
    /// alias this value, so it must stay put until `eindir_objective_new` returns.
    struct Spec {
        data: *mut f64,
        shape: i64,
        stride: i64,
        null_shape: bool,
        null_strides: bool,
        ndim: i32,
        device: DLDeviceType,
        code: DLDataTypeCode,
        bits: u8,
        lanes: u16,
        byte_offset: u64,
        device_id: i32,
    }

    impl Spec {
        fn f64(data: &mut [f64]) -> Self {
            Self {
                data: data.as_mut_ptr(),
                shape: data.len() as i64,
                stride: 1,
                null_shape: false,
                null_strides: true,
                ndim: 1,
                device: DLDeviceType::kDLCPU,
                code: DLDataTypeCode::kDLFloat,
                bits: 64,
                lanes: 1,
                byte_offset: 0,
                device_id: 0,
            }
        }

        /// A vector of `dim` doubles in [`FarMemory`] under `handle`.
        fn far(handle: usize, dim: usize, device: DLDeviceType, device_id: i32) -> Self {
            Self {
                data: std::ptr::without_provenance_mut(handle),
                shape: dim as i64,
                device,
                device_id,
                ..Self::f64(&mut [])
            }
        }

        fn managed(&mut self) -> DLManagedTensorVersioned {
            DLManagedTensorVersioned {
                version: DLPackVersion { major: 1, minor: 0 },
                manager_ctx: std::ptr::null_mut(),
                deleter: None,
                flags: 0,
                dl_tensor: DLTensor {
                    data: self.data.cast(),
                    device: DLDevice {
                        device_type: self.device,
                        device_id: self.device_id,
                    },
                    ndim: self.ndim,
                    dtype: DLDataType {
                        code: self.code,
                        bits: self.bits,
                        lanes: self.lanes,
                    },
                    shape: if self.null_shape {
                        std::ptr::null_mut()
                    } else {
                        &mut self.shape
                    },
                    strides: if self.null_strides {
                        std::ptr::null_mut()
                    } else {
                        &mut self.stride
                    },
                    byte_offset: self.byte_offset,
                },
            }
        }
    }

    fn new_with(dim: usize, low: &mut Spec, high: &mut Spec) -> *mut eindir_objective_t {
        let low_t = low.managed();
        let high_t = high.managed();
        unsafe {
            eindir_objective_new(
                dim,
                &low_t,
                &high_t,
                sum_eval,
                None,
                std::ptr::null_mut(),
                None,
            )
        }
    }

    fn assert_rejected(dim: usize, low: &mut Spec, high: &mut Spec, needle: &str) {
        let obj = new_with(dim, low, high);
        assert!(obj.is_null(), "expected NULL, last error: {}", last_error());
        let err = last_error();
        assert!(
            err.contains(needle),
            "error {err:?} does not contain {needle:?}"
        );
    }

    fn valid_pair() -> (Vec<f64>, Vec<f64>) {
        (vec![-1.0, -2.0], vec![1.0, 2.0])
    }

    #[test]
    fn bounds_reject_null_shape() {
        let (mut low_data, mut high_data) = valid_pair();
        let mut low = Spec::f64(&mut low_data);
        let mut high = Spec::f64(&mut high_data);
        low.null_shape = true;
        assert_rejected(2, &mut low, &mut high, "bounds_low shape is NULL");
    }

    #[test]
    fn bounds_reject_negative_shape() {
        let (mut low_data, mut high_data) = valid_pair();
        let mut low = Spec::f64(&mut low_data);
        let mut high = Spec::f64(&mut high_data);
        low.shape = -1;
        assert_rejected(
            2,
            &mut low,
            &mut high,
            "bounds_low shape[0] is negative (-1)",
        );
    }

    #[test]
    fn bounds_reject_f32_dtype() {
        let (mut low_data, mut high_data) = valid_pair();
        let mut low = Spec::f64(&mut low_data);
        let mut high = Spec::f64(&mut high_data);
        low.bits = 32;
        assert_rejected(2, &mut low, &mut high, "got f32");
    }

    #[test]
    fn bounds_reject_i64_dtype() {
        let (mut low_data, mut high_data) = valid_pair();
        let mut low = Spec::f64(&mut low_data);
        let mut high = Spec::f64(&mut high_data);
        low.code = DLDataTypeCode::kDLInt;
        assert_rejected(2, &mut low, &mut high, "got i64");
    }

    #[test]
    fn bounds_reject_vector_lanes() {
        let (mut low_data, mut high_data) = valid_pair();
        let mut low = Spec::f64(&mut low_data);
        let mut high = Spec::f64(&mut high_data);
        low.lanes = 2;
        assert_rejected(2, &mut low, &mut high, "got f64x2");
    }

    #[test]
    fn bounds_reject_cuda_device() {
        let (mut low_data, mut high_data) = valid_pair();
        let mut low = Spec::f64(&mut low_data);
        let mut high = Spec::f64(&mut high_data);
        high.device = DLDeviceType::kDLCUDA;
        assert_rejected(
            2,
            &mut low,
            &mut high,
            "bounds_high device_type must be kDLCPU, got CUDA",
        );
    }

    #[test]
    fn bounds_reject_noncontiguous_stride() {
        let (mut low_data, mut high_data) = valid_pair();
        let mut low = Spec::f64(&mut low_data);
        let mut high = Spec::f64(&mut high_data);
        low.null_strides = false;
        low.stride = 2;
        assert_rejected(
            2,
            &mut low,
            &mut high,
            "bounds_low strides must be NULL or 1 for a contiguous vector, got 2",
        );
    }

    #[test]
    fn bounds_accept_unit_stride_null_stride_and_one_element_stride() {
        let (mut low_data, mut high_data) = valid_pair();
        let mut low = Spec::f64(&mut low_data);
        let mut high = Spec::f64(&mut high_data);
        low.null_strides = false;
        high.null_strides = false;
        low.stride = 1;
        high.stride = 1;
        let obj = new_with(2, &mut low, &mut high);
        assert!(!obj.is_null(), "{}", last_error());
        unsafe { eindir_objective_free(obj) };

        let mut low_one = [-4.0];
        let mut high_one = [4.0];
        let mut low = Spec::f64(&mut low_one);
        let mut high = Spec::f64(&mut high_one);
        low.null_strides = false;
        low.stride = 2;
        high.null_strides = false;
        high.stride = 5;
        let obj = new_with(1, &mut low, &mut high);
        assert!(!obj.is_null(), "{}", last_error());
        unsafe { eindir_objective_free(obj) };
    }

    #[test]
    fn bounds_honor_aligned_byte_offset_and_reject_misaligned() {
        let mut low_storage = [99.0, -1.5, -2.5];
        let mut high_storage = [99.0, 3.5, 4.5];
        let mut low = Spec::f64(&mut low_storage);
        let mut high = Spec::f64(&mut high_storage);
        low.shape = 2;
        high.shape = 2;
        let offset = std::mem::size_of::<f64>() as u64;
        low.byte_offset = offset;
        high.byte_offset = offset;
        let obj = new_with(2, &mut low, &mut high);
        assert!(!obj.is_null(), "{}", last_error());
        let mut buf = [0.0; 2];
        let out = unsafe { create_borrowed_f64_1d(buf.as_mut_ptr(), 2) };
        assert_eq!(
            unsafe { eindir_objective_bounds_low(obj, out) },
            eindir_status_t::EINDIR_SUCCESS
        );
        assert_eq!(buf, [-1.5, -2.5]);
        assert_eq!(
            unsafe { eindir_objective_bounds_high(obj, out) },
            eindir_status_t::EINDIR_SUCCESS
        );
        assert_eq!(buf, [3.5, 4.5]);
        unsafe {
            tensor_free(out);
            eindir_objective_free(obj);
        }

        let (mut low_data, mut high_data) = valid_pair();
        let mut low = Spec::f64(&mut low_data);
        let mut high = Spec::f64(&mut high_data);
        low.byte_offset = 1;
        assert_rejected(
            2,
            &mut low,
            &mut high,
            "bounds_low data+byte_offset is not aligned to align_of::<f64>() (8)",
        );

        let (mut low_data, mut high_data) = valid_pair();
        let mut low = Spec::f64(&mut low_data);
        let mut high = Spec::f64(&mut high_data);
        low.byte_offset = u64::MAX;
        assert_rejected(2, &mut low, &mut high, "byte_offset");
        assert!(
            last_error().contains("overflows") || last_error().contains("does not fit"),
            "{}",
            last_error()
        );
    }

    #[test]
    fn bounds_reject_non_finite_values() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut low_data = [bad, 0.0];
            let mut high_data = [1.0, 1.0];
            let mut low = Spec::f64(&mut low_data);
            let mut high = Spec::f64(&mut high_data);
            assert_rejected(2, &mut low, &mut high, "bounds_low[0] is not finite");
        }
        let mut low_data = [-1.0, -1.0];
        let mut high_data = [1.0, f64::INFINITY];
        let mut low = Spec::f64(&mut low_data);
        let mut high = Spec::f64(&mut high_data);
        assert_rejected(2, &mut low, &mut high, "bounds_high[1] is not finite");
    }

    #[test]
    fn bounds_reject_low_above_high_and_accept_equal() {
        let mut low_data = [-1.0, 5.0];
        let mut high_data = [1.0, 4.0];
        let mut low = Spec::f64(&mut low_data);
        let mut high = Spec::f64(&mut high_data);
        assert_rejected(
            2,
            &mut low,
            &mut high,
            "bounds_low[1] (5) > bounds_high[1] (4)",
        );

        let mut low_data = [1.0, 1.0];
        let mut high_data = [1.0, 1.0];
        let mut low = Spec::f64(&mut low_data);
        let mut high = Spec::f64(&mut high_data);
        let obj = new_with(2, &mut low, &mut high);
        assert!(!obj.is_null(), "{}", last_error());
        unsafe { eindir_objective_free(obj) };
    }

    #[test]
    fn bounds_reject_zero_and_oversized_dim() {
        let mut low_data = [-1.0];
        let mut high_data = [1.0];
        let mut low = Spec::f64(&mut low_data);
        let mut high = Spec::f64(&mut high_data);
        assert_rejected(0, &mut low, &mut high, "dim must be greater than 0");

        let dim = (isize::MAX as usize) / std::mem::size_of::<f64>() + 1;
        let obj = unsafe {
            eindir_objective_new(
                dim,
                std::ptr::null(),
                std::ptr::null(),
                sum_eval,
                None,
                std::ptr::null_mut(),
                None,
            )
        };
        assert!(obj.is_null());
        assert!(
            last_error().contains("exceeds the maximum allocatable f64 length"),
            "{}",
            last_error()
        );
    }

    #[test]
    fn accessors_and_eval_grad_reject_invalid_dlpack_tensors() {
        let (mut low_data, mut high_data) = valid_pair();
        let mut low = Spec::f64(&mut low_data);
        let mut high = Spec::f64(&mut high_data);
        let obj = new_with(2, &mut low, &mut high);
        assert!(!obj.is_null(), "{}", last_error());

        // Non-CPU output tensor rejected by bounds_low and bounds_high.
        let mut buf = [0.0_f64; 2];
        let mut bad_out = Spec::f64(&mut buf);
        bad_out.device = DLDeviceType::kDLCUDA;
        let mut bad_out_t = bad_out.managed();
        assert_eq!(
            unsafe { eindir_objective_bounds_low(obj, &mut bad_out_t) },
            eindir_status_t::EINDIR_INVALID_PARAMETER
        );
        assert!(last_error().contains("device_type must be kDLCPU"));
        assert_eq!(
            unsafe { eindir_objective_bounds_high(obj, &mut bad_out_t) },
            eindir_status_t::EINDIR_INVALID_PARAMETER
        );
        assert!(last_error().contains("device_type must be kDLCPU"));

        // Non-zero aligned byte_offset honored by bounds_low and bounds_high.
        let mut padded = [99.0_f64, 0.0, 0.0];
        let mut off_out = Spec::f64(&mut padded);
        off_out.shape = 2;
        off_out.byte_offset = std::mem::size_of::<f64>() as u64;
        let mut off_out_t = off_out.managed();
        assert_eq!(
            unsafe { eindir_objective_bounds_low(obj, &mut off_out_t) },
            eindir_status_t::EINDIR_SUCCESS
        );
        assert_eq!(padded, [99.0, -1.0, -2.0]);
        assert_eq!(
            unsafe { eindir_objective_bounds_high(obj, &mut off_out_t) },
            eindir_status_t::EINDIR_SUCCESS
        );
        assert_eq!(padded, [99.0, 1.0, 2.0]);

        // float32 x rejected by eindir_objective_eval before callback runs.
        let mut f32_x = [1.0_f32, 2.0];
        let mut bad_x = Spec::f64(&mut buf);
        bad_x.data = f32_x.as_mut_ptr().cast();
        bad_x.code = DLDataTypeCode::kDLFloat;
        bad_x.bits = 32;
        let bad_x_t = bad_x.managed();
        let mut val = 0.0;
        assert_eq!(
            unsafe { eindir_objective_eval(obj, &bad_x_t, &mut val) },
            eindir_status_t::EINDIR_INVALID_PARAMETER
        );
        assert!(last_error().contains("dtype must be float64"));

        // Non-contiguous stride rejected by eindir_objective_grad.
        let mut x_data = [1.0_f64, 2.0];
        let mut x_spec = Spec::f64(&mut x_data);
        let x_t = x_spec.managed();
        let mut g_data = [0.0_f64; 4];
        let mut bad_g = Spec::f64(&mut g_data);
        bad_g.shape = 2;
        bad_g.null_strides = false;
        bad_g.stride = 2;
        let mut bad_g_t = bad_g.managed();
        assert_eq!(
            unsafe { eindir_objective_grad(obj, &x_t, &mut bad_g_t) },
            eindir_status_t::EINDIR_INVALID_PARAMETER
        );
        assert!(last_error().contains("strides must be NULL or 1"));

        unsafe { eindir_objective_free(obj) };
    }

    const CUDA: i32 = DLDeviceType::kDLCUDA as i32;
    /// A device code that the enum in `dlpk` does not have.
    const NOT_IN_DLPK: i32 = 99;

    /// Memory that the host cannot read. A tensor there carries a small integer
    /// as `data`, so code that takes it for an address faults.
    #[derive(Default)]
    struct FarMemory {
        buffers: RefCell<Vec<Vec<f64>>>,
        devices: RefCell<Vec<[i32; 2]>>,
    }

    impl FarMemory {
        fn store(&self, values: &[f64]) -> usize {
            self.buffers.borrow_mut().push(values.to_vec());
            self.buffers.borrow().len()
        }

        fn load(&self, handle: usize) -> Vec<f64> {
            self.buffers.borrow()[handle - 1].clone()
        }
    }

    /// The sum of squares of a point in far memory or in host memory.
    unsafe extern "C" fn far_eval(
        memory: *mut c_void,
        x: *const DLManagedTensorVersioned,
        out: *mut f64,
    ) -> eindir_status_t {
        let memory = unsafe { &*memory.cast::<FarMemory>() };
        let on = unsafe { tensor_device(x) };
        memory.devices.borrow_mut().push(on);
        let t = unsafe { &(*x).dl_tensor };
        let point = if on[0] == EINDIR_TENSOR_DEVICE_CPU {
            unsafe { std::slice::from_raw_parts(t.data.cast::<f64>(), *t.shape as usize) }.to_vec()
        } else {
            memory.load(t.data.addr())
        };
        unsafe { *out = point.iter().map(|v| v * v).sum() };
        eindir_status_t::EINDIR_SUCCESS
    }

    /// Its gradient, both tensors in far memory.
    unsafe extern "C" fn far_grad(
        memory: *mut c_void,
        x: *const DLManagedTensorVersioned,
        grad_out: *mut DLManagedTensorVersioned,
    ) -> eindir_status_t {
        let memory = unsafe { &*memory.cast::<FarMemory>() };
        memory
            .devices
            .borrow_mut()
            .extend(unsafe { [tensor_device(x), tensor_device(grad_out)] });
        let [x, out] = unsafe {
            [
                (*x).dl_tensor.data.addr(),
                (*grad_out).dl_tensor.data.addr(),
            ]
        };
        let gradient = memory.load(x).iter().map(|v| 2.0 * v).collect();
        memory.buffers.borrow_mut()[out - 1] = gradient;
        eindir_status_t::EINDIR_SUCCESS
    }

    fn tensors_on(device: i32) -> eindir_objective_descriptor_t {
        eindir_objective_descriptor_t {
            schema_id: c"eindir.objective-descriptor.v1".as_ptr(),
            producer_id: c"test".as_ptr(),
            length_unit: c"angstrom".as_ptr(),
            energy_unit: c"eV".as_ptr(),
            energy_sign: 1,
            gradient_sign: 1,
            operations: EINDIR_OBJECTIVE_OPERATION_ENERGY | EINDIR_OBJECTIVE_OPERATION_FORCES,
            tensor_device_type: device,
            tensor_dtype_code: EINDIR_TENSOR_DTYPE_FLOAT,
            tensor_dtype_bits: 64,
            tensor_dtype_lanes: 1,
            tensor_layout: EINDIR_TENSOR_LAYOUT_CONTIGUOUS,
            callback_lifetime: EINDIR_CALLBACK_LIFETIME_BORROWED_SYNC,
        }
    }

    /// Runs `check` on an embedded two-dimensional objective in far memory.
    fn with_far_objective(
        descriptor: Option<&eindir_objective_descriptor_t>,
        check: impl FnOnce(&eindir_objective_t, &FarMemory),
    ) {
        let memory = FarMemory::default();
        let (mut low, mut high) = valid_pair();
        let objective = eindir_objective_t {
            dim: 2,
            low: low.as_mut_ptr(),
            high: high.as_mut_ptr(),
            eval_fn: far_eval,
            grad_fn: Some(far_grad),
            user_data: (&raw const memory).cast_mut().cast(),
            free_fn: None,
            descriptor: descriptor.map_or(std::ptr::null(), |d| d),
        };
        check(&objective, &memory);
    }

    #[test]
    fn an_objective_on_a_device_gets_its_tensors_there() {
        with_far_objective(Some(&tensors_on(CUDA)), |objective, memory| {
            let gradient = memory.store(&[0.0, 0.0]);
            let mut x = Spec::far(memory.store(&[3.0, -4.0]), 2, DLDeviceType::kDLCUDA, 1);
            let mut out = Spec::far(gradient, 2, DLDeviceType::kDLCUDA, 1);
            assert_eq!(eval(objective, &x.managed()), Ok(25.0));
            assert_eq!(grad(objective, &x.managed(), &mut out.managed()), Ok(()));
            assert_eq!(memory.load(gradient), [6.0, -8.0]);
            assert_eq!(*memory.devices.borrow(), [[CUDA, 1]; 3]);
        });
    }

    #[test]
    fn a_tensor_on_another_device_does_not_reach_the_callbacks() {
        with_far_objective(Some(&tensors_on(CUDA)), |objective, memory| {
            let mut host = [3.0, -4.0];
            let mut x = Spec::f64(&mut host);
            let refusal = "x device_type must be kDLCUDA, got CPU";
            assert_refused(eval(objective, &x.managed()), refusal);
            let handle = memory.store(&[0.0, 0.0]);
            let mut out = Spec::far(handle, 2, DLDeviceType::kDLCUDA, 0);
            assert_refused(grad(objective, &x.managed(), &mut out.managed()), refusal);
            assert_refused(
                grad(objective, &out.managed(), &mut x.managed()),
                "grad_out device_type must be kDLCUDA, got CPU",
            );
            assert!(memory.devices.borrow().is_empty());
        });
        // No descriptor, or one that names no device, means the CPU.
        for descriptor in [None, Some(&tensors_on(0))] {
            with_far_objective(descriptor, |objective, memory| {
                let handle = memory.store(&[3.0, -4.0]);
                let mut x = Spec::far(handle, 2, DLDeviceType::kDLCUDA, 0);
                assert_refused(
                    eval(objective, &x.managed()),
                    "x device_type must be kDLCPU, got CUDA",
                );
                assert!(memory.devices.borrow().is_empty());
            });
        }
    }

    #[test]
    fn a_gradient_is_written_on_the_device_of_its_point() {
        with_far_objective(
            Some(&tensors_on(EINDIR_TENSOR_DEVICE_ANY)),
            |objective, memory| {
                let mut x = Spec::far(memory.store(&[3.0, -4.0]), 2, DLDeviceType::kDLCUDA, 1);
                let handle = memory.store(&[0.0, 0.0]);
                let mut out = Spec::far(handle, 2, DLDeviceType::kDLCUDA, 0);
                assert_refused(
                    grad(objective, &x.managed(), &mut out.managed()),
                    "grad_out is on CUDA 0 and x is on CUDA 1",
                );
                let mut host = [0.0, 0.0];
                let mut out = Spec::f64(&mut host);
                assert_refused(
                    grad(objective, &x.managed(), &mut out.managed()),
                    "grad_out is on CPU 0 and x is on CUDA 1",
                );
                assert!(memory.devices.borrow().is_empty());
            },
        );
    }

    #[test]
    fn a_tensor_without_memory_is_refused_on_every_device() {
        with_far_objective(Some(&tensors_on(CUDA)), |objective, memory| {
            let mut x = Spec::far(0, 2, DLDeviceType::kDLCUDA, 0);
            assert_refused(eval(objective, &x.managed()), "x data is NULL");
            assert!(memory.devices.borrow().is_empty());
        });
    }

    #[test]
    fn an_objective_for_every_device_reads_the_device_from_the_tensor() {
        with_far_objective(
            Some(&tensors_on(EINDIR_TENSOR_DEVICE_ANY)),
            |objective, memory| {
                let mut host = [1.0, 2.0];
                let mut x = Spec::f64(&mut host);
                assert_eq!(eval(objective, &x.managed()), Ok(5.0));
                // The CPU checks still hold there.
                x.byte_offset = 1;
                assert_refused(eval(objective, &x.managed()), "is not aligned");

                let mut x = Spec::far(memory.store(&[3.0, -4.0]), 2, DLDeviceType::kDLCUDA, 1);
                let mut far = x.managed();
                assert_eq!(eval(objective, &far), Ok(25.0));
                // The enum cannot hold this code, so it is written in place and
                // read only through pointers.
                let far = &raw mut far;
                unsafe {
                    (&raw mut (*far).dl_tensor.device)
                        .cast::<i32>()
                        .write(NOT_IN_DLPK)
                };
                assert_eq!(eval(objective, far), Ok(25.0));
                assert_eq!(
                    *memory.devices.borrow(),
                    [[EINDIR_TENSOR_DEVICE_CPU, 0], [CUDA, 1], [NOT_IN_DLPK, 1]]
                );
            },
        );
    }

    #[test]
    fn a_device_code_without_a_name_is_reported_as_a_number() {
        with_far_objective(Some(&tensors_on(CUDA)), |objective, memory| {
            let mut x = Spec::far(memory.store(&[3.0, -4.0]), 2, DLDeviceType::kDLCUDA, 0);
            let mut far = x.managed();
            let far = &raw mut far;
            unsafe {
                (&raw mut (*far).dl_tensor.device)
                    .cast::<i32>()
                    .write(NOT_IN_DLPK)
            };
            assert_refused(
                eval(objective, far),
                "x device_type must be kDLCUDA, got 99",
            );
        });
    }

    #[test]
    fn a_dtype_code_without_a_name_is_reported_as_a_number() {
        with_far_objective(None, |objective, memory| {
            let mut host = [3.0, -4.0];
            let mut x = Spec::f64(&mut host);
            let mut tensor = x.managed();
            let tensor = &raw mut tensor;
            unsafe {
                (&raw mut (*tensor).dl_tensor.dtype)
                    .cast::<u8>()
                    .write(NOT_IN_DLPK as u8)
            };
            assert_refused(
                eval(objective, tensor),
                "x dtype must be float64 (kDLFloat bits=64 lanes=1), got code=99 bits=64 lanes=1",
            );
            assert!(memory.devices.borrow().is_empty());
        });
    }

    #[test]
    fn the_rust_view_is_nan_for_an_objective_on_a_device() {
        with_far_objective(Some(&tensors_on(CUDA)), |objective, memory| {
            let view = unsafe { EindirObjectiveWrapper::new(objective) };
            let x = ndarray::array![3.0, -4.0];
            assert!(view.eval(x.view()).is_nan());
            assert!(
                last_error().contains("takes tensors on CUDA"),
                "{}",
                last_error()
            );
            assert!(view.grad(x.view()).iter().all(|g| g.is_nan()));
            assert!(memory.devices.borrow().is_empty());
        });
        with_far_objective(
            Some(&tensors_on(EINDIR_TENSOR_DEVICE_ANY)),
            |objective, _| {
                let view = unsafe { EindirObjectiveWrapper::new(objective) };
                assert_eq!(view.eval(ndarray::array![3.0, -4.0].view()), 25.0);
            },
        );
    }

    #[test]
    fn a_failed_gradient_callback_is_nan_in_rust() {
        unsafe extern "C" fn fails(
            _memory: *mut c_void,
            _x: *const DLManagedTensorVersioned,
            _grad_out: *mut DLManagedTensorVersioned,
        ) -> eindir_status_t {
            eindir_status_t::EINDIR_INTERNAL_ERROR
        }
        with_far_objective(None, |objective, _| {
            let objective = eindir_objective_t {
                grad_fn: Some(fails),
                ..unsafe { std::ptr::read(objective) }
            };
            let view = unsafe { EindirObjectiveWrapper::new(&objective) };
            let gradient = view.grad(ndarray::array![3.0, -4.0].view());
            assert_eq!(gradient.len(), 2);
            assert!(gradient.iter().all(|g| g.is_nan()), "{gradient}");
        });
    }

    fn eval(
        objective: *const eindir_objective_t,
        x: *const DLManagedTensorVersioned,
    ) -> Result<f64, String> {
        let mut value = f64::NAN;
        match unsafe { eindir_objective_eval(objective, x, &mut value) } {
            eindir_status_t::EINDIR_SUCCESS => Ok(value),
            _ => Err(last_error()),
        }
    }

    fn grad(
        objective: *const eindir_objective_t,
        x: *const DLManagedTensorVersioned,
        grad_out: *mut DLManagedTensorVersioned,
    ) -> Result<(), String> {
        match unsafe { eindir_objective_grad(objective, x, grad_out) } {
            eindir_status_t::EINDIR_SUCCESS => Ok(()),
            _ => Err(last_error()),
        }
    }

    fn assert_refused<T: std::fmt::Debug>(outcome: Result<T, String>, reason: &str) {
        let message = outcome.expect_err(reason);
        assert!(
            message.contains(reason),
            "{message:?} does not contain {reason:?}"
        );
    }
}
