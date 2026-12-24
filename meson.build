# Meson glue for eindir-core.
#
# This script exists so downstream C/C++ projects can consume the
# cargo-built eindir-core staticlib, either installed or by vendoring this
# repository as a meson subproject that provides `dependency('eindir-core')`.
# The Rust crate itself is built through cargo (not meson's native rust
# target) so all transitive crate dependencies (ndarray, thiserror, dlpk,
# etc.) resolve the same way they do in a plain `cargo build`. cbindgen
# generates the public C header from the FFI surface in src/.
project(
    'eindir-core',
    ['rust', 'c'],
    # Generated from Cargo.toml; run tools/sync-version.sh after a bump.
    # [[[cog import cargo_version; cog.outl(f"    version: '{cargo_version.VERSION}',") ]]]
    version: '0.11.0',
    # [[[end]]]
    meson_version: '>=1.8.0',
    default_options: [
        'buildtype=debugoptimized',
        'warning_level=3',
        'c_std=c99',
        'rust_std=2024',
        'b_ndebug=if-release',
    ],
)

# Sanity checks
cc = meson.get_compiler('c')
rc = meson.get_compiler('rust')
if rc.version().version_compare('< 1.89.0')
    error('eindir-core requires Rust 1.89.0')
endif

cbindgen_prog = find_program('cbindgen', version: '>=0.29.0', required: true)

# C header, generated in the build directory. A copy in include/ would make
# cargo rebuild the crate every time, because build.rs watches that directory.
eindir_header = custom_target(
    'cbindgen-eindir',
    input: files('cbindgen.toml', 'src/lib.rs'),
    depend_files: files('src/ffi.rs', 'src/ffi_try.rs'),
    output: 'eindir-core.h',
    command: [
        cbindgen_prog,
        '-q',
        '--config',
        '@INPUT0@',
        '--crate',
        'eindir',
        '--output',
        '@OUTPUT@',
        '--',
        '@INPUT1@',
    ],
    install: true,
    install_dir: get_option('includedir'),
    build_by_default: true,
)
install_headers('include/eindir-core.hpp', 'include/eindir-tvm-ffi.hpp')

cargo_prog = find_program('cargo', required: true)

# Build the Rust library via cargo to ensure all dependencies
# (ndarray, thiserror, dlpk, etc.) are properly resolved and linked.
# Meson's native library(rust_abi: 'c') bypasses Cargo, making
# external crates unavailable.
#
# On Windows cargo produces .lib; elsewhere .a.
if host_machine.system() == 'windows'
    _cargo_lib_name = 'eindir_core.lib'
else
    _cargo_lib_name = 'libeindir_core.a'
endif

_py = find_program('python3', 'python')

# The C ABI is the feature `capi`: without it the library has no `eindir_`
# symbol. Cargo knows its own inputs, so it runs in every build.
eindir_cargo = custom_target(
    'eindir-cargo',
    input: files('Cargo.toml'),
    output: _cargo_lib_name,
    command: [
        _py, '-c',
        'import subprocess, shutil, sys; ' +
        'subprocess.check_call([sys.argv[1], "build", "--release", "--locked", "--lib", "--features", "capi", "--manifest-path", sys.argv[2], "--target-dir", sys.argv[3] + "/cargo-target"]); ' +
        'shutil.copy2(sys.argv[3] + "/cargo-target/release/" + sys.argv[4], sys.argv[5])',
        cargo_prog, '@INPUT0@', '@PRIVATE_DIR@', _cargo_lib_name, '@OUTPUT0@',
    ],
    build_always_stale: true,
    build_by_default: true,
    install: true,
    install_dir: get_option('libdir'),
)

# System dependencies required when statically linking a Rust library
_rust_sys_deps = []
if host_machine.system() == 'linux'
    _rust_sys_deps += [
        dependency('threads'),
        cc.find_library('dl', required: true),
        cc.find_library('m', required: true),
    ]
elif host_machine.system() == 'darwin'
    _rust_sys_deps += [dependency('threads')]
elif host_machine.system() == 'windows'
    _rust_sys_deps += [
        cc.find_library('ws2_32', required: true),
        cc.find_library('userenv', required: true),
        cc.find_library('bcrypt', required: true),
        cc.find_library('ntdll', required: true),
    ]
endif

if get_option('with_tests')
    test('cargo-tests', cargo_prog,
        args: ['test', '--manifest-path', meson.project_source_root() / 'Cargo.toml'],
        timeout: 300,
    )
endif

# Use link_args rather than link_with so that Meson never attempts to
# promote the link to link_whole for installed static library consumers.
# link_whole does not support custom_targets. Passing the archive path
# via link_args sidesteps this entirely while working for both shared
# and static consumers. The custom_targets in sources ensure build
# ordering (cargo and cbindgen run before any consumer needs their output).
eindir_dep = declare_dependency(
    link_args: [eindir_cargo.full_path()],
    sources: [eindir_cargo, eindir_header],
    dependencies: _rust_sys_deps,
    include_directories: include_directories('.', 'include'),
)
meson.override_dependency('eindir-core', eindir_dep)

# The file is meson-eindir-core.pc, next to the eindir-core.pc of cargo-c.
import('pkgconfig').generate(
    name: 'eindir-core',
    filebase: 'meson-eindir-core',
    description: 'ND objective function and sampling primitives',
    version: meson.project_version(),
    libraries: [eindir_cargo, _rust_sys_deps],
)
