# CMake glue for eindir-core.
#
# Mirrors the meson script: drives the Rust crate build through Corrosion
# (so cargo handles every transitive crate dep), generates the public
# C header via cbindgen, and exposes an `eindir-core::eindir-core` target
# that downstream `add_subdirectory` consumers can link against. The
# cargo-c-installed pkg-config file (`eindir-core.pc`) gives system-wide
# consumers an alternate, install-time entry point.
cmake_minimum_required(VERSION 3.22)
# Generated from Cargo.toml; run tools/sync-version.sh after a bump.
# [[[cog import cargo_version; cog.outl(f"project(eindir-core VERSION {cargo_version.VERSION} LANGUAGES C CXX)") ]]]
project(eindir-core VERSION 0.10.0 LANGUAGES C CXX)
# [[[end]]]

# Corrosion builds the Rust crate from Cargo.toml
include(FetchContent)
FetchContent_Declare(
    Corrosion
    GIT_REPOSITORY https://github.com/corrosion-rs/corrosion.git
    GIT_TAG a1a1aaa057a5da656c06c3d8505b767a4e941709 # v0.5.2
)
FetchContent_MakeAvailable(Corrosion)

# The C ABI is the feature `capi`: without it the libraries have no `eindir_`
# symbol.
corrosion_import_crate(MANIFEST_PATH ${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml
                       CRATES eindir-core
                       FEATURES capi
                       LOCKED)
# Corrosion >=0.5 mirrors cargo's post-1.79 dash-to-underscore rule for
# library target names, so the imported target is `eindir_core` even though
# the package name is `eindir-core`.
corrosion_set_env_vars(eindir_core "CARGO_CFG_TARGET_OS=$<LOWER_CASE:${CMAKE_SYSTEM_NAME}>")

# Generate the C header via cbindgen, in the build directory. A copy in
# include/ would make cargo rebuild the crate, because build.rs watches it.
find_program(CBINDGEN cbindgen REQUIRED)
set(EINDIR_HEADER ${CMAKE_CURRENT_BINARY_DIR}/include/eindir-core.h)
add_custom_command(
    OUTPUT ${EINDIR_HEADER}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/include
    COMMAND ${CBINDGEN}
        -q
        --config ${CMAKE_CURRENT_SOURCE_DIR}/cbindgen.toml
        --crate eindir
        --output ${EINDIR_HEADER}
        -- ${CMAKE_CURRENT_SOURCE_DIR}/src/lib.rs
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/cbindgen.toml
            ${CMAKE_CURRENT_SOURCE_DIR}/src/lib.rs
            ${CMAKE_CURRENT_SOURCE_DIR}/src/ffi.rs
            ${CMAKE_CURRENT_SOURCE_DIR}/src/ffi_try.rs
    COMMENT "Generating eindir-core.h via cbindgen"
)
add_custom_target(eindir-core-header ALL DEPENDS ${EINDIR_HEADER})
add_dependencies(eindir_core eindir-core-header)

# Exported target for consumers: eindir-core::eindir-core
add_library(eindir-core::eindir-core ALIAS eindir_core)

target_include_directories(eindir_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Install the headers and both libraries
include(GNUInstallDirs)
install(FILES
    ${EINDIR_HEADER}
    include/eindir-core.hpp
    include/eindir-tvm-ffi.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES $<TARGET_FILE:eindir_core-static>
    DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(IMPORTED_RUNTIME_ARTIFACTS eindir_core-shared
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
