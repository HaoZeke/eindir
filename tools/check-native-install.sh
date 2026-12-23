#!/usr/bin/env bash
# Install the C library with Meson and with CMake, each into an empty prefix,
# and run tests/ffi_smoke.c against what is there. Then build the same program
# in a Meson and in a CMake project that contain this repository.
# DLPACK_ROOT is the DLPack 1.0 source tree.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
dlpack=${DLPACK_ROOT:?set it to the DLPack 1.0 source tree}/include
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# Compile the C program with the given flags and run it.
run_c() {
    local name=$1
    shift
    "${CC:-cc}" -std=c99 -Wall -Wextra -Werror -I"$dlpack" tests/ffi_smoke.c "$@" -o "$work/$name"
    "$work/$name"
    echo "$name: ffi_smoke passed"
}

# Compile the C++ header in a prefix.
check_cpp() {
    "${CXX:-c++}" -std=c++17 -Wall -Wextra -Wpedantic -Werror -I"$dlpack" -I"$1/include" \
        -fsyntax-only tests/header_check.cpp
    test -f "$1/include/eindir-tvm-ffi.hpp"
}

prefix=$work/prefix-meson
meson setup "$work/meson" --prefix "$prefix" --libdir lib
meson install -C "$work/meson"
check_cpp "$prefix"
flags=$(PKG_CONFIG_PATH=$prefix/lib/pkgconfig pkg-config --cflags --libs meson-eindir-core)
# shellcheck disable=SC2086
run_c meson-static $flags

prefix=$work/prefix-cmake
cmake -S . -B "$work/cmake" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$work/cmake"
cmake --install "$work/cmake"
check_cpp "$prefix"
run_c cmake-static -I"$prefix/include" "$prefix/lib/libeindir_core.a" -lpthread -ldl -lm
run_c cmake-shared -I"$prefix/include" -L"$prefix/lib" -Wl,-rpath,"$prefix/lib" -leindir_core

consumer=$work/consumer
mkdir -p "$consumer/subprojects"
ln -s "$root" "$consumer/subprojects/eindir"
cp tests/ffi_smoke.c "$consumer"
cat >"$consumer/meson.build" <<'MESON'
project('consumer', 'c', default_options: ['c_std=c99'])
executable('consumer', 'ffi_smoke.c',
    dependencies: dependency('eindir-core', fallback: 'eindir'))
MESON
cat >"$consumer/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.22)
project(consumer C CXX)
add_subdirectory(subprojects/eindir)
add_executable(consumer ffi_smoke.c)
target_link_libraries(consumer PRIVATE eindir-core::eindir-core)
CMAKE

# Only the target `consumer` is built, so it must bring the library and the
# header by itself.
meson setup "$work/consumer-meson" "$consumer" -Dc_args="-I$dlpack"
meson compile -C "$work/consumer-meson" consumer
"$work/consumer-meson/consumer"
echo "meson-subproject: ffi_smoke passed"
cmake -S "$consumer" -B "$work/consumer-cmake" -DCMAKE_C_FLAGS="-I$dlpack"
cmake --build "$work/consumer-cmake" --target consumer
"$work/consumer-cmake/consumer"
echo "cmake-subdirectory: ffi_smoke passed"
