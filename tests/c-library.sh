#!/usr/bin/env bash
# Compiles and runs the C and C++ programs of this folder against an installed library, which
# pkg-config finds.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"$root/tools/dlpack.sh" "$work/dlpack"
cd "$work"

read -ra flags <<< "$(pkg-config --cflags eindir-core)"
read -ra library <<< "$(pkg-config --libs eindir-core)"
library+=("-Wl,-rpath,$(pkg-config --variable=libdir eindir-core)")
warnings=(-Wall -Wextra -Werror)

cc -std=c99 "${warnings[@]}" -Wpedantic -Idlpack/include "${flags[@]}" -c "$root/tests/header_check.c"
c++ -std=c++17 "${warnings[@]}" -Wpedantic -Idlpack/include "${flags[@]}" -c "$root/tests/header_check.cpp"

cc -std=c99 "${warnings[@]}" -Idlpack/include "${flags[@]}" "$root/tests/ffi_smoke.c" "${library[@]}" -o ffi_smoke
./ffi_smoke
if command -v valgrind > /dev/null; then
  valgrind --leak-check=full --show-leak-kinds=definite,indirect --track-origins=yes --error-exitcode=1 ./ffi_smoke
fi

# The wheel has the headers, with their own DLPack, and the library.
python3 -m venv tvm
tvm/bin/pip install --quiet "apache-tvm-ffi==0.1.16"
folder=$(tvm/bin/tvm-ffi-config --libdir)
c++ -std=c++17 "${warnings[@]}" -isystem "$(tvm/bin/tvm-ffi-config --includedir)" "${flags[@]}" \
  "$root/tests/tvm_ffi_objective.cpp" "${library[@]}" -Wl,-rpath,"$folder" -L"$folder" -ltvm_ffi -o tvm_ffi_objective
./tvm_ffi_objective
