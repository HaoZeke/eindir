#!/usr/bin/env bash
# usage: dlpack.sh FOLDER   Puts the DLPack source into FOLDER, unless it is there.
#
# eindir-core.h needs the version that eindir_core_abi_stamp() reports. Ubuntu's libdlpack-dev
# is 0.6. Upstream publishes no checksum for a release, so this is the one of GitHub's archive
# of the tag v1.0 (commit bbd2f4d32427e548797929af08cfe2a9cbb3cf12).
set -euo pipefail

version=1.0
sha256=f8cfdcb634ff3cf0e3d9a3426e019e1c6469780a3b0020c9bc4ecc09cf9abcb1
[ ! -f "$1/include/dlpack/dlpack.h" ] || exit 0

mkdir -p "$1"
archive=$1/archive.tar.gz
curl -fsSL --retry 5 "https://github.com/dmlc/dlpack/archive/refs/tags/v$version.tar.gz" --output "$archive"
if command -v sha256sum > /dev/null; then
  sha256sum -c - <<< "$sha256  $archive"
else
  shasum -a 256 -c - <<< "$sha256  $archive"
fi
tar -xzf "$archive" -C "$1" --strip-components=1
rm "$archive"
