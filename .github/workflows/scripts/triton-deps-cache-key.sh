#!/usr/bin/env bash
# Compute the key inside the job container using the checkout that will be built.
set -euo pipefail

cd "${1:-.}"
export LC_ALL=C
shopt -s nullglob
files=(cmake/llvm-hash.txt cmake/json-version.txt third_party/ascend/patch/llvm_patch_*.patch)
digest=$(sha256sum "${files[@]}" | sha256sum)
source /etc/os-release
echo "key=triton-deps-${ID}-${VERSION_ID}-${RUNNER_ARCH}-${digest%% *}" >> "$GITHUB_OUTPUT"
