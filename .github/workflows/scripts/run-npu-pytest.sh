#!/usr/bin/env bash
set -eo pipefail

# A retry must not launch a second pytest process if the runner lost the step outputs.
reports_dir="npu-test-reports.${GITHUB_RUN_ID:?}.${GITHUB_RUN_ATTEMPT:?}"
if ! mkdir "$reports_dir"; then
  echo "::error::Cannot create $reports_dir for this attempt. Refusing to run pytest twice."
  exit 1
fi
echo "reports_dir=$reports_dir" >> "$GITHUB_OUTPUT"

source /usr/local/Ascend/cann/set_env.sh
export PATH="/usr/local/bisheng/tools/bishengir/bin:$PATH"
NUM_PROCS=$(( $(nproc) / 9 ))
if [ "$NUM_PROCS" -lt 1 ]; then NUM_PROCS=1; fi

for suite in pytest_ut autotune_ut reuse_ut; do
  echo "Running $suite with $PYTHON"
  "$PYTHON" -m pytest -s -v -n "$NUM_PROCS" --dist=loadfile \
    --junitxml="$reports_dir/$suite.xml" "third_party/ascend/unittest/$suite"
  if [[ ! -s "$reports_dir/$suite.xml" ]]; then
    echo "::error::pytest returned without writing a report for $suite"
    exit 1
  fi
done
# TODO: Re-enable kernels/test_triton_kernel.py once the intermittent failures are fixed.
echo "completed=true" >> "$GITHUB_OUTPUT"
