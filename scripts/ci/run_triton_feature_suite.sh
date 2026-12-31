#!/usr/bin/env bash
set -eo pipefail

export CASE_REPORT_DIR="$GITHUB_WORKSPACE/$CASE_REPORT_FOLDER"
export CASE_INVENTORY="$GITHUB_WORKSPACE/case-inventory/inventory.xlsx"
mkdir "$CASE_REPORT_DIR"
echo "Preparing $CASE_SUITE on $CASES_BRANCH" | tee "$CASE_REPORT_DIR/progress.log"
source /usr/local/Ascend/cann/set_env.sh

# Pod-local storage avoids copying virtualenv symlinks when the runner syncs steps.
work=$(mktemp -d /tmp/triton-feature.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
export VIRTUAL_ENV="$work/venv"
case "$CASE_SUITE" in
    triton_community_cases|interpreter_cases)
        "$PYTHON" -m venv "$VIRTUAL_ENV"
        "$VIRTUAL_ENV/bin/python" -I -m pip install pytest pytest-xdist pytest-timeout==2.4.0 openpyxl==3.1.5 numpy==1.26.4 scipy==1.16.3 'pandas<3'
        "$VIRTUAL_ENV/bin/python" -I -m pip check
        "$PYTHON" -m venv --without-pip --system-site-packages "$VIRTUAL_ENV"
        if [[ "$CASE_SUITE" == interpreter_cases ]]; then export TRITON_INTERPRET=1; fi
        ;;
    libdevice_simd_cases|libdevice_simt_cases)
        "$PYTHON" -m venv --system-site-packages "$VIRTUAL_ENV"
        "$VIRTUAL_ENV/bin/python" -m pip install --find-links https://download.pytorch.org/whl/cpu/torch/ \
            'torch==2.13.0+cpu' 'torch-npu==2.13.0' -r "$GITHUB_WORKSPACE/requirements.txt" \
            numpy==2.5.4 scipy==1.18.1 pytest pytest-xdist openpyxl==3.1.5
        export TRITON_ENABLE_LIBDEVICE_SIMT=1
        if [[ "$CASE_SUITE" == libdevice_simt_cases ]]; then export TRITON_ALL_BLOCKS_PARALLEL=0; fi
        ;;
    *)
        "$PYTHON" -m venv --system-site-packages "$VIRTUAL_ENV"
        "$VIRTUAL_ENV/bin/python" -m pip install pytest pytest-xdist scipy openpyxl==3.1.5
        if [[ "$CASE_SUITE" == triton_graphic_optimize || "$CASE_SUITE" == triton_auto_block_batching ]]; then
            "$VIRTUAL_ENV/bin/python" -m pip install einops
        fi
        ;;
esac
export PATH="$VIRTUAL_ENV/bin:$PATH"
python -m pip install --force-reinstall --no-deps "$GITHUB_WORKSPACE"/wheelhouse/*.whl
bisheng_bin=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib") + "/triton/backends/ascend/bishengir/bin")')
test -x "$bisheng_bin/bishengir-compile"
export PATH="$bisheng_bin:$PATH"
python - <<'PY'
import os
import numpy, scipy, torch, torch_npu, triton

suite = os.environ["CASE_SUITE"]
print(f"{suite} runtime: numpy={numpy.__version__}, scipy={scipy.__version__}, torch={torch.__version__}, triton={triton.__version__}")
if suite in {"triton_community_cases", "interpreter_cases"}:
    assert (numpy.__version__, scipy.__version__) == ("1.26.4", "1.16.3")
if suite in {"libdevice_simt_cases", "libdevice_simd_cases"}:
    assert (numpy.__version__, scipy.__version__) == ("2.5.4", "1.18.1")
PY
command=(python -u "$GITHUB_WORKSPACE/scripts/ci/run_triton_feature_cases.py")
if [[ -n "${SUITE_TIMEOUT_SECONDS:-}" ]]; then
    command=(timeout --kill-after=30s "$SUITE_TIMEOUT_SECONDS" "${command[@]}")
fi
"${command[@]}" | tee -a "$CASE_REPORT_DIR/progress.log"
