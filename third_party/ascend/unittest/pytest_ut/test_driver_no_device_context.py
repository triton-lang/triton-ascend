# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""Device-property queries must work without a device context.

torch._inductor spawns its codecache compile worker with
``TORCH_DEVICE_BACKEND_AUTOLOAD=0``, so a compile-only process never loads the
device backend and ``torch.npu`` does not exist (torch_npu relies on this:
torch_npu/_inductor/__init__.py::_warm_triton_npu_utils_cache documents "No NPU
context is required to compile").  NPUUtils must degrade there instead of
raising ``AttributeError: module 'torch' has no attribute 'npu'``, which used
to fail every Ascend 950 kernel compiled in the sidecar.
"""

import json
import os
import subprocess
import sys

import pytest

_PROBE = r"""
import json
import torch
from triton.backends.ascend import driver

utils = driver.NPUUtils()
out = {"has_npu": hasattr(torch, "npu")}
try:
    out["device_limit"] = list(utils.get_device_limit())
except Exception as e:  # noqa: BLE001
    out["device_limit_error"] = type(e).__name__
try:
    out["device_properties"] = utils.get_device_properties("npu")
except Exception as e:  # noqa: BLE001
    out["device_properties_error"] = type(e).__name__
print(json.dumps(out))
"""


def _run(extra_env):
    env = dict(os.environ)
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env.pop("NPU_DEVICE_LIMIT", None)
    env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    if proc.returncode != 0:
        if "ModuleNotFoundError" in proc.stderr:
            pytest.skip(f"probe environment incomplete: {proc.stderr[-500:]}")
        raise AssertionError(proc.stderr[-3000:])
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    return json.loads(lines[-1])


def _require_no_device(out):
    if out["has_npu"]:
        pytest.skip("torch.npu is loaded despite TORCH_DEVICE_BACKEND_AUTOLOAD=0")


def test_no_device_context_without_limit():
    out = _run({})
    _require_no_device(out)
    # Nothing is capped when NPU_DEVICE_LIMIT is unset, so the compile flags
    # must stay off instead of probing the (absent) device.
    assert "device_limit_error" not in out
    assert out["device_limit"] == [False, 0, 0]
    assert out["device_properties_error"] == "_NoDeviceContextError"


def test_no_device_context_honors_npu_device_limit():
    out = _run({"NPU_DEVICE_LIMIT": "6,12"})
    _require_no_device(out)
    # No hardware to validate against, so the requested limit is used as-is.
    assert "device_limit_error" not in out
    assert out["device_limit"] == [True, 6, 12]
    assert out["device_properties"] == {
        "max_shared_mem": 1,
        "num_aicore": 6,
        "num_vectorcore": 12,
    }
