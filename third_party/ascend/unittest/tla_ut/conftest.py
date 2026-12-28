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
"""pytest glue for tla_ut: map TLA_TEST_STAGE onto skips, provide fixtures."""
import os
from pathlib import Path
import sys

import pytest

TLA_TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TLA_TEST_DIR))

from blacklist import BLACKLIST, SKIP_NODES
from utils.tla_test_utils import get_stages, npu_available


@pytest.fixture(scope="session", autouse=True)
def assign_npu(request):
    """One NPU per xdist worker; no-op when no device (ir-only mode)."""
    if not npu_available():
        return
    import torch

    worker_id = request.getfixturevalue("worker_id") if request.config.pluginmanager.hasplugin("xdist") else "master"
    npu_id = 0 if worker_id == "master" else int(worker_id[2:]) % torch.npu.device_count()
    torch.npu.set_device(npu_id)


@pytest.fixture()
def output_dir():
    """Hook for test_ir(output_dir=...); None = script parity (no IR dump)."""
    return None


@pytest.hookimpl(wrapper=True)
def pytest_collect_file(file_path, parent):
    """Extend normal collection to op-named files without collecting modules twice."""
    collectors = yield
    if file_path.relative_to(TLA_TEST_DIR).as_posix() in BLACKLIST:
        return []
    # Composite kernels load device code lazily; only collect their test modules.
    if TLA_TEST_DIR / "kernels" in file_path.parents and not file_path.name.startswith("test_"):
        return []
    if file_path.suffix == ".py" and file_path.name not in ("blacklist.py", "conftest.py"):
        if not any(isinstance(collector, pytest.Module) for collector in collectors):
            collectors.append(pytest.Module.from_parent(parent, path=file_path))
    return collectors


def pytest_collection_modifyitems(config, items):
    _, do_compile, do_run = get_stages()
    stage = os.environ.get("TLA_TEST_STAGE", "all")
    enabled = {"test_compile": do_compile, "test_run": do_run}
    # Known-failure skips only apply to compile/run stages so ir-stage coverage
    # of those cases is preserved.
    apply_node_skips = do_compile or do_run
    for item in items:
        # Parametrized item.name includes [case]; stage selection uses the function name.
        if not enabled.get(getattr(item, "originalname", item.name), True):
            item.add_marker(pytest.mark.skip(reason=f"{item.name} skipped (TLA_TEST_STAGE={stage})"))
            continue
        if apply_node_skips:
            rel = item.path.relative_to(TLA_TEST_DIR).as_posix()
            skipped = SKIP_NODES.get(rel)
            if skipped and (item.name in skipped or getattr(item, "originalname", "") in skipped):
                item.add_marker(pytest.mark.skip(reason=f"{rel}::{item.name} skipped (known run-stage failure)"))
