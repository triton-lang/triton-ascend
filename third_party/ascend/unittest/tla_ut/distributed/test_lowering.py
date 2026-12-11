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

import importlib.util
from pathlib import Path

import pytest

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.language.extra import tla
from triton.language.extra.tla.compiler import ast_to_ttir
from triton.language.extra.tla.jit import TLASTSource
from utils.tla_test_utils import Options, check_kernel_binary, lower_offline, make_context

_ARCH = "Ascend950PR_9579"
_SIGNATURE = {"base": "*i32", "offset": "i32", "round_index": "i32", "peer": "i32"}

distributed = pytest.importorskip("triton._C.libtriton.distributed")
package = importlib.util.find_spec("triton_dist")
if package is None:
    pytest.skip("requires the Triton-distributed frontend", allow_module_level=True)

# Load the builtins directly so offline tests can run without device discovery.
spec = importlib.util.spec_from_file_location("distributed_ops",
                                              Path(package.origin).parent / "language/distributed_ops.py")
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)


@tla.jit
def mixed_wait(base, offset, round_index, peer):
    with tla.scope.cube():
        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, 0)

    with tla.scope.vector():
        tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, 0)
        addr = base + offset
        chain = tl.full((), 0, tl.int32)
        for _ in range(tl.load(addr)):
            token = dl.wait(addr, 1, "sys", "acquire", waitValue=round_index)
            chain = dl.consume_token(chain, token)
        dl.notify(addr, peer, chain, comm_scope="intra_node")


def test_ir():
    context = make_context()
    distributed.ir.load_dialects(context)
    options = Options()
    options.arch = _ARCH
    options.backend_name = "cann"
    module = lower_offline(ast_to_ttir(mixed_wait, _SIGNATURE, {}, context, options), context)

    ops = []
    module.walk(ops.append)
    wait = next(op for op in ops if op.get_str_attr("symbol") == "aclshmem_wait_int32")
    definitions = {op.get_result(0).id(): op for op in ops if op.get_num_results() == 1}
    address = definitions[wait.get_operand(0).id()]
    index = definitions[address.get_operand(1).id()]
    entry = next(op for op in ops if op.get_name() == "func.return").get_block()
    # The adapter inserts two ABI arguments before base and offset.
    assert address.get_operand(0).id() == entry.arg(2).id()
    assert index.get_operand(0).id() == entry.arg(3).id()


def test_compile(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    source = TLASTSource(mixed_wait, _SIGNATURE, {})
    target = GPUTarget("npu", _ARCH, 32)
    options = {
        "enable_auto_bind_sub_block": False,
        "block_compile_context": (_ARCH, 24, (False, 24, 48), None),
    }
    check_kernel_binary(triton.compile(source, target=target, options=options))
