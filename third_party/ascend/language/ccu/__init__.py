# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
"""Native Ascend A5 IO-Die CCU operators and coherent-L2 Triton mailbox for Triton-Ascend.

Exposed as ``triton.language.extra.ccu`` (and ``triton.language.extra.cann.ccu``),
as well as ``torch.ops.triton_ccu.*`` for ``torch.compile`` integration.

All runtime/framework imports (``torch``, ``torch_npu``) are deferred via PEP 562
lazy module attributes so ``import triton`` and ``triton.runtime.cache.triton_key()``
never eagerly load device frameworks.
"""

import sys

_SUBMODULE_EXPORTS = {
    "is_ccu_available": "._ext",
    "load_ccu_ext": "._ext",
    "ccu_all_gather_into_tensor": ".collectives",
    "ccu_all_reduce": ".collectives",
    "ccu_all_to_all_reduce": ".collectives",
    "ccu_all_to_all_single": ".collectives",
    "ccu_all_to_all_v_gm": ".collectives",
    "ccu_reduce_scatter_tensor": ".collectives",
    "CcuContext": ".context",
    "CcuWork": ".context",
    "CcuPipelinedMailbox": ".mailbox",
    "MAX_CCU_WRITE_BYTES": ".mailbox",
    "READY_ERROR_SENTINEL": ".mailbox",
    "READY_STRIDE": ".mailbox",
    "ccu_publish_ready_value": ".mailbox",
    "ccu_publish_slice_desc": ".mailbox",
    "ccu_wait_slot_ready": ".mailbox",
    "ccu_wakeup_stage": ".mailbox",
    "commit": ".mailbox",
    "compute_ready_base_word": ".mailbox",
    "plan_chunk_bytes": ".mailbox",
    "plan_chunk_rows": ".mailbox",
    "put": ".mailbox",
    "putmem_nbi": ".mailbox",
    "all_gather": ".ops",
    "all_reduce": ".ops",
    "all_to_all": ".ops",
    "all_to_all_reduce": ".ops",
    "all_to_all_v_gm": ".ops",
    "allgather_matmul": ".ops",
    "ccu_chunked_allgather_matmul": ".ops",
    "ccu_chunked_matmul_reduce_scatter": ".ops",
    "ccu_dual_stream_overlap": ".ops",
    "ccu_moe_shared_expert_overlap": ".ops",
    "dual_stream_overlap": ".ops",
    "matmul_reduce_scatter": ".ops",
    "moe_shared_expert_overlap": ".ops",
    "reduce_scatter": ".ops",
    "register_torch_ops": ".ops",
    "CCU_COND_EQ": ".program",
    "CCU_COND_NE": ".program",
    "CCU_DTYPE_BF16": ".program",
    "CCU_DTYPE_FP16": ".program",
    "CCU_DTYPE_FP32": ".program",
    "CCU_DTYPE_INT32": ".program",
    "CCU_NOTIFY_DONE": ".program",
    "CCU_NOTIFY_P2P_READY": ".program",
    "CCU_NOTIFY_REDUCE_READY": ".program",
    "CCU_REDUCE_MAX": ".program",
    "CCU_REDUCE_MIN": ".program",
    "CCU_REDUCE_PROD": ".program",
    "CCU_REDUCE_SUM": ".program",
    "TORCH_TO_CCU_DTYPE": ".program",
    "CcuProgramBuilder": ".program",
    "register_ccu_program": ".program",
}

__all__ = sorted(_SUBMODULE_EXPORTS.keys())

_TORCH_OPS_REGISTERED = False


def _maybe_register_torch_ops() -> None:
    global _TORCH_OPS_REGISTERED
    if not _TORCH_OPS_REGISTERED and "torch" in sys.modules:
        import importlib

        _TORCH_OPS_REGISTERED = True
        importlib.import_module(".ops", __name__)


def __getattr__(name: str):
    submod_name = _SUBMODULE_EXPORTS.get(name)
    if submod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    _maybe_register_torch_ops()
    submod = importlib.import_module(submod_name, __name__)
    val = getattr(submod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
