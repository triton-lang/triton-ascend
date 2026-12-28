"""Offline lowering and sparse prefill accuracy on Ascend 950."""
from pathlib import Path

import pytest

from kernels.utils import load_kernel
from utils.tla_test_utils import Options, compile_offline, lower_offline


class A5Options(Options):
    arch = "Ascend950PR_9589"


@pytest.fixture(scope="module")
def kernel():
    return load_kernel(Path(__file__).with_name("ascendc_prefill.py"))


@pytest.mark.parametrize("heads,topk,sink", [(64, 192, True), (128, 640, False)])
def test_ir(kernel, heads, topk, sink, output_dir):
    signature = dict(Q="*bf16", KV="*bf16", IDS="*i32", SINK="*fp32" if sink else "*bf16", OUT="*bf16", MAX="*fp32",
                     LSE="*fp32")
    constants = dict(SQ=4, H=heads, SKV=1024, TOPK=topk, QS=heads * 512, QH=512, IS=topk, SCALE=512**-0.5, CORES=2,
                     HAS_SINK=sink, GATHER_UNROLL=16, USE_UNIT_FLAG=False, USE_PAIRED_PACK=True,
                     USE_REORDER_GATHER=True, DOUBLE_QK_L0C=False, USE_MMAD_DIR=False, USE_PER_FRAG_O=False,
                     Q_L2_HINT=-1)
    module, ctx = compile_offline(kernel.flashmla_ascendc_prefill, signature, constants, output_dir, A5Options())
    if topk == 192:
        assert "memref<256xi32," in str(module)
    text = str(lower_offline(module, ctx, output_dir))
    assert "ave.hir.vload <DINTLV_B32>" in text
    assert "memref_ext.load volatile" in text and "memref_ext.store volatile" in text


@pytest.mark.parametrize("heads,topk,with_sink", [(64, 192, True), (128, 640, False)])
def test_run(npu_runtime, kernel, heads, topk, with_sink):
    import torch
    gen = torch.Generator().manual_seed(17)
    q = torch.randn(4, heads, 512, generator=gen, dtype=torch.bfloat16)
    kv = torch.randn(1024, 1, 512, generator=gen, dtype=torch.bfloat16)
    indices = torch.randint(1024, (4, 1, topk), generator=gen, dtype=torch.int32)
    sink = torch.randn(heads, generator=gen) if with_sink else None
    scale = 512**-0.5
    selected = kv[indices[:, 0].long(), 0].float()
    logits = (q.float() @ selected.transpose(1, 2)) * scale
    lse = logits.logsumexp(-1)
    normalizer = torch.logaddexp(lse, sink) if with_sink else lse
    expected = (logits - normalizer.unsqueeze(-1)).exp() @ selected
    out, maximum, actual_lse = kernel.forward(q.npu(), kv.npu(), indices.npu(), scale,
                                              sink.npu() if with_sink else None)
    torch.testing.assert_close(maximum.cpu(), logits.amax(-1), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(actual_lse.cpu(), lse, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out.cpu().float(), expected, rtol=0.025, atol=0.004)
