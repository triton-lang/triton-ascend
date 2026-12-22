import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def linearized_grouped_gather_kernel(
    src_ptr,
    idx_ptr,
    out_ptr,
    K: tl.constexpr,
    G: tl.constexpr,
    BQ: tl.constexpr,
):
    row = tl.arange(0, BQ * G)
    head = row % G
    query = row // G
    selected = tl.load(idx_ptr + query)
    cols = tl.arange(0, K)
    values = tl.load(
        src_ptr + selected[:, None] * (G * K) + head[:, None] * K + cols[None, :]
    )
    tl.store(out_ptr + row[:, None] * K + cols[None, :], values)


def test_linearized_grouped_gather_hits_buffer_opt():
    """Verify the linearized gather and grouped row copy optimizations on a real kernel."""
    bq, g, k = 2, 4, 16
    src_cpu = torch.arange(bq * g * k, dtype=torch.float16).reshape(bq, g, k)
    idx_cpu = torch.tensor([1, 0], dtype=torch.int32)
    expected = src_cpu[idx_cpu.long()].reshape(bq * g, k)

    src = src_cpu.npu()
    idx = idx_cpu.npu()
    out = torch.empty((bq * g, k), dtype=src_cpu.dtype, device="npu")

    compiled = linearized_grouped_gather_kernel.warmup(
        src,
        idx,
        out,
        grid=(1, ),
        K=k,
        G=g,
        BQ=bq,
        compile_mode="simd",
    )
    linearized_grouped_gather_kernel[(1, )](
        src,
        idx,
        out,
        K=k,
        G=g,
        BQ=bq,
        compile_mode="simd",
    )
    torch.npu.synchronize()

    assert torch.equal(out.cpu(), expected)

    ttadapter = compiled.asm["ttadapter"]
    assert "linalg.broadcast" not in ttadapter
    assert "tensor.reshape" not in ttadapter
    assert "arith.minsi" in ttadapter
    assert "arith.remsi" not in ttadapter
    assert f"memref<?x{k}x" in ttadapter
