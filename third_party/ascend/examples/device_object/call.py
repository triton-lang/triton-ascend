"""Call a separately compiled vector_add device library."""

import argparse
from pathlib import Path

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def caller(X, Y, Z, N, OP: tl.constexpr):
    al.custom(OP, X.to(tl.uint64), Y.to(tl.uint64), Z.to(tl.uint64), tl.cast(N, tl.int32),
              tl.program_id(0).to(tl.int32))
    # The caller owns completion before the next program reuses callee scratch.
    tl.debug_barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--symbol", default="vector_add")
    parser.add_argument("--vf-mode", choices=("simd", "simt", "mix"), default="simd")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--compile-only", type=Path, metavar="CALLER.npubin",
                        help="Link the caller kernel with the helper and save the binary without launching it")
    parser.add_argument("--target", default="Ascend950PR_9579")
    args = parser.parse_args()
    library = args.library.resolve()

    @al.register_custom_op
    class VectorAdd:
        name = "add_tile"
        core = al.CORE.VECTOR
        pipe = al.PIPE.PIPE_ALL
        mode = al.MODE[args.vf_mode.upper()]
        symbol = args.symbol
        object_file = library
        auto_bind_sub_block = False

    if args.compile_only:
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        source = ASTSource(caller, {"X": "*fp32", "Y": "*fp32", "Z": "*fp32", "N": "i32", "OP": "constexpr"},
                           {"OP": VectorAdd.name})
        kernel = triton.compile(source, target=GPUTarget("npu", args.target, 0), options={"num_stages": 1})
        args.compile_only.write_bytes(kernel.asm["npubin"])
        return

    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    for n in (1, 255, 256, 257, 513, 65537):
        x, y = torch.randn(n, device="npu"), torch.randn(n, device="npu")
        z = torch.empty_like(x)
        kernel = caller[(triton.cdiv(n, 256), )](x, y, z, n, VectorAdd.name)
        torch.testing.assert_close(z.cpu(), (x + y).cpu(), rtol=0, atol=0)
        assert "device_object" in kernel.asm["ttadapter"]
        print(f"PASS: n={n}", flush=True)


if __name__ == "__main__":
    main()
