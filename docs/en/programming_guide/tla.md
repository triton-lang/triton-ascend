# TLA programming guide

TLA (Triton Language for Ascend) is the Triton Ascend programming interface for direct control of Ascend NPU execution. A kernel can select Vector and Cube scopes, allocate on-chip buffers, schedule transfers, and express dependencies between cores. Use TLA for operators that need control over on-chip layouts, SIMD registers, or Vector/Cube data handoffs. This guide uses Ascend 950 (RegBase) for its hardware examples.

For details on the APIs in this guide, see the {doc}`../python-api/tla`.

```python
import triton.language as tl
from triton.language.extra import tla
```

Define kernels with `@tla.jit` and launch them on the host with `kernel[grid](...)`. TLA reuses Triton scalar types and exposes `tla.constexpr`, `tla.program_id`, and loop iterators. TLA kernels describe data placement with explicit buffers and transfers, and express lane-wise work through SIMD register operations.

## Values and execution scopes

| Value or scope | Purpose |
| --- | --- |
| `tla.buffer` | A memory view with an element dtype, address space, shape, element strides, and offset. `tla.view` wraps a GM pointer, and `tla.alloc` allocates UB, L1, or L0C buffers. `subview` and `reshape` share the source storage. |
| `tla.vector` | A one-dimensional SIMD register value with an element dtype and lane count. `vlds` loads from a UB address and `vsts` writes to UB. An ordinary 2048-bit register holds 64 float32 elements. |
| `with tla.scope.vector():` | Marks a Vector core (AIV) region for GM↔UB transfers, scalar control flow, and nested SIMD regions. |
| `with tla.scope.simd():` | Marks an AIV SIMD vector function (VF). Pass `buf[i, ...]` as the UB address for `vlds` and `vsts`. Use the register values with operations such as `vadd`. |
| `with tla.scope.cube():` | Marks a Cube core (AIC) region for GM→L1 transfers, matrix multiply-accumulate, and Fixpipe writes. |

## Data flow and synchronization

GM is device global memory. UB (Unified Buffer) is on-chip storage used by the Vector core. L1 holds Cube input tiles and L0C holds the matrix multiply-accumulate result.

```text
Vector  GM → UB → SIMD registers → UB → GM
Cube    GM (ND) → L1 (NZ) → matrix multiply-accumulate → L0C (NZ)
                                                           ↓ Fixpipe
                                          selected AIV UB → SIMD or GM
```

ND is the ordinary two-dimensional matrix layout. NZ is a tiled physical layout. `load_gm_to_l1` converts ND to NZ, and `copy_l0c_to_ub` with `NZ2ND` converts the accumulator to row-major output. For a Vector-to-Cube handoff, `copy_ub_to_l1` requires compatible layouts on both ends.

Scopes select core types. For a cross-core handoff, signal `block_set_flag` on the producer pipeline that completes the transfer and match it with `block_wait_flag` before the consumer accesses the buffer. When Fixpipe writes to a single AIV, use `sub_block_id` in the Vector scope to select the sub-block that owns the data. {doc}`../python-api/tla/cube`

## Example: tiled vector addition

Each program instance adds 64 contiguous float32 elements. Sixteen instances cover the 1024-element inputs. Each tile fills one SIMD register and occupies 256 bytes per UB buffer.

```python
import torch
import torch_npu
import triton.language as tl
from triton.language.extra import tla


@tla.jit
def add_kernel(left_ptr, right_ptr, output_ptr, BLOCK_SIZE: tla.constexpr):
    block_offset = tla.program_id(0) * BLOCK_SIZE
    with tla.scope.vector():
        left_ub = tla.alloc((BLOCK_SIZE,), tl.float32)
        right_ub = tla.alloc((BLOCK_SIZE,), tl.float32)
        sum_ub = tla.alloc((BLOCK_SIZE,), tl.float32)
        tla.load_gm_to_ub(tla.view(left_ptr, (BLOCK_SIZE,), offsets=(block_offset,)), left_ub)
        tla.load_gm_to_ub(tla.view(right_ptr, (BLOCK_SIZE,), offsets=(block_offset,)), right_ub)
        with tla.scope.simd():
            left_values = tla.simd.vlds(left_ub[0])
            right_values = tla.simd.vlds(right_ub[0])
            sum_values = tla.simd.vadd(left_values, right_values)
            tla.simd.vsts(sum_ub[0], sum_values)
        tla.store_ub_to_gm(sum_ub, tla.view(output_ptr, (BLOCK_SIZE,), offsets=(block_offset,)))


left_input = torch.randn(1024, dtype=torch.float32, device="npu")
right_input = torch.randn_like(left_input)
output = torch.empty_like(left_input)
add_kernel[(16,)](left_input, right_input, output, BLOCK_SIZE=64)
torch.testing.assert_close(output, left_input + right_input)
```

See the {doc}`../python-api/tla` for shapes, dtypes, alignment, predication, and synchronization settings.
