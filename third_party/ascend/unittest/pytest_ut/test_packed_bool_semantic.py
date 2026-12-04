# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import inspect
from unittest.mock import Mock

import pytest
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton._C.libtriton import ir
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def packed_bool_load(Packed, Output, K: tl.constexpr, BN: tl.constexpr, BLOCK: tl.constexpr):
    bits = Packed.to(tl.pointer_type(tl.int1))
    al.compile_hint(bits, "packed_bool")
    cols = tl.arange(0, BN)[None, :]
    rows = tl.arange(0, 4)[:, None]
    if BLOCK:
        ptr = tl.make_block_ptr(bits, (4, K), (tl.cdiv(K, 8) * 8, 1), (0, 0), (4, BN), (1, 0))
        keep = tl.load(ptr, boundary_check=(0, 1), padding_option="zero")
    else:
        ptr = bits + rows * (tl.cdiv(K, 8) * 8) + cols
        keep = tl.load(ptr, mask=cols < K, other=False)
    tl.store(Output + rows * BN + cols, keep.to(tl.float32))


@triton.jit
def packed_bool_store(Packed):
    bits = Packed.to(tl.pointer_type(tl.int1))
    al.compile_hint(bits, "packed_bool")
    tl.store(bits + tl.arange(0, 128), tl.arange(0, 128) < 73)


def make_ttir(function, signature, constants=None, arch="Ascend950PR_9589"):
    target = GPUTarget("npu", arch, 0)
    backend = AscendBackend(target)
    options = backend.parse_options({"compile_mode": "simd"})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(function, signature, constants)
    module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
                            context)
    return str(module)


@pytest.mark.parametrize("block_n", [64, 128, 256, 512])
@pytest.mark.parametrize("block_pointer", [False, True])
@pytest.mark.parametrize("tail", [False, True])
def test_packed_bool_native_load_type(block_n, block_pointer, tail):
    k = block_n - 10 if tail else block_n
    text = make_ttir(packed_bool_load, {"Packed": "*u8", "Output": "*fp32"},
                     {"K": k, "BN": block_n, "BLOCK": block_pointer})
    assert "packed_bool" in text
    assert "tt.load" in text
    assert f"tensor<4x{block_n}xi1>" in text
    assert "ascend.load_packed_mask" not in text
    assert "hfusion.packed_mask_view" not in text


@pytest.mark.parametrize("arch", ["Ascend910B1", "Ascend910_9391", "Ascend960", "Ascend910_9691"])
def test_packed_bool_rejects_non_950_targets(arch):
    with pytest.raises(triton.CompilationError) as error:
        make_ttir(packed_bool_store, {"Packed": "*u8"}, arch=arch)
    assert "packed_bool requires an Ascend 950 (A5) SIMD target" in str(error.value.__cause__)
    assert arch in str(error.value.__cause__)


def test_packed_bool_legacy_950_target_name():
    assert "packed_bool" in make_ttir(packed_bool_store, {"Packed": "*u8"}, arch="Ascend910_9589")


def test_packed_bool_hint_is_an_ascend_extension():
    assert callable(al.compile_hint)
    assert not hasattr(tl, "compile_hint")


@pytest.mark.parametrize("hint_val", [None, False, True, 0, 7, tl.constexpr("ignored"), [1, 2]])
def test_packed_bool_ignores_hint_value(hint_val):
    semantic = Mock()
    builder = semantic.builder
    builder.options.arch = "Ascend950PR_9589"
    builder.is_simt_mode.return_value = False
    bits = tl.tensor(object(), tl.pointer_type(tl.int1))

    al.compile_hint(bits, "packed_bool", hint_val, _semantic=semantic)

    builder.get_unit_attr.assert_called_once_with()
    unit = builder.get_unit_attr.return_value
    builder.create_annotation_mark.assert_called_once_with(bits.handle, "packed_bool", unit)


def test_packed_bool_keeps_load_signature():
    assert "compile_hint" not in inspect.signature(tl.load).parameters


def test_packed_bool_native_store_type():
    text = make_ttir(packed_bool_store, {"Packed": "*u8"})
    store = next(line for line in text.splitlines() if "tt.store " in line)
    assert "packed_bool" in store
    assert "tensor<128x!tt.ptr<i1>>" in store
    # cmpi returns i1 implicitly; its custom syntax prints the input type.
    assert "arith.cmpi" in text
    assert "ascend.store_packed_mask" not in text
    assert "hfusion.packed_mask_view" not in text


def test_packed_bool_keeps_store_signature():
    assert "compile_hint" not in inspect.signature(tl.store).parameters


@triton.jit
def ordinary_bool_store(Output):
    cols = tl.arange(0, 128)
    result = cols < 73
    tl.store(Output + cols, result)


@pytest.mark.parametrize("arch", ["Ascend910B1", "Ascend950PR_9589"])
def test_ordinary_bool_store_keeps_byte_storage(arch):
    text = make_ttir(ordinary_bool_store, {"Output": "*i1"}, arch=arch)
    store = next(line for line in text.splitlines() if "tt.store " in line)
    assert "tensor<128x!tt.ptr<i8>>" in store
    assert "tensor<128xi8>" in text
    # Match operations, not the source filename in location metadata.
    assert "packed_bool" not in store
    assert "annotation.mark" not in text
