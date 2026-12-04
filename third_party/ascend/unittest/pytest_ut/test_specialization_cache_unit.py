"""Device-independent unit tests for Ascend specialization cache keys.

These tests exercise binder/native-specializer policy without CANN or an NPU.
The NPU integration suite separately verifies compilation counts and outputs.
"""

import inspect

import pytest
import torch
from triton.backends.ascend.compiler import AscendBackend, NPUOptions
from triton.backends.compiler import GPUTarget
from triton.runtime.jit import KernelParam, compute_cache_key, create_function_from_signature

pytestmark = pytest.mark.backend("native")


class PointerArg:
    dtype = torch.float32

    def __init__(self, address):
        self.address = address

    def data_ptr(self):
        return self.address


class CountingAscendBackend(AscendBackend):

    def __init__(self):
        super().__init__(GPUTarget("npu", "Ascend910B", 32))
        self.alignment_specialization_calls = 0

    def use_alignment_specialization(self, options):
        self.alignment_specialization_calls += 1
        return super().use_alignment_specialization(options)


def make_binder(backend=None, do_not_specialize_on_alignment=False):

    def kernel(value, pointer):
        pass

    signature = inspect.signature(kernel)
    params = [
        KernelParam(i, param, False, do_not_specialize_on_alignment)
        for i, param in enumerate(signature.parameters.values())
    ]
    if backend is None:
        backend = AscendBackend(GPUTarget("npu", "Ascend910B", 32))
    return create_function_from_signature(signature, params, backend)


def bind_and_key(binder, cache, value, address, options):
    _, specialization, raw_options = binder(value, PointerArg(address), **options)
    return specialization, compute_cache_key(cache, specialization, raw_options)


SIMD_OPTIONS = [
    pytest.param({"compile_mode": "simd"}, id="simd"),
    pytest.param({"compile_mode": "unstructured_in_simt"}, id="unstructured-in-simt"),
    pytest.param({"force_simt_template": True}, id="force-simt-template"),
    pytest.param({}, id="default-simd-simt-template"),
]

SIMT_OPTIONS = [
    pytest.param({"compile_mode": "simt_only"}, id="simt-only"),
    pytest.param({"compile_mode": "simd_simt"}, id="simd-simt"),
    pytest.param({"force_simt_only": True}, id="force-simt-only"),
    pytest.param({"compile_mode": "simd", "force_simt_only": True}, id="force-simt-overrides-mode"),
]


def test_binder_uses_default_compile_mode_for_alignment(monkeypatch):
    monkeypatch.setattr(NPUOptions, "compile_mode", "simt_only")
    binder = make_binder()

    _, implicit, _ = binder(16, PointerArg(0x1000))
    _, explicit, _ = binder(16, PointerArg(0x1000), compile_mode="simt_only")
    _, simd, _ = binder(16, PointerArg(0x1000), compile_mode="simd")

    assert implicit == explicit == [("i32", "D"), ("*fp32", "D")]
    assert simd == [("i32", ""), ("*fp32", "")]


def test_alignment_policy_is_evaluated_once_per_binder_call():
    backend = CountingAscendBackend()
    binder = make_binder(backend)

    binder(16, PointerArg(0x1000), compile_mode="simd")
    assert backend.alignment_specialization_calls == 1

    binder(17, PointerArg(0x1004), compile_mode="simt_only")
    assert backend.alignment_specialization_calls == 2


def test_alignment_policy_is_not_evaluated_when_unused():
    backend = CountingAscendBackend()
    binder = make_binder(backend, do_not_specialize_on_alignment=True)

    binder(16, PointerArg(0x1000), compile_mode="simd")

    assert backend.alignment_specialization_calls == 0


def test_alignment_policy_is_not_evaluated_for_non_specialized_annotation():

    def kernel(value):
        pass

    kernel.__annotations__["value"] = "fp32"
    signature = inspect.signature(kernel)
    params = [KernelParam(0, next(iter(signature.parameters.values())), False, False)]
    backend = CountingAscendBackend()
    binder = create_function_from_signature(signature, params, backend)

    _, specialization, _ = binder(1.25, compile_mode="simd")

    assert specialization == [("fp32", None)]
    assert backend.alignment_specialization_calls == 0


def test_alignment_policy_is_not_evaluated_when_value_specialization_is_disabled():

    def kernel(value):
        pass

    signature = inspect.signature(kernel)
    params = [KernelParam(0, next(iter(signature.parameters.values())), True, False)]
    backend = CountingAscendBackend()
    binder = create_function_from_signature(signature, params, backend)

    _, specialization, _ = binder(16, compile_mode="simd")

    assert specialization == [("i32", None)]
    assert backend.alignment_specialization_calls == 0


@pytest.mark.parametrize("options", SIMD_OPTIONS)
@pytest.mark.parametrize("values", [(16, 17), (17, 16)], ids=["aligned-first", "unaligned-first"])
def test_simd_integer_alignment_reuses_cache_key(options, values):
    binder = make_binder()
    cache = {}
    first, first_key = bind_and_key(binder, cache, values[0], 0x1004, options)
    second, second_key = bind_and_key(binder, cache, values[1], 0x1004, options)

    assert first_key == second_key
    assert first[0][1] == second[0][1] == ""


@pytest.mark.parametrize("options", [
    pytest.param({"compile_mode": "simd"}, id="simd"),
    pytest.param({"compile_mode": "simd_simt_template"}, id="simd-simt-template"),
])
@pytest.mark.parametrize(
    "values, expected_type",
    [
        pytest.param((-16, -15), "i32", id="negative-i32"),
        pytest.param((1 << 32, (1 << 32) + 1), "i64", id="i64"),
        pytest.param((1 << 63, (1 << 63) + 1), "u64", id="u64"),
    ],
)
def test_simd_integer_alignment_reuses_cache_key_across_integer_types(options, values, expected_type):
    binder = make_binder()
    cache = {}
    first, first_key = bind_and_key(binder, cache, values[0], 0x1004, options)
    second, second_key = bind_and_key(binder, cache, values[1], 0x1004, options)

    assert first_key == second_key
    assert first[0] == second[0] == (expected_type, "")


@pytest.mark.parametrize("options", SIMD_OPTIONS)
@pytest.mark.parametrize("addresses", [(0x1000, 0x1004), (0x1004, 0x1000)], ids=["aligned-first", "unaligned-first"])
def test_simd_pointer_alignment_reuses_cache_key(options, addresses):
    binder = make_binder()
    cache = {}
    first, first_key = bind_and_key(binder, cache, 17, addresses[0], options)
    second, second_key = bind_and_key(binder, cache, 17, addresses[1], options)

    assert first_key == second_key
    assert first[1][1] == second[1][1] == ""


@pytest.mark.parametrize("options", SIMT_OPTIONS)
@pytest.mark.parametrize("values", [(16, 17), (17, 16)], ids=["aligned-first", "unaligned-first"])
def test_simt_integer_alignment_keeps_distinct_cache_keys(options, values):
    binder = make_binder()
    cache = {}
    first, first_key = bind_and_key(binder, cache, values[0], 0x1004, options)
    second, second_key = bind_and_key(binder, cache, values[1], 0x1004, options)

    assert first_key != second_key
    assert {first[0][1], second[0][1]} == {"", "D"}


@pytest.mark.parametrize("options", SIMT_OPTIONS)
@pytest.mark.parametrize("addresses", [(0x1000, 0x1004), (0x1004, 0x1000)], ids=["aligned-first", "unaligned-first"])
def test_simt_pointer_alignment_keeps_distinct_cache_keys(options, addresses):
    binder = make_binder()
    cache = {}
    first, first_key = bind_and_key(binder, cache, 17, addresses[0], options)
    second, second_key = bind_and_key(binder, cache, 17, addresses[1], options)

    assert first_key != second_key
    assert {first[1][1], second[1][1]} == {"", "D"}


@pytest.mark.parametrize("options", SIMD_OPTIONS + SIMT_OPTIONS)
@pytest.mark.parametrize("values", [(1, 2), (2, 1)], ids=["one-first", "one-second"])
def test_integer_one_keeps_distinct_cache_key(options, values):
    binder = make_binder()
    cache = {}
    first, first_key = bind_and_key(binder, cache, values[0], 0x1004, options)
    second, second_key = bind_and_key(binder, cache, values[1], 0x1004, options)

    assert first_key != second_key
    assert {first[0][0], second[0][0]} == {"constexpr", "i32"}


@pytest.mark.parametrize("options", SIMD_OPTIONS + SIMT_OPTIONS)
def test_annotated_integer_one_keeps_constexpr_specialization(options):

    def kernel(value):
        pass

    annotation = "i32"
    kernel.__annotations__["value"] = annotation
    signature = inspect.signature(kernel)
    params = [KernelParam(0, next(iter(signature.parameters.values())), False, False)]
    backend = AscendBackend(GPUTarget("npu", "Ascend910B", 32))
    binder = create_function_from_signature(signature, params, backend)
    cache = {}

    _, one_specialization, one_options = binder(1, **options)
    _, two_specialization, two_options = binder(2, **options)

    assert one_specialization == [("constexpr", 1)]
    assert two_specialization == [(annotation, "")]
    assert compute_cache_key(cache, one_specialization,
                             one_options) != compute_cache_key(cache, two_specialization, two_options)


@pytest.mark.parametrize("options", [SIMD_OPTIONS[0], *SIMT_OPTIONS])
@pytest.mark.parametrize("values", [(1, 2), (16, 17)], ids=["value-specialization", "alignment-specialization"])
def test_annotated_integer_do_not_specialize_keeps_legacy_cache_key(options, values):

    def kernel(value):
        pass

    kernel.__annotations__["value"] = "i32"
    signature = inspect.signature(kernel)
    params = [KernelParam(0, next(iter(signature.parameters.values())), True, False)]
    backend = AscendBackend(GPUTarget("npu", "Ascend910B", 32))
    binder = create_function_from_signature(signature, params, backend)
    cache = {}

    _, first_specialization, first_options = binder(values[0], **options)
    first_key = compute_cache_key(cache, first_specialization, first_options)
    _, second_specialization, second_options = binder(values[1], **options)
    second_key = compute_cache_key(cache, second_specialization, second_options)

    assert first_specialization == second_specialization == [("i32", None)]
    # simd_simt cannot keep this legacy key.  AscendBackend.get_runtime_compile_options
    # records every non-constexpr integer scalar for the native route model, because
    # the chosen SIMD/SIMT route is materialized into the binary and a later launch
    # with another value must not reuse it.  The launch value is therefore part of
    # the key even for a do_not_specialize parameter, while the pure modes still
    # collapse to a single value-independent key.
    if first_options.get("auto_simt_runtime_scalar_values"):
        assert first_options["auto_simt_runtime_scalar_values"] == ((0, values[0]), )
        assert second_options["auto_simt_runtime_scalar_values"] == ((0, values[1]), )
        assert first_key != second_key
    else:
        assert first_key == second_key
