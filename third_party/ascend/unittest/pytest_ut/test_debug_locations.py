import pytest
import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, make_backend

pytestmark = pytest.mark.backend("native")


@triton.jit
def overflow_location_kernel(out, index, stride):
    block_start = index * stride
    tl.store(out, block_start)


def test_overflow_check_does_not_inherit_assignment_name(monkeypatch):
    pytest.importorskip("triton.backends.ascend.compiler")
    monkeypatch.setenv("TRITON_DISABLE_LINE_INFO", "0")
    target = GPUTarget("npu", "Ascend950", 0)
    backend = make_backend(target)
    options = backend.parse_options({"compile_mode": "simt_only", "debug": True, "sanitize_overflow": True})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(overflow_location_kernel, {"out": "*i32", "index": "i32", "stride": "i32"})
    module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
                            context)

    multiply_locations = {}
    assertion_locations = []

    def collect(op):
        if op.get_name() == "arith.muli":
            value = op.get_result(0)
            multiply_locations[str(value.get_type())] = value.get_loc()
        if op.get_name() == "tt.assert":
            assertion_locations.append(str(op.get_operand(0).get_loc()))

    module.walk(collect)
    assert '"block_start"' in str(multiply_locations["i32"])
    assert '"block_start"' not in str(multiply_locations["i64"])
    source_location = multiply_locations["i64"]
    named_location = ir.builder(context).create_name_loc("block_start", source_location)
    assert str(multiply_locations["i32"]) == str(named_location)
    assert assertion_locations == [str(source_location)]
    assert "tt.auto_overflow_assert" in str(module)


@triton.jit
def load_location_kernel(indices, weights, out, index, stride):
    tmp0 = tl.load(indices + index * stride)
    x = tl.load(weights + index, mask=index < stride, other=0.0)
    y = tl.load(weights + index + 1)
    alias = x
    tl.store(out, tmp0.to(tl.float32) + alias + y)


def test_load_assignment_names_only_the_loaded_values(monkeypatch):
    pytest.importorskip("triton.backends.ascend.compiler")
    monkeypatch.setenv("TRITON_DISABLE_LINE_INFO", "0")
    target = GPUTarget("npu", "Ascend950", 0)
    backend = make_backend(target)
    options = backend.parse_options({"compile_mode": "simt_only", "debug": True, "sanitize_overflow": False})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(load_location_kernel,
                       {"indices": "*i64", "weights": "*fp32", "out": "*fp32", "index": "i32", "stride": "i32"})
    module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
                            context)

    assignments = {"tmp0": [], "x": [], "y": [], "alias": []}

    def collect(op):
        if op.get_num_results() == 0:
            return
        value = op.get_result(0)
        loc = str(value.get_loc())
        for name in assignments:
            if loc.startswith(f'loc("{name}"('):
                assignments[name].append((op.get_name(), str(value.get_type())))

    module.walk(collect)
    assert assignments == {
        "tmp0": [("tt.load", "i64")], "x": [("tt.load", "f32")], "y": [("tt.load", "f32")], "alias": []
    }


@triton.jit
def add_with_default(value, extra=None):
    return value if extra is None else value + extra


@triton.jit
def expression_location_kernel(indices, out, index, r2_numel, BLOCK_SIZE: tl.constexpr):
    casted = tl.load(indices + index, mask=index < r2_numel, other=0).to(tl.float32)
    loops_r2 = (r2_numel + BLOCK_SIZE - 1) // BLOCK_SIZE
    alias = casted
    identity = casted.to(tl.float32)
    count = loops_r2 if index < r2_numel else index
    tl.store(out, add_with_default(alias + identity + count.to(tl.float32)))


@pytest.mark.parametrize("sanitize_overflow", [False, True])
def test_assignment_names_only_new_expression_results(monkeypatch, sanitize_overflow):
    pytest.importorskip("triton.backends.ascend.compiler")
    monkeypatch.setenv("TRITON_DISABLE_LINE_INFO", "0")
    target = GPUTarget("npu", "Ascend950", 0)
    backend = make_backend(target)
    options = backend.parse_options(
        {"compile_mode": "simt_only", "debug": True, "sanitize_overflow": sanitize_overflow})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(expression_location_kernel,
                       {"indices": "*i64", "out": "*fp32", "index": "i32", "r2_numel": "i32"}, {"BLOCK_SIZE": 32})
    module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
                            context)

    assignments = {"casted": [], "loops_r2": [], "alias": [], "identity": [], "count": []}

    def collect(op):
        if op.get_num_results() == 0:
            return
        value = op.get_result(0)
        loc = str(value.get_loc())
        for name in assignments:
            if loc.startswith(f'loc("{name}"('):
                assignments[name].append((op.get_name(), str(value.get_type())))

    module.walk(collect)
    assert assignments == {
        "casted": [("arith.sitofp", "f32")],
        "loops_r2": [("arith.divsi", "i32")],
        "alias": [],
        "identity": [],
        "count": [("scf.if", "i32")],
    }
