"""Host validation of state-preserving whole-Program loop launches."""
import ctypes
import importlib.util
from copy import deepcopy
from pathlib import Path
import subprocess

import pytest

path = Path(__file__).resolve().parents[2] / "backend/l1_launch_contract.py"
spec = importlib.util.spec_from_file_location("program_loop_contract", path)
contract_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract_module)


@pytest.fixture(scope="session", autouse=True)
def assign_npu():
    yield


def contract():
    arg = lambda index, ty: {"arg": index, "type": ty}
    return {
        "launch": {
            "distribution": "resident_adjacent", "resident_stride": 28, "ordinary_vector_stride": 56, "paired_domains":
            False, "ancestor_domain": False, "allow_odd_grid": False, "logical_grid": "xyz"
        }, "guard": {
            "kind": "program_loop_tiles", "tile_mode": "partial", "tile": {"rows": 1, "cols": 1024, "element_bits": 32},
            "roles": {
                "inputs": [arg(2, "*fp32"), arg(3, "*fp32")], "output": arg(4, "*fp32"), "input_strides":
                [arg(5, "i32"), arg(6, "i32")]
            }
        }
    }


def test_program_loop_requires_even_resident_pairs(tmp_path):
    c = contract()
    definition, _, _ = contract_module.emit_runtime_guards(c, {},
                                                           {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "i32"}, 28)
    src, shared = tmp_path / "guard.cpp", tmp_path / "guard.so"
    src.write_text('#include <cstdint>\n#include <algorithm>\n' + definition +
                   '\nextern "C" bool valid(int x,int y,int z,int64_t a,int64_t b) {'
                   'return valid_program_loop_tiles(x,y,z,a,b);}\n'
                   'extern "C" int blocks(int gridX,int gridY,int gridZ) { return ' +
                   contract_module.physical_block_count(c) + ';}\n')
    subprocess.run(["c++", "-shared", "-fPIC", str(src), "-o", str(shared)], check=True)
    library = ctypes.CDLL(str(shared))
    valid = library.valid
    valid.argtypes = [ctypes.c_int] * 3 + [ctypes.c_int64] * 2
    valid.restype = ctypes.c_bool

    for grid in ((56, 1, 1), (4, 7, 2), (2, 2, 2), (512, 1, 1), (58, 1, 1)):
        assert valid(*grid, 1024, 1024)
        assert library.blocks(*grid) == min(28, grid[0] * grid[1] * grid[2] // 2)
    for grid in ((1, 1, 1), (3, 1, 1), (57, 1, 1), (1 << 30, 4, 1)):
        assert not valid(*grid, 1024, 1024)
    assert valid(56, 1, 1, 1, 1024)
    assert not valid(56, 1, 1, 0, 1024)
    assert not valid(56, 1, 1, 1024, 1 << 31)


@pytest.mark.parametrize("change", [
    lambda c: c["launch"].update(logical_grid="x"),
    lambda c: c["launch"].update(distribution="resident_pairs"),
    lambda c: c["launch"].update(ordinary_vector_stride=55),
    lambda c: c["launch"].update(allow_odd_grid=True),
    lambda c: c["guard"].update(kind="program_tiles"),
    lambda c: c["guard"]["roles"].update(input_strides=[]),
    lambda c: c["guard"]["roles"]["input_strides"][0].update(type="i64"),
])
def test_malformed_program_loop_contract_rejected(change):
    c = deepcopy(contract())
    change(c)
    with pytest.raises(RuntimeError):
        contract_module.validate_runtime_contract(c)


def test_adjacent_streams_preserve_ordinary_program_order():
    # Compare complete per-AIV traces, including successive resident programs.
    for programs in (2, 54, 56, 58, 64, 512):
        ordinary = {t: list(range(t, programs, 56)) for t in range(min(56, programs))}
        adjacent = {}
        for block in range(min(28, programs // 2)):
            for sub in (0, 1):
                adjacent[2 * block + sub] = [2 * pair + sub for pair in range(block, programs // 2, 28)]
        assert adjacent == ordinary


@pytest.mark.parametrize('literal', [(1 << 31), (1 << 32) + 1])
def test_static_stride_cannot_narrow_in_exported_c(literal):
    c = contract()
    c['guard']['roles']['input_strides'][0] = {'const': literal, 'type': 'i32'}
    with pytest.raises(RuntimeError):
        contract_module.emit_runtime_guards(c, {}, {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: 'i32', 4: 'i32'}, 28)


@pytest.mark.parametrize("logical, accepted", [("*u1", True), ("*i1", True), ("*i8", True), ("*i16", False),
                                               ("*fp16", False), ("*fp32", False)])
def test_bool_pointer_uses_only_established_byte_storage(logical, accepted):
    c = contract()
    c["guard"]["tile"]["element_bits"] = 8
    for role in c["guard"]["roles"]["inputs"]:
        role["type"] = "*i8"
    signature = {0: logical, 1: "*i1", 2: "*fp32", 3: "i32", 4: "i32"}
    if accepted:
        contract_module.emit_runtime_guards(c, {}, signature, 28)
    else:
        with pytest.raises(RuntimeError, match="role does not match signature"):
            contract_module.emit_runtime_guards(c, {}, signature, 28)
