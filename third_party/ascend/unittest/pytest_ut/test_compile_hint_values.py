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

from types import SimpleNamespace

import pytest
from triton.language import core
from triton.language.extra.cann.extension import aux_ops as cann_aux_ops

pytestmark = pytest.mark.backend("native")


@pytest.fixture(scope="module", autouse=True)
def assign_npu():
    """Override pytest_ut/conftest.py's xdist/NPU fixture for these host-only tests."""
    yield


class _RecordingBuilder:
    """Minimal IR builder double that records emitted MLIR attribute kinds and values."""

    def __init__(self, *, simt_mode: bool = False):
        self._simt_mode = simt_mode
        self.marks = []

    def is_simt_mode(self):
        return self._simt_mode

    def get_bool_attr(self, value):
        assert type(value) is bool
        return ("bool", value)

    def get_unit_attr(self):
        return ("unit", None)

    def get_int32_attr(self, value):
        assert type(value) is int
        return ("i32", value)

    def get_string_attr(self, value):
        assert type(value) is str
        return ("str", value)

    def get_i64_array_attr(self, values):
        assert isinstance(values, list)
        assert all(type(v) is int for v in values)
        return ("i64_array", list(values))

    def create_annotation_mark(self, handle, hint_name, hint_val):
        self.marks.append((handle, hint_name, hint_val))


@pytest.mark.parametrize(
    "hint_val, expected_attr",
    [
        (None, ("unit", None)),
        (core.constexpr(None), ("unit", None)),
        (True, ("bool", True)),
        (False, ("bool", False)),
        (core.constexpr(True), ("bool", True)),
        (core.constexpr(False), ("bool", False)),
        (0, ("i32", 0)),
        (core.constexpr(0), ("i32", 0)),
        (42, ("i32", 42)),
        (core.constexpr(42), ("i32", 42)),
        ("saturate", ("str", "saturate")),
        (core.constexpr("saturate"), ("str", "saturate")),
        ("", ("str", "")),
        (core.constexpr(""), ("str", "")),
        ([], ("i64_array", [])),
        ((), ("i64_array", [])),
        pytest.param(core.tuple([]), ("i64_array", []), id="empty-core-tuple"),
        ([0, 64], ("i64_array", [0, 64])),
        ([core.constexpr(0), core.constexpr(64)], ("i64_array", [0, 64])),
        ((0, 64), ("i64_array", [0, 64])),
        pytest.param(core.tuple([core.constexpr(0), core.constexpr(64)]), ("i64_array", [0, 64]), id="core-tuple"),
        (core.constexpr([core.constexpr(0), 64]), ("i64_array", [0, 64])),
        pytest.param(core.constexpr(core.tuple([core.constexpr(0), core.constexpr(64)])),
                     ("i64_array", [0, 64]), id="constexpr-core-tuple"),
    ],
)
def test_cann_compile_hint_and_impl_preserve_exact_attr_types(hint_val, expected_attr):
    ptr = SimpleNamespace(handle="ptr_handle")

    builder_public = _RecordingBuilder()
    semantic = SimpleNamespace(builder=builder_public)
    cann_aux_ops.compile_hint(ptr, core.constexpr("hint_key"), hint_val, _semantic=semantic)
    assert builder_public.marks == [("ptr_handle", "hint_key", expected_attr)]

    builder_impl = _RecordingBuilder()
    cann_aux_ops.compile_hint_impl(ptr, "hint_key", hint_val, builder_impl)
    assert builder_impl.marks == [("ptr_handle", "hint_key", expected_attr)]


def test_compile_hint_default_value_emits_unit_attr():
    ptr = SimpleNamespace(handle="ptr_handle")
    builder = _RecordingBuilder()
    cann_aux_ops.compile_hint(ptr, "hint_key", _semantic=SimpleNamespace(builder=builder))
    assert builder.marks == [("ptr_handle", "hint_key", ("unit", None))]


@pytest.mark.parametrize("bad_val", [3.14, core.constexpr(3.14), {"k": 1}])
def test_compile_hint_impl_rejects_unsupported_types(bad_val):
    ptr = SimpleNamespace(handle="ptr_handle")
    builder = _RecordingBuilder()
    with pytest.raises(ValueError, match="Unsupported hint value type"):
        cann_aux_ops.compile_hint_impl(ptr, "bad_hint", bad_val, builder)
    assert builder.marks == []


@pytest.mark.parametrize(
    "bad_seq",
    [
        pytest.param(["2"], id="list-str"),
        pytest.param([None], id="list-none"),
        pytest.param([False], id="list-bool"),
        pytest.param([2.9], id="list-float"),
        pytest.param([False, 2.9], id="list-bool-float"),
        pytest.param((False, 2.9), id="tuple-bool-float"),
        pytest.param([[1]], id="nested-list"),
        pytest.param(core.tuple([core.constexpr(True)]), id="core-tuple-bool"),
        pytest.param(core.tuple([core.constexpr("2")]), id="core-tuple-str"),
        pytest.param(core.tuple([core.constexpr(None)]), id="core-tuple-none"),
    ],
)
def test_compile_hint_rejects_invalid_sequence_elements(bad_seq):
    ptr = SimpleNamespace(handle="ptr_handle")
    builder_public = _RecordingBuilder()
    with pytest.raises(ValueError, match="Unsupported hint sequence element type"):
        cann_aux_ops.compile_hint(ptr, "bad_seq", bad_seq, _semantic=SimpleNamespace(builder=builder_public))
    assert builder_public.marks == []

    builder_impl = _RecordingBuilder()
    with pytest.raises(ValueError, match="Unsupported hint sequence element type"):
        cann_aux_ops.compile_hint_impl(ptr, "bad_seq", bad_seq, builder_impl)
    assert builder_impl.marks == []


def test_compile_hint_skips_in_simt_mode():
    ptr = SimpleNamespace(handle="ptr_handle")
    builder = _RecordingBuilder(simt_mode=True)
    cann_aux_ops.compile_hint(ptr, "hint_key", "saturate", _semantic=SimpleNamespace(builder=builder))
    assert builder.marks == []


def test_interpreter_builder_supports_string_compile_hint():
    from triton.runtime.interpreter import interpreter_builder
    from triton.backends.ascend.ascend_interpreter import AscendInterpreterBuilder
    from triton.language.extra.cann.extension import vec_ops as cann_vec_ops

    assert isinstance(interpreter_builder, AscendInterpreterBuilder)
    ptr = SimpleNamespace(handle="ptr_handle")
    assert interpreter_builder.get_string_attr("saturate") == "saturate"
    with pytest.warns(UserWarning, match="not supported in interpreter mode"):
        cann_aux_ops.compile_hint(ptr, "custom_hint", "saturate",
                                  _semantic=SimpleNamespace(builder=interpreter_builder))
    tensor_i32 = core.tensor("ptr_handle", core.int32)
    semantic_interp = SimpleNamespace(builder=interpreter_builder, to_tensor=lambda x: x)
    with pytest.raises(ValueError, match="overflow_mode is not supported in interpreter mode"):
        cann_vec_ops.cast(tensor_i32, core.int32, overflow_mode="saturate", _semantic=semantic_interp)
    with pytest.raises(ValueError, match="Unsupported hint sequence element type"):
        cann_aux_ops.compile_hint(ptr, "bad_seq", [False, 2.9], _semantic=SimpleNamespace(builder=interpreter_builder))
