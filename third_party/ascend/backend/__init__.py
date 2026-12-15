# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
__version__ = '3.7.0'

import logging
from triton._C.libtriton.ascend import ir as ascend_ir

from .testing import do_bench_npu


def _apply_ascend_patch():
    from triton.compiler.code_generator import CodeGenerator

    if not getattr(CodeGenerator, "_ascend_patch_applied", False):
        _original_cg_init = CodeGenerator.__init__

        def _patched_cg_init(self, *args, **kwargs):
            """
            Monkey Patch for Ascend:
            Injects 'hacc.target' attribute into the module after initilization of module.
            """
            _original_cg_init(self, *args, **kwargs)
            options = self.builder.options
            context = self.context
            if hasattr(options, "arch") and options.arch:
                try:
                    builder = ascend_ir.ascendnpu_ir_builder(context, options.arch)

                    target_attr_str = f'#hacc.target<"{options.arch}">'
                    self.module.set_attr("hacc.target", builder.parse_attr(target_attr_str))
                except Exception as e:
                    logging.warning(f"[Ascend Patch] Failed to set hacc.target: {e}")

        CodeGenerator.__init__ = _patched_cg_init
        CodeGenerator._ascend_patch_applied = True

    # Patch compiler.parse to support Ascend-specific IR extensions
    # for ir_override and TRITON_KERNEL_OVERRIDE features.
    from triton.compiler import compiler as _compiler_module

    if not getattr(_compiler_module, "_ascend_parse_patch_applied", False):
        from pathlib import Path as _Path
        from triton._C.libtriton import ir as _ir

        # Keep the original community logic intact, adding Ascend extensions
        # to the existing text/binary branches.
        def _patched_parse(full_name, ext, context):
            if ext == "ttir" or ext == "ttgir":
                module = _ir.parse_mlir_module(full_name, context)
                module.context = context
                return module
            if ext in ("llir", "ptx", "amdgcn", "ttadapter", "bcmlir"):
                return _Path(full_name).read_text()
            if ext in ("cubin", "hsaco", "mlirbc", "npubin"):
                return _Path(full_name).read_bytes()

        _compiler_module.parse = _patched_parse
        _compiler_module._ascend_parse_patch_applied = True

    # Patch TritonSemantic.dot for Ascend-specific HF32 guard and
    # max_num_imprecise_acc warning.
    from triton.language.semantic import TritonSemantic

    if not getattr(TritonSemantic, "_ascend_dot_patch_applied", False):
        _original_dot = TritonSemantic.dot

        def _patched_dot(self, lhs, rhs, acc, input_precision, max_num_imprecise_acc, out_dtype):
            """
            Monkey Patch for Ascend:
            - HF32 precision only works for fp32 x fp32.
              When either input is not fp32, silently fall back
              to default precision (ieee).
            - Warn when max_num_imprecise_acc is explicitly set, since
              Ascend NPU does not support imprecise accumulation.
            """
            # Ascend does not support tf32, tf32 is converted to hf32. Avoid tf32 verification interception
            if input_precision == "tf32":
                input_precision = "hf32"
            # Ascend NPU does not support imprecise accumulation.
            # Force max_num_imprecise_acc to None so the upstream None
            # branch handles it (via max_num_imprecise_acc_default = 0),
            # avoiding the fp8 ValueError path which is NVIDIA-only.
            if max_num_imprecise_acc is not None:
                print("max_num_imprecise_acc in tl.dot is not supported on Ascend yet. "
                      "Thus it is ignored.")
                max_num_imprecise_acc = None

            return _original_dot(self, lhs, rhs, acc, input_precision, max_num_imprecise_acc, out_dtype)

        TritonSemantic.dot = _patched_dot
        TritonSemantic._ascend_dot_patch_applied = True

    # Patch _CachePolicy._to_ir: the TA source patch rewrites the C++
    # create_load / create_store / create_masked_load / create_masked_store
    # bindings to dyn_cast<CachePolicyAttr> the attribute they receive.
    # The default NONE/NORMAL cache policy is materialized as a null
    # Attribute (buildCachePolicy), which trips the LLVM assertion
    # "dyn_cast on a non-existent value" and aborts the process.  Feed the
    # bindings a present attribute instead for the default policy: the
    # dyn_cast fails and the bindings fall back to their NONE/NORMAL
    # defaults — identical semantics, no crash.
    from triton.language.core import _CachePolicy

    if not getattr(_CachePolicy, "_ascend_cache_policy_patch_applied", False):
        _original_to_ir = _CachePolicy._to_ir

        def _patched_to_ir(self, builder):
            attr = _original_to_ir(self, builder)
            if self.cache_modifier == "none" and self.eviction_policy == "evict_normal":
                if hasattr(builder, "get_string_attr"):
                    return builder.get_string_attr("none")
            return attr

        _CachePolicy._to_ir = _patched_to_ir
        _CachePolicy._ascend_cache_policy_patch_applied = True

    # Install the unified, non-intrusive dtype interception for operators
    # whose dtypes are unsupported on Ascend. The rules live in
    # triton.backends.ascend.op_dtype_config, next to this backend.
    if not getattr(CodeGenerator, "_ascend_dtype_guard_applied", False):
        try:
            from triton.backends.ascend.dtype_guard import install_dtype_guard

            install_dtype_guard()
            CodeGenerator._ascend_dtype_guard_applied = True
        except Exception as e:
            logging.warning(f"[Ascend Patch] Failed to install dtype guard: {e}")

    # Restore the block-pointer frontend and the dtype adaptations that the
    # upstream merge removed (see block_ptr.py / op_dtype_compat.py).  The
    # upstream commits that deleted these features are outside the fix-mode
    # whitelist, so the pre-merge behaviour is restored at runtime here, in
    # this backend, before any @triton.jit kernel is traced.
    if not getattr(CodeGenerator, "_ascend_frontend_compat_applied", False):
        try:
            from triton.backends.ascend.block_ptr import restore_block_ptr_frontend
            from triton.backends.ascend.op_dtype_compat import install_op_dtype_compat

            restore_block_ptr_frontend()
            install_op_dtype_compat()
            CodeGenerator._ascend_frontend_compat_applied = True
        except Exception as e:
            logging.warning(f"[Ascend Patch] Failed to install frontend compat: {e}")


__all__ = ["do_bench_npu"]
