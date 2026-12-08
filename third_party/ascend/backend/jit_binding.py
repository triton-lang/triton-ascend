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
"""Reuse a warmed ordinary JIT binding without keeping its tensor arguments."""

from functools import lru_cache

from triton import knobs
from triton._C.libtriton import native_specialize_impl

from . import utils
from .block_batching import _BatchLaunchHandler
from .compiler import AscendBackend, NPUOptions
from .driver import NPUUtils

_LITERALS = (bool, int, float, str, type(None))


@lru_cache(maxsize=1)
def _binding_factory():
    return NPUUtils()._load_mod()._make_warm_rebinder


class WarmBindingCache:

    def __init__(self, params, backend):
        import torch
        self.tensor_type = torch.Tensor
        self.params = params
        self.names = tuple(param.name for param in params)
        self.backend = backend
        self.policy = backend.use_alignment_specialization
        self.lookup = None
        self.last_form = None
        self.unsupported = None

    def bind(self, fn, jit_tail):
        from triton.runtime import jit

        # Block Cat and dynamic reuse supply their own bound arguments or prepared kernel.
        def run(args, kwargs, grid, warmup, device, stream, **continuation):
            if warmup or continuation:
                return jit_tail(args, kwargs, grid, warmup, device, stream, **continuation)
            kernels, keys, _, _, binder = fn.device_caches[device]
            cached = self.lookup(args, kwargs, kernels) if self.lookup is not None else None
            if cached is not None:
                bound, kernel = cached
                return jit_tail(args, kwargs, grid, False, device, stream, bound=bound, prepared=kernel)
            bound, specialization, options = binder(*args, **kwargs)
            key = jit.compute_cache_key(keys, specialization, options)
            kernel = kernels.get(key)
            if kernel is not None:
                self.remember(args, kwargs, bound, specialization, options, key)
            return jit_tail(args, kwargs, grid, False, device, stream, bound=bound, specialization=specialization,
                            raw_options=options, memory_key=key, prepared=kernel)

        return run

    def remember(self, args, kwargs, bound, specialization, options, key):
        # A replacement alignment policy may depend on arbitrary external state.
        if self.policy is not self.backend.use_alignment_specialization:
            return
        # Recheck the specific field that declined a plan. A different argument
        # type or calling convention can still produce the same kernel key.
        if self.unsupported is not None:
            previous_key, name, option = self.unsupported
            if previous_key == key:
                value = (kwargs if option else bound).get(name)
                if type(value) not in _LITERALS and (option or type(value) is not self.tensor_type):
                    return
        names = tuple(kwargs)
        if any(type(name) is not str for name in names):
            return
        form = (key, len(args), names)
        if self.last_form != form:
            self.last_form = form
            return
        alignment = None
        supplied = set(self.names[:len(args)]).union(kwargs)
        template = {}
        descriptors = {}
        # Keep a slot for every parameter, including omitted defaults, in
        # signature order. Populate supplied positions from the live call.
        for param, value, spec in zip(self.params, bound.values(), specialization):
            name = param.name
            kind = type(value)
            if name in supplied and kind in (self.tensor_type, bool, int,
                                             float) and not param.is_constexpr and not param.annotation_type:
                specialize = not param.do_not_specialize
                if alignment is None and specialize and not param.do_not_specialize_on_alignment:
                    alignment = self.policy(options.copy())
                align = bool(alignment and specialize and not param.do_not_specialize_on_alignment)
                descriptors[name] = (kind, None if kind is self.tensor_type else value, param.is_const, specialize,
                                     align, spec)
            elif kind in _LITERALS:
                descriptors[name] = value
            else:
                if kind is not self.tensor_type:
                    self.unsupported = (key, name, False)
                return
            template[name] = None if name in supplied else value
        for name, value in kwargs.items():
            if name not in template and type(value) not in _LITERALS:
                self.unsupported = (key, name, True)
                return
        positional = tuple(descriptors[n] for n in self.names[:len(args)])
        keywords = tuple(descriptors[n] if n in template else v for n, v in kwargs.items())
        warned = utils._DEPRECATED_NPU_OPTIONS.intersection(n for n in kwargs if n not in template and n not in options)
        self.lookup = _binding_factory()(positional, names, keywords, template, self.names, key, native_specialize_impl,
                                         self.backend, self.policy, NPUOptions, NPUOptions.compile_mode, warned, utils)
        self.unsupported = None


class _AscendLaunchHandler(_BatchLaunchHandler):

    def bind(self, fn, backend, jit_tail, cache):
        if (type(backend) is AscendBackend and backend.use_alignment_specialization is backend._warm_binding_policy
                and not knobs.ascend.compile_only and utils.backend_policy in (None, "torch_npu")):
            jit_tail = WarmBindingCache(fn.params, backend).bind(fn, jit_tail)
        return super().bind(fn, backend, jit_tail, cache)


launch_handler = _AscendLaunchHandler()
