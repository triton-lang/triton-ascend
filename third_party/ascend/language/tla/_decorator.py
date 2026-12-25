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
"""Decorators for TLA builtins."""

import sys
import warnings
from functools import partial, wraps
from inspect import Parameter, signature
from threading import Lock

_warned = set()
_warn_lock = Lock()


def _warning_action(message, module, lineno):
    # Context-local policies are invisible to warnings.filters. Let Python handle them.
    if getattr(sys.flags, "context_aware_warnings", False):
        return None
    for action, text, category, mod, line in warnings.filters:
        if not issubclass(UserWarning, category) or line not in (0, lineno):
            continue
        if (text is None or text.match(message)) and (mod is None or mod.match(module)):
            return action
    return "default"


def _warn_experimental(message, generator):
    module = generator.jit_fn.__module__ or ""
    lineno = generator.begin_line + generator.cur_node.lineno
    action = _warning_action(message, module, lineno)

    # CodeGenerator.visit changes filters at every AST node, invalidating
    # Python's registries. Only cache policies that suppress repeats.
    if action in ("default", "once", "module"):
        key = (message, module if action == "module" else None)
        with _warn_lock:
            if key in _warned:
                return
            _warned.add(key)

    warnings.warn_explicit(message, UserWarning, generator.file_name, lineno, module=module, registry={})


def experimental(fn=None, *, when=None, feature=None):
    """By default, warn once per API and feature at the first matching kernel call site."""
    if fn is None:
        return partial(experimental, when=when, feature=feature)

    sig = signature(fn)
    takes_generator = "_generator" in sig.parameters
    subject = fn.__name__ if feature is None else f"{fn.__name__} {feature}"
    message = f"TLA API {subject} is experimental and may change without notice."

    @wraps(fn)
    def wrapper(*args, **kwargs):
        generator = kwargs.get("_generator") if takes_generator else kwargs.pop("_generator", None)
        if generator is not None and (when is None or when(*args, **kwargs)):
            _warn_experimental(message, generator)
        return fn(*args, **kwargs)

    if not takes_generator:
        # Request Triton's call-site context while preserving the builtin's other parameters.
        params = list(sig.parameters.values())
        index = len(params)
        if params and params[-1].kind == Parameter.VAR_KEYWORD:
            index -= 1
        params.insert(index, Parameter("_generator", Parameter.KEYWORD_ONLY, default=None))
        wrapper.__signature__ = sig.replace(parameters=params)
    return wrapper
