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
"""Generate TLA core scopes and staged pipeline loops."""
import ast

import triton.language as tl
from triton.compiler.code_generator import CodeGenerator, enter_sub_region, flatten_values_to_ir
from triton.language.core import _unwrap_if_constexpr, base_value

from ._options import _EXTRA_OPTIONS, _CORE_PIPELINE, _PIPELINE_MODE, _PRELOAD_LOOP, preload_override
from .scope import cube, pipeline, vector

__all__ = ["TLACodeGenerator", "handle_scope_with"]


class _TLACallerContext:
    """Carry the effective core and VF modes into JIT helper specializations."""

    def __init__(self, core_mode, vf_mode):
        self.core_mode = core_mode
        self.vf_mode = vf_mode

    def mangle(self):
        suffix = f"_tla_{self.core_mode}"
        if self.vf_mode is not None:
            suffix += f"_{self.vf_mode}"
        return suffix

    def initialize_callee(self, function, builder):
        builder._tla_context = self


def handle_scope_with(generator, node):
    """Emit the core scope inline and inherit its mode in JIT helpers."""
    item, = node.items
    if item.optional_vars is not None:
        raise ValueError("TLA scopes do not support 'as' bindings")
    context_expr = item.context_expr
    scope_kind = generator.visit(context_expr.func)
    task = None
    if scope_kind in (vector.task, cube.task):
        task = _unwrap_if_constexpr(generator.visit(context_expr))
        scope_kind = task.kind
    tasks = getattr(generator, "_tla_pipeline", None)
    if tasks is None and task is not None and task.stage is not None:
        raise ValueError("task stage requires an enclosing tla.pipeline loop")

    previous_context = generator.caller_context
    previous_tla_context = getattr(generator.builder, "_tla_context", None)
    generator.caller_context = _TLACallerContext(scope_kind.core_mode, scope_kind.vf_mode)
    generator.builder._tla_context = generator.caller_context
    try:
        with enter_sub_region(generator) as (liveins, _):
            attrs = scope_kind.mlir_attrs(generator.builder)
            outputs = tasks.outputs.get(node, ()) if tasks else ()
            types = [generator.lscope[name].handle.get_type() for name in outputs]
            scope_op = generator.builder.create_scope_op(attrs, types)
            if tasks is not None:
                tasks.add_scope(node, task, scope_op, generator.builder.get_insertion_block().id())
            body = generator.builder.get_scope_entry_block(scope_op)
            generator.builder.set_insertion_point_to_start(body)
            generator.visit_compound_statement(node.body)
            generator.builder.set_insertion_point_to_end(body)
            if not body.has_terminator():
                for name in outputs:
                    generator._verify_loop_carried_variable(name, generator.lscope[name], liveins[name])
                generator.builder.scope_return([generator.lscope[name].handle for name in outputs])
        for idx, name in enumerate(outputs):
            generator.set_value(name, tl.tensor(scope_op.get_result(idx), liveins[name].dtype))
    finally:
        generator.caller_context = previous_context
        generator.builder._tla_context = previous_tla_context


class _PipelineTasks:

    def __init__(self, body, core=None, outputs=None):
        self.body_id = body.id()
        self.stages = []
        self.names = {}
        self.core = core
        self.outputs = outputs or {}

    def add_scope(self, node, spec, op, block_id):
        if block_id != self.body_id:
            if spec is not None:
                raise ValueError("task scopes must be direct children of tla.pipeline")
            return
        if spec is None or spec.stage is None:
            raise ValueError("pipeline scopes require vector().task(name, stage=...) or cube().task(name, stage=...)")
        # A static_range may emit the same source task multiple times.
        if self.names.setdefault(spec.name, node) is not node:
            raise ValueError(f"duplicate task name in pipeline: {spec.name}")
        if self.core and spec.kind.core_mode != self.core:
            raise ValueError("pipeline task must match the enclosing core")
        if not self.core and self.stages and spec.stage < self.stages[-1][0]:
            raise ValueError("pipeline stages must be nondecreasing in source order")
        # Core-scoped stages may repeat nonconsecutively and carry separate results.
        if self.core or not self.stages or spec.stage != self.stages[-1][0]:
            self.stages.append((spec.stage, []))
        self.stages[-1][1].append(op)

    def mark_preload(self, builder, loop):
        depth = max(stage for stage, _ in self.stages) + 1
        loop.set_attr(_PRELOAD_LOOP, builder.get_unit_attr())
        for stage, tasks in self.stages:
            op = builder.create_tla_stage(tasks)
            op.set_attr("hivm.preload_num", builder.get_int32_attr(depth - 1 - stage))
            op.set_attr("hivm.max_preload_num", builder.get_int32_attr(depth))
            op.set_attr("no_inline", builder.get_unit_attr())


class TLACodeGenerator(CodeGenerator):
    _tla_pipeline = None
    _scope_depth = 0

    def visit_With(self, node):
        self._scope_depth += 1
        try:
            return super().visit_With(node)
        finally:
            self._scope_depth -= 1

    def visit_For(self, node):
        if isinstance(node.iter, ast.Call) and _unwrap_if_constexpr(self.visit(node.iter.func)) is pipeline:
            return self._visit_pipeline(node)
        return super().visit_For(node)

    def _visit_pipeline(self, node):
        if self._tla_pipeline is not None:
            raise ValueError("nested tla.pipeline loops are not supported")
        if self._scope_depth > 1 or any(not isinstance(parent, ast.For) for parent in self.scf_stack):
            raise ValueError("tla.pipeline cannot be nested in while loops or scopes")
        if len(node.iter.args) != 1 or node.iter.keywords:
            raise ValueError("tla.pipeline expects one num_iters argument (start=0, step=1)")
        if node.orelse or not isinstance(node.target, ast.Name):
            raise ValueError("tla.pipeline requires one induction variable and no for-else")
        if any(isinstance(stmt, (ast.Break, ast.Continue, ast.Return)) for stmt in ast.walk(node)):
            raise ValueError("tla.pipeline does not support break, continue or return")
        stop = self.semantic.to_tensor(self.visit(node.iter).num_iters)
        if stop.type.is_block() or stop.dtype not in (tl.int32, tl.int64):
            raise ValueError("tla.pipeline num_iters must be a scalar signed int32 or int64")

        builder = self.builder
        mode = self.module.get_int_attr(_PIPELINE_MODE)
        if mode is not None and (mode == _CORE_PIPELINE) != bool(self._scope_depth):
            raise ValueError("cannot mix automatic and core-scoped pipelines in one kernel")
        if self._scope_depth:
            return self._visit_core_pipeline(node, stop)

        with enter_sub_region(self) as (liveins, _):
            loop, iv, can_preload = builder.create_tla_pipeline(stop.handle)
            body = loop.get_body(0)
            builder.set_insertion_point_to_end(body)
            self.set_value(node.target.id, tl.tensor(iv, tl.int64))
            tasks = self._tla_pipeline = _PipelineTasks(body)
            self.scf_stack.append(node)
            try:
                self.visit_compound_statement(node.body)
            finally:
                self.scf_stack.pop()
                self._tla_pipeline = None
            self._check_pipeline_carries(liveins, node.target.id)
            if not tasks.stages:
                raise ValueError("tla.pipeline requires at least one direct vector/cube task")
            extra = getattr(builder.options, _EXTRA_OPTIONS, ())
            preload = can_preload and preload_override(extra) is not False
            if preload:
                tasks.mark_preload(builder, loop)
            # A kernel can contain several independent pipeline loops.
            if preload or self.module.get_int_attr(_PIPELINE_MODE) is None:
                self.module.set_attr(_PIPELINE_MODE, builder.get_int32_attr(int(preload)))
            builder.set_insertion_point_to_end(body)
            builder.create_yield_op([])

    def _visit_core_pipeline(self, node, stop):
        """Emit logical iterations. CreatePreload owns guards, skew and drain."""
        builder = self.builder
        extra = getattr(builder.options, _EXTRA_OPTIONS, ())
        if not isinstance(self.caller_context, _TLACallerContext) or self.caller_context.vf_mode:
            raise ValueError("expected an enclosing Cube or Vector scope")
        if preload_override(extra) is False:
            raise ValueError("core-scoped pipelines require native preload")

        # An assigned live-in becomes a scope result and a direct loop yield.
        # Inactive stages forward the corresponding iter_arg in CreatePreload.
        outputs, state = {}, {}
        for task in node.body:
            if not isinstance(task, ast.With):
                raise ValueError("core-scoped pipelines require direct tasks")
            writes = {n.id for n in ast.walk(task) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            if node.target.id in writes:
                raise ValueError("cannot assign to a pipeline induction variable")
            outputs[task] = [name for name in self.lscope if name in writes]
            for name in outputs[task]:
                val = self.lscope[name]
                if name in state or not isinstance(val, tl.tensor) or val.type.is_block():
                    raise ValueError("pipeline state must be a single-writer scalar: " + name)
                state[name] = val

        with enter_sub_region(self):
            lb = self.semantic.to_tensor(0).to(stop.dtype, _semantic=self.semantic)
            step = self.semantic.to_tensor(1).to(stop.dtype, _semantic=self.semantic)
            loop = builder.create_for_op(lb.handle, stop.handle, step.handle, [v.handle for v in state.values()])
            body = loop.get_body(0)
            builder.set_insertion_point_to_start(body)
            self.set_value(node.target.id, tl.tensor(loop.get_induction_var(), stop.dtype))
            for idx, (name, val) in enumerate(state.items()):
                self.set_value(name, tl.tensor(body.arg(idx + 1), val.dtype))
            tasks = self._tla_pipeline = _PipelineTasks(body, self.caller_context.core_mode, outputs)
            self.scf_stack.append(node)
            try:
                self.visit_compound_statement(node.body)
            finally:
                self.scf_stack.pop()
                self._tla_pipeline = None
            if len(tasks.stages) != len(node.body):
                raise ValueError("expected one core scope per pipeline task")
            tasks.mark_preload(builder, loop)
            self.module.set_attr(_PIPELINE_MODE, builder.get_int32_attr(_CORE_PIPELINE))
            if state:
                builder.set_insertion_point_to_end(body)
                builder.create_yield_op([self.lscope[name].handle for name in state])
        for idx, (name, val) in enumerate(state.items()):
            self.set_value(name, tl.tensor(loop.get_result(idx), val.dtype))

    def _check_pipeline_carries(self, liveins, induction_var):
        for name, before in liveins.items():
            if name == induction_var:
                continue
            if isinstance(before, base_value):
                after = self.lscope[name]
                self._verify_loop_carried_variable(name, after, before)
                if flatten_values_to_ir([before]) == flatten_values_to_ir([after]):
                    continue
            elif name not in self.local_defs:
                continue
            raise ValueError(f"tla.pipeline does not support loop-carried values: {name}")
