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

import _ctypes
import ctypes
import functools
import hashlib
import glob
import json
import os
import re
import shlex
import subprocess
import tempfile
import warnings
from contextlib import nullcontext
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Optional, Tuple, Union
from .debug_line_rewriter import rewrite_debug_line
from .toolchain import toolchain_fingerprint

from triton import knobs
from triton._C.libtriton import ir, passes, ascend, buffer_ir
from triton._C.libtriton.ascend import ir as ascend_ir
try:
    from triton._C.libtriton import distributed
except ImportError:
    distributed = None
from triton.backends.ascend.utils import (
    _multibuffer_mode_to_tuple,
    _check_bishengir_api_change,
    _check_bishengir_able_save_ir,
    _check_bishengir_is_regbased,
    _enable_print_ub_bits,
    _enable_dump_memory_info,
    _enable_msdebug,
    _get_kernel_target,
    _get_npucompiler_path,
    _get_triton_adapter_opt_path,
    _get_triton_opt_path,
    _is_ascend_sanitizer_enabled,
    _is_debug_line_info_disabled,
    _is_auto_map_parallel_blocks_enabled,
    _get_auto_blockify_blacklist_reasons,
    _warn_auto_blockify_disabled,
    _remove_deprecated_npu_options,
    _warn_deprecated_npu_option,
    _warn_deprecated_ascend_env_vars,
    downgrade_llir,
    force_disable_ffts,
    graph_ub_budget_bytes_for_arch,
    l0_size_in_kbytes_for_arch,
    ub_size_in_kbytes_for_arch,
    get_cann_version_file_hash,
    is_cann_version_at_least,
)
from triton.backends.ascend.driver import (NPUUtils)
from triton.backends.ascend.block_batching import BatchRequest, IMPLEMENTATION_VERSION
from triton.backends.ascend.block_batching_worker import BatchCompileError, BatchDecline, _active_attempt
from triton.backends.ascend.block_batching_report import memory_compile_options as batching_memory_compile_options
from triton.backends.ascend.block_batching_report import vv_layout_refusal as batching_vv_layout_refusal
from triton.backends.ascend.block_batching_report import vv_computation_refusal as batching_vv_computation_refusal
from triton.backends.ascend.block_batching_report import vv_memory_lowering_refusal as batching_vv_memory_lowering_refusal
from triton.backends.ascend.block_batching_report import (
    VALIDATION_POLICY,
    CV_AUTO_BLOCKIFY_LOWERINGS,
    CV_MASKED_BATCH_LOWERINGS,
    validate_compilation_result,
)
from triton.backends.ascend.program_grid import (
    DEFAULT_GRAPH_OPTIMIZATION_RULE_MASK,
    PROGRAM_GRID_TRANSFORMS_ATTR,
    ProgramGridContractError,
    get_persistent_transform,
    normalize_graph_optimization_rule_mask,
    normalize_program_grid_transforms,
)
from triton.backends.compiler import (
    BaseBackend,
    GPUTarget,
)
from triton.runtime.cache import get_dump_manager


# TODO: materialize the concrete min shape
def min_dot_size(target: GPUTarget):
    return lambda lhsType, rhsType: (1, 1, 1)


# Get result code saved in module {attr_name = rc}
def _get_then_remove_rc(mod, attr_name: str) -> int:
    get_int_attr = getattr(ascend.ir, "get_int_attr", None)
    remove_attr = getattr(ascend.ir, "remove_attr", None)

    if get_int_attr is None:
        return -1
    try:
        attr_value = get_int_attr(mod, attr_name)
    except TypeError:
        return -1

    if remove_attr:
        remove_attr(mod, attr_name)

    if not isinstance(attr_value, int):
        return -1

    return attr_value


def _get_then_remove_program_grid_transforms(mod):
    get_transforms = getattr(ascend.ir, "get_program_grid_transforms", None)
    remove_attr = getattr(ascend.ir, "remove_attr", None)
    if get_transforms is None:
        if PROGRAM_GRID_TRANSFORMS_ATTR in str(mod):
            raise RuntimeError("hacc.program_grid_transforms requires the matching Ascend C++ binding")
        return None
    try:
        raw = get_transforms(mod)
    except TypeError:
        if PROGRAM_GRID_TRANSFORMS_ATTR in str(mod):
            raise RuntimeError("hacc.program_grid_transforms requires an MLIR module accepted by "
                               "the Ascend C++ binding")
        return None
    if raw is not None and remove_attr:
        remove_attr(mod, PROGRAM_GRID_TRANSFORMS_ATTR)
    return raw


def _export_coalesce_metadata(mod, metadata, *, require_row_contract=False):
    # Tile/strided coalescing (TritonToLinalg) records the chosen coalesce factor
    # H and the grid axis it applies to as module attrs hacc.coalesce_factor /
    # hacc.coalesce_axis. In the full-TA design the *launcher* (driver.py) owns
    # the grid division: it divides grid[axis] by H before launch, and bishengir
    # no longer interprets the attrs. Read them into metadata here and strip them
    # from the module so the hacc.* attrs never reach hivmc (which rejects
    # unknown module attrs). Absent attrs -> factor 1 (no-op) / axis -1.
    # RowCoalescing also records whether the launcher should use ceil-div when
    # shrinking the grid, because its runtime valid-count guard handles tails.
    # A Row result is only valid as the complete triple.  The regular T2L
    # Axis/Chunk ABI predates ceil-div and deliberately remains compatible with
    # a missing ceil-div attr.
    factor = _get_then_remove_rc(mod, "hacc.coalesce_factor")
    axis = _get_then_remove_rc(mod, "hacc.coalesce_axis")
    ceil_div = _get_then_remove_rc(mod, "hacc.coalesce_grid_ceil_div")
    has_any_contract_attr = any(value != -1 for value in (factor, axis, ceil_div))
    valid_factor = isinstance(factor, int) and factor > 1
    valid_axis = isinstance(axis, int) and axis in (0, 1, 2)
    valid_ceil_div = isinstance(ceil_div, int) and ceil_div > 0
    if has_any_contract_attr and (not valid_factor or not valid_axis):
        raise RuntimeError("invalid hacc.coalesce launch contract")
    if require_row_contract and has_any_contract_attr and not valid_ceil_div:
        raise RuntimeError("RowCoalescing requires hacc.coalesce_grid_ceil_div")

    metadata["coalesce_factor"] = factor if valid_factor else 1
    metadata["coalesce_axis"] = axis if valid_axis else -1
    metadata["coalesce_grid_ceil_div"] = valid_ceil_div
    metadata["row_coalescing_applied"] = metadata["coalesce_factor"] > 1


def _export_program_grid_metadata(mod, metadata, *, require_row_contract=False):
    raw_transforms = _get_then_remove_program_grid_transforms(mod)
    if raw_transforms is not None:
        factor = _get_then_remove_rc(mod, "hacc.coalesce_factor")
        axis = _get_then_remove_rc(mod, "hacc.coalesce_axis")
        ceil_div = _get_then_remove_rc(mod, "hacc.coalesce_grid_ceil_div")
        has_legacy_attrs = any(value != -1 for value in (factor, axis, ceil_div))
        if has_legacy_attrs:
            raise RuntimeError("hacc.program_grid_transforms conflicts with legacy hacc.coalesce_* metadata")
        try:
            transforms = normalize_program_grid_transforms(raw_transforms)
        except ProgramGridContractError as error:
            raise RuntimeError(f"invalid hacc.program_grid_transforms: {error}") from error
        metadata["program_grid_transforms"] = transforms
        metadata["program_grid_mapping_applied"] = True
        metadata["coalesce_factor"] = 1
        metadata["coalesce_axis"] = -1
        metadata["coalesce_grid_ceil_div"] = False
        metadata["row_coalescing_applied"] = False
        return

    metadata["program_grid_transforms"] = None
    metadata["program_grid_mapping_applied"] = False
    _export_coalesce_metadata(
        mod,
        metadata,
        require_row_contract=require_row_contract,
    )


def _finalize_program_launch_policy(metadata, opt):
    required_fields = (
        "program_grid_transforms",
        "program_grid_mapping_applied",
        "row_coalescing_applied",
        "has_auto_blockify_blacklist_op",
        "mix_mode",
    )
    missing = [name for name in required_fields if name not in metadata]
    if missing:
        raise RuntimeError("cannot finalize program launch policy; missing metadata: " + ", ".join(missing))

    raw_transforms = metadata["program_grid_transforms"]
    mapping_applied = metadata["program_grid_mapping_applied"]
    row_coalescing_applied = metadata["row_coalescing_applied"]
    has_auto_blockify_blacklist_op = metadata["has_auto_blockify_blacklist_op"]
    if not isinstance(mapping_applied, bool):
        raise RuntimeError("program_grid_mapping_applied must be a boolean")
    if not isinstance(row_coalescing_applied, bool):
        raise RuntimeError("row_coalescing_applied must be a boolean")
    if not isinstance(has_auto_blockify_blacklist_op, bool):
        raise RuntimeError("has_auto_blockify_blacklist_op must be a boolean")

    transforms = None
    if raw_transforms is not None:
        try:
            transforms = normalize_program_grid_transforms(raw_transforms)
        except ProgramGridContractError as error:
            raise RuntimeError(f"invalid exported program_grid_transforms: {error}") from error
    if mapping_applied != (transforms is not None):
        raise RuntimeError("program_grid_mapping_applied disagrees with program_grid_transforms")
    if transforms is not None and transforms["version"] == 3 and "block_batching" not in metadata:
        raise RuntimeError("v3 grid contract requires an owned guarded block batching plan")
    if mapping_applied and row_coalescing_applied:
        raise RuntimeError("program-grid mapping conflicts with legacy RowCoalescing")

    persistent_transform = get_persistent_transform(transforms) if transforms is not None else None
    ptsm_cap_authorized = False
    if persistent_transform is not None:
        if metadata["mix_mode"] != "aiv":
            raise RuntimeError("persistent program-grid transform requires final mix_mode=aiv")
        if not (persistent_transform["persistent_coverage"] and persistent_transform["grid_stride_abi_verified"]):
            raise RuntimeError("persistent program-grid transform lacks coverage/ABI verification")
        ptsm_cap_authorized = True

    if opt.is_pure_simt:
        auto_blockify_enabled = _is_auto_map_parallel_blocks_enabled() and not row_coalescing_applied
    else:
        auto_blockify_enabled = (_is_auto_map_parallel_blocks_enabled() and not has_auto_blockify_blacklist_op
                                 and not ptsm_cap_authorized)
    cv_report = metadata.get("block_batching", {})
    if cv_report.get("cv_mode") in ("independent_batch_v1", "spatial_concat_v1"):
        # The admitted CV lowerings retain the original-grid ABI while
        # AutoBlockify loops over grouped programs, including uniform regions.
        auto_blockify_enabled &= (cv_report.get("cv_lowering") in CV_AUTO_BLOCKIFY_LOWERINGS
                                  and metadata["mix_mode"] == "mix")

    if auto_blockify_enabled and ptsm_cap_authorized:
        raise RuntimeError("AutoBlockify and persistent-grid cap cannot both be enabled")

    metadata["auto_blockify_enabled"] = auto_blockify_enabled
    metadata["ptsm_cap_authorized"] = ptsm_cap_authorized


def _adjust_metadata_by_module_result(mod, metadata, opt, **kwargs):
    rc = _get_then_remove_rc(mod, "triton_ascend.dynamic_cv_pipeline.rc")
    if rc == 3:
        metadata["disable_vf_operand_substitution"] = True
        return
    if rc != -1 and rc > 0:
        # When the option dynamic_cv_pipeline is set to False,
        # these options should also reverted.
        metadata["enable_dynamic_cv_pipeline"] = False
        metadata["enable_mixed_cv"] = kwargs["enable_mixed_cv"]
        metadata["disable_auto_inject_block_sync"] = kwargs["disable_auto_inject_block_sync"]
        metadata["set_workspace_multibuffer"] = kwargs["set_workspace_multibuffer"]
        if opt.debug:
            print(f"SSBUFFER return code={rc}, will fallback to enable_dynamic_cv_pipeline=False")


def _get_dump_paths(hash_key: str, src_path: str, dst_path: str) -> Tuple[str, str]:
    dump_manager = get_dump_manager(hash_key)
    return (dump_manager._make_path(os.path.basename(src_path)), dump_manager._make_path(os.path.basename(dst_path)))


def _get_save_temps_dir(hash_key: str) -> str:
    # Concurrent compilations of the same kernel must not share intermediate files.
    return tempfile.mkdtemp(prefix="bishengir-", dir=get_dump_manager(hash_key).cache_dir)


def _with_debug_line(npubin_stage, options, jit_fn=None):
    """Wrap an npubin-producing stage so the emitted kernel binary gets
    .debug_line cleanup for msdebug stepping. No-op unless
    LLVM_EXTRACT_DI_LOCAL_VARIABLES is set; never raises (failure returns the
    artifact unchanged), so it cannot break a build."""

    def stage(src, metadata):
        artifact = npubin_stage(src, metadata)
        if isinstance(artifact, BatchDecline):
            return artifact
        return rewrite_debug_line(artifact, metadata=metadata, options=options, jit_fn=jit_fn)

    return stage


def _graph_optimize_core_num(opt):
    if getattr(opt, "block_compile_context", None) is not None:
        return opt.block_compile_context[1]
    # Physical AI-core blocks the launcher will schedule, so the row-count policy
    # can keep at least one full wave after R-way coalescing.  The launcher picks
    # AIV for pure-SIMT kernels (final mix_mode "aiv") and AIC otherwise, so the
    # compile-time proxy is opt.is_pure_simt. Preserve the online query-failure
    # policy (0 disables the occupancy check); offline callers supply a context.
    try:
        npu_utils = NPUUtils()
        if getattr(opt, "is_pure_simt", False):
            return npu_utils.get_aivector_core_num()
        return npu_utils.get_aicore_num()
    except Exception:
        return 0


def _compile_device_limit(opt):
    if getattr(opt, "block_compile_context", None) is not None:
        return opt.block_compile_context[2]
    return NPUUtils().get_device_limit()


@functools.lru_cache(maxsize=128)
def _batching_backend_file_hash(path, size, mtime):
    # Size and mtime are cache-key inputs even though only path is read here.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _batching_backend_revision(path):
    # The driver delegates to hivmc-a5 and links template bitcode. A driver-only
    # hash misses exactly the independently rebuilt components used by batching.
    root = Path(path).resolve().parent.parent
    files = {Path(path).resolve()}
    files.update(p for p in (root / "bin").glob("*") if p.is_file())
    files.update(p for p in (root / "lib").rglob("*.bc") if p.is_file())
    # Invalidate old candidates compiled under the NPUIR-report admission policy.
    digest = hashlib.sha256(VALIDATION_POLICY.encode())
    for item in sorted(files):
        stat = item.stat()
        digest.update(str(item.relative_to(root)).encode())
        digest.update(_batching_backend_file_hash(str(item), stat.st_size, stat.st_mtime_ns).encode())
    return digest.hexdigest()


def _graph_optimize_kwargs(opt):
    l0a_kb, l0b_kb, l0c_kb = l0_size_in_kbytes_for_arch(opt.target_arch)
    kwargs = {
        "ub_capacity_bytes": graph_ub_budget_bytes_for_arch(opt.target_arch),
        "compile_mode": opt.compile_mode,
        "compile_on_910_95": opt.compile_on_910_95,
        # Zero capacities (unknown target) leave the cube L0 checks disabled.
        "mapping_l0a_capacity_bytes": l0a_kb * 1024,
        "mapping_l0b_capacity_bytes": l0b_kb * 1024,
        "mapping_l0c_capacity_bytes": l0c_kb * 1024,
        "l0_safety_percent": 80,
        "core_num": _graph_optimize_core_num(opt),
    }
    rule_mask = getattr(opt, "rule_mask", DEFAULT_GRAPH_OPTIMIZATION_RULE_MASK)
    if rule_mask != DEFAULT_GRAPH_OPTIMIZATION_RULE_MASK:
        kwargs["rule_mask"] = rule_mask
        kwargs["ub_safety_percent"] = 80
        kwargs["reserved_ub_bytes"] = 0
        kwargs["mapping_ub_capacity_bytes"] = (ub_size_in_kbytes_for_arch(opt.target_arch) * 1024)
    return kwargs


def _serialize_module(mod, opt):
    if getattr(opt, "debug", False) or not _is_debug_line_info_disabled() or _enable_msdebug():
        return str(mod)
    return mod.str_nodebug()


def make_tla_ttir(mod, metadata, opt):
    from triton.language.extra.tla.compiler import add_ttir_pipeline

    if "hash" not in metadata:
        metadata["hash"] = hashlib.sha256(f"{mod}-{metadata}".encode()).hexdigest()
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    add_ttir_pipeline(pm)
    pm.run(mod, 'make_tla_ttir')
    if opt.debug:
        get_dump_manager(metadata["hash"]).put(str(mod), "kernel.ttir.mlir", binary=False)
    return mod


def make_ttir(mod, metadata, opt):
    if "hash" not in metadata:
        metadata["hash"] = hashlib.sha256(f"{mod}-{metadata}".encode()).hexdigest()
    # the same optimize pass for triton-ir as all other backends
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    passes.common.add_inliner(pm)
    # passes.ttir.add_rewrite_tensor_pointer(pm)
    passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
    passes.ttir.add_combine(pm)
    passes.common.add_canonicalizer(pm)
    passes.ttir.add_reorder_broadcast(pm)
    passes.common.add_cse(pm)
    passes.common.add_licm(pm)
    passes.common.add_symbol_dce(pm)
    passes.ttir.add_loop_unroll(pm)
    if getattr(opt, "block_batching_factor", 1) > 1:
        # Rewrite only the candidate's normalized frontend IR. The bundle
        # controller retains an independently compiled original baseline.
        if opt.debug:
            get_dump_manager(metadata['hash']).put(str(mod), 'block_batching.raw.ttir', binary=False)
        pm.run(mod, 'block_batching_normalize')
        if opt.debug:
            get_dump_manager(metadata['hash']).put(str(mod), 'block_batching.normalized.ttir', binary=False)
        if opt.block_batching_factor > 64:
            return BatchDecline("FACTOR_EXCEEDS_LANE_CAPACITY", "ttir")
        rewrite = getattr(ascend.passes.ttir, "rewrite_block_batching", None)
        if rewrite is None:
            raise RuntimeError("block batching requires the matching rebuilt C++ rewriter")
        if opt.block_batching_grid is not None and opt.block_batching_axis < 0:
            # Auto axis selection skips a grid axis the launch cannot divide.
            # Absent the hint it keeps choosing the first axis the kernel reads
            # a program id from, which may be a degenerate tiling axis.
            _builder = ascend.ir.ascendnpu_ir_builder(mod.context, opt.target_arch)
            _extents = ", ".join(f"{extent} : i32" for extent in opt.block_batching_grid)
            mod.set_attr("hacc.block_batching_grid", _builder.parse_attr(f"[{_extents}]"))
        batch_source = str(mod)
        from .block_batching_report import _has_dot
        cv = _has_dot(mod)
        layout_policy = "semantic_only" if cv else opt.block_batching_layout
        batch_matmul = opt.enable_hivm_batch_matmul
        if batch_matmul is None and not opt.target_arch.startswith("Ascend950"):
            batch_matmul = False
        report = dict(
            rewrite(mod, opt.block_batching_factor, opt.block_batching_axis, layout_policy, cv, cv and batch_matmul))
        # Selection is done; hivmc rejects hacc.* module attrs it does not know.
        _remove_attr = getattr(ascend.ir, "remove_attr", None)
        if _remove_attr is not None:
            _remove_attr(mod, "hacc.block_batching_grid")
        if report.get("implementation_version") != opt.block_batching_implementation:
            raise BatchCompileError("REWRITER_IMPLEMENTATION_MISMATCH", stage="ttir")
        if report.get("lane_width") != opt.block_batching_factor and report["compile_status"] == "REWRITTEN":
            raise BatchCompileError("CANDIDATE_LAYOUT_MISMATCH", stage="ttir")
        # Retain native evidence even when admission fails before layout.
        report["computation"] = json.loads(report.pop("computation_json", "") or "{}")
        if report["compile_status"] not in ("REWRITTEN", "REJECTED"):
            raise BatchCompileError("unknown rewrite status", stage="ttir")
        if report["compile_status"] == "REJECTED":
            analysis = {
                key: report[key]
                for key in ("selected_axis", "operations", "computation", "operation", "context", "location")
            }
            return BatchDecline(report["reason"], "ttir", analysis={"stage": "source", **analysis})
        report["layout"] = json.loads(report.pop("layout_json"))
        report["layout"]["requested_policy"] = opt.block_batching_layout
        report["layout"]["selected_policy"] = layout_policy
        report["guard"] = json.loads(report.pop("guard_json"))
        report["guard"]["axis"] = report["selected_axis"]
        if report.get("cv_lowering") in CV_MASKED_BATCH_LOWERINGS:
            report["guard"]["require_same_fractal_bounds"] = True
            from .block_batching_guard import static_cv_mask_refusal
            reason = static_cv_mask_refusal(report["guard"])
            if reason:
                return BatchDecline(reason, "ttir")
        from .block_batching_guard import bind_plan
        bind_plan(report["guard"], batch_source)
        report["owner"] = "block_batching"
        refusal = batching_vv_computation_refusal(report)
        if refusal:
            return BatchDecline(
                refusal, "ttir",
                analysis={"stage": "source", "computation": report["computation"], "operations": report["operations"]})
        report["admission"] = {"version": 1, "source": "proven", "layout": "pending", "memory_lowering": "pending"}
        refusal = batching_vv_layout_refusal(report)
        if refusal:
            return BatchDecline(
                refusal, "ttir",
                analysis={key: report[key]
                          for key in ("selected_axis", "operations", "layout", "computation")})
        report["admission"]["layout"] = "proven"
        report["plan_id"] = metadata["hash"]
        report["candidate_factor"] = opt.block_batching_factor
        metadata["block_batching"] = report
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
    if opt.enable_graph_optimize:
        graph_kwargs = _graph_optimize_kwargs(opt)
        if opt.block_batching_factor > 1:
            # Mapping ownership is reserved before any legacy graph rule runs.
            # RowCoalescing also owns DotRow's special tail scheduling.
            graph_kwargs["rule_mask"] = graph_kwargs.get("rule_mask", DEFAULT_GRAPH_OPTIMIZATION_RULE_MASK) & ~(
                (1 << 3) | (1 << 9) | (1 << 11))
        ascend.passes.ttir.add_graph_optimize(pm, **graph_kwargs)
    if AscendBackend.instrumentation:
        AscendBackend.instrumentation.patch("ttir", pm, mod.context)
    pm.run(mod, 'make_ttir')
    if opt.debug:
        dump_manager = get_dump_manager(metadata["hash"])
        print(f"Dumping intermediate results to {dump_manager.cache_dir}")
        dump_manager.put(str(mod), "kernel.ttir.mlir", binary=False)

    return mod


def _export_profile_metadata(mod, metadata):
    metadata["profile_scratch_size"] = 0
    metadata["profile_scratch_align"] = 1
    if AscendBackend.instrumentation:
        metadata.update(ascend.ir.get_kernel_profile_metadata(mod))


def _has_proton_records(mod):
    found = False

    def visit(op):
        nonlocal found
        found = found or op.get_name() == "proton.record"

    mod.walk(visit)
    return found


def tla_to_ttadapter(mod, metadata, opt):
    from triton.language.extra.tla.compiler import lower_ttir

    metadata["has_auto_blockify_blacklist_op"] = False
    lower_ttir(mod, mod.context)
    _export_profile_metadata(mod, metadata)
    _export_program_grid_metadata(mod, metadata)
    text = _serialize_module(mod, opt)
    if opt.debug:
        get_dump_manager(metadata["hash"]).put(text, "kernel.ttadapter.mlir", binary=False)
    return text


def ttir_to_linalg(mod, metadata, opt, *, named_ops=True):
    # use triton_adapter to lower Triton-MLIR to linalg
    # Get Triton-MLIR as string
    ttir_code = _serialize_module(mod, opt)
    auto_map_parallel_blocks_enabled = _is_auto_map_parallel_blocks_enabled()
    # This is compiler-derived safety metadata, never a user compile option.
    # Derive it even when the feature is currently disabled so a later runtime
    # environment change cannot enable AutoBlockify for unsafe TTIR.
    blacklist_reasons = _get_auto_blockify_blacklist_reasons(ttir_code)
    has_auto_blockify_blacklist_op = bool(blacklist_reasons)
    metadata["has_auto_blockify_blacklist_op"] = has_auto_blockify_blacklist_op
    if auto_map_parallel_blocks_enabled and has_auto_blockify_blacklist_op and blacklist_reasons:
        kernel_name = re.search(r"tt\.func\spublic\s+@(\w+)", ttir_code).group(1)
        _warn_auto_blockify_disabled(kernel_name or "<unknown>", blacklist_reasons)
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "kernel.ttir.mlir")
        dst_path = os.path.join(tmpdir, "kernel.ttadapter.mlir")
        if opt.debug:
            Path(src_path).write_text(ttir_code)
        triton_adapter_opt_path = _get_triton_adapter_opt_path()

        # Select analysis is a fixed lowering policy, not a user compile option.
        enable_select_analysis = True
        compile_on_910_95 = metadata["compile_on_910_95"]
        force_explicit_load_transpose = getattr(opt, "force_explicit_load_transpose", False)
        compile_mode = opt.compile_mode
        metadata["compile_mode"] = compile_mode
        enable_mixed_cv = metadata.get("enable_mixed_cv")
        disable_auto_inject_block_sync = metadata.get("disable_auto_inject_block_sync")
        set_workspace_multibuffer = metadata.get("set_workspace_multibuffer")

        # Inject grid tile-count hint for ChunkCoalescing. When the kernel
        # has no boundary mask but grid[axis] is known at compile time (e.g.
        # from constexpr nchunks), the pass uses this to safely choose H.
        grid_num_tiles = metadata.get("grid_num_tiles")
        if isinstance(grid_num_tiles, int) and grid_num_tiles > 0:
            try:
                _builder = ascend.ir.ascendnpu_ir_builder(mod.context, opt.target_arch)
                mod.set_attr("hacc.grid_num_tiles", _builder.parse_attr(f"{grid_num_tiles} : i32"))
            except Exception:
                pass  # graceful fallback: pass runs without hint

        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        if distributed is not None:
            distributed.ascend_passes.ttgpuir.add_convert_triton_distributed_to_hivm(pm)

        ascend.passes.ttir.add_triton_control_flow_opt(pm)
        ascend.passes.ttir.add_triton_to_structure(pm, False, False, compile_on_910_95, force_explicit_load_transpose)
        ascend.passes.ttir.add_discrete_mask_access_conversion(pm, compile_on_910_95, compile_mode)
        ascend.passes.ttir.add_triton_to_annotation(pm)
        # Purely discrete gather masks are faster on the SIMT template path
        # unless bishengir metaop optimization is on (--enable-optimized-metaop).
        keep_pure_discrete_gather_on_simt = not is_cann_version_at_least(9, 2, 0)
        ascend.passes.ttir.add_triton_to_unstructure(pm, compile_on_910_95, compile_mode,
                                                     keep_pure_discrete_gather_on_simt)
        ascend.passes.ttir.add_triton_to_hivm(pm)
        ascend.passes.ttir.add_triton_to_hfusion(pm, compile_on_910_95)
        ascend.passes.ttir.add_triton_to_llvm(pm)
        ascend.passes.ttir.add_bubble_up_operation(pm, compile_on_910_95)
        ascend.passes.ttir.add_triton_to_structure(pm, False, False, compile_on_910_95, force_explicit_load_transpose)
        ascend.passes.ttir.add_mark_redundant_reduce_index(pm)
        ascend.passes.ttir.add_triton_to_linalg(pm, False, named_ops, False, enable_select_analysis, compile_on_910_95,
                                                compile_mode)
        # MergeConcatLoadBuffer is A5-only; A6 must not be enabled by its register-based flag.
        if _is_a5_target_arch(getattr(metadata.get("target"), "arch", None)):
            ascend.passes.ttir.add_merge_concat_load_buffer(pm)
        target_arch = metadata.get("target_arch", metadata.get("arch", ""))
        if metadata["enable_dynamic_cv_pipeline"] and _is_a5_target_arch(target_arch):
            metadata["set_workspace_multibuffer"] = 0
            metadata["enable_mixed_cv"] = True
            metadata["disable_auto_inject_block_sync"] = True

            # Must run before add_dynamic_cv_pipeline because the driven
            # AddMultiBufferInnerScope pass reads the module-level
            # `ssbuffer.insertionOptimization` attribute (set here) at run time.
            # Keep the existing default-on buffer insertion behavior.
            ascend.passes.ttir.set_enable_buffer_insert_optimization(mod)
            ascend.passes.ttir.add_dynamic_cv_pipeline(pm, compile_on_910_95)

        if AscendBackend.instrumentation:
            if _is_a5_target_arch(getattr(metadata.get("target"), "arch", None)):
                metadata["proton_collection"] = "perf_monitor" if _has_proton_records(mod) else "none"
            else:
                AscendBackend.instrumentation.patch("ttir_to_linalg", pm, mod.context)

        if _enable_msdebug():
            ascend.passes.ttir.add_normalize_debug_line_locations(pm)

        _intra_val = metadata.get("buf_slot_num_of_veccore")
        if _intra_val is not None:
            ascend.passes.ttir.set_buffer_count(mod, "INTRA", _intra_val)

        _inter_val = metadata.get("buf_slot_num_of_crosscore")
        if _inter_val is not None:
            ascend.passes.ttir.set_buffer_count(mod, "INTER", _inter_val)

        _load_val = metadata.get("buf_slot_num_of_gm")
        if _load_val is not None:
            ascend.passes.ttir.set_buffer_count(mod, "LOAD", _load_val)

        enable_outer_main_loop = metadata.get("enable_outer_main_loop", False)
        if enable_outer_main_loop:
            ascend.passes.ttir.set_enable_outer_main_loop(mod)

        if opt.debug:
            # Print the equivalent triton-opt command line so the pass
            # pipeline can be reproduced and debugged outside of Python.
            print_src_path, print_dst_path = _get_dump_paths(metadata["hash"], src_path, dst_path)
            cmd = [
                _get_triton_opt_path(),
                print_src_path,
                f"--pass-pipeline={pm.get_pipeline_str()}",
                "--mlir-print-debuginfo",
                "-o",
                print_dst_path,
            ]
            print(f"[DEBUG] cmd list: {shlex.join(cmd)}")

        pm.run(mod, 'ttir_to_linalg')
        if "block_batching" in metadata and metadata["block_batching"].get("cv_mode") == "disabled":
            metadata["block_batching"]["lane_scans_lowered"] = ascend.passes.ttir.lower_block_batching_scans(
                mod, opt.block_batching_factor)
        _adjust_metadata_by_module_result(mod, metadata, opt, enable_mixed_cv=enable_mixed_cv,
                                          disable_auto_inject_block_sync=disable_auto_inject_block_sync,
                                          set_workspace_multibuffer=set_workspace_multibuffer)
        _export_program_grid_metadata(mod, metadata)
        if "block_batching" in metadata:
            metadata["block_batching"]["memory_lowering"] = {
                "dynamic_contiguous_copy": ascend.passes.ttir.block_batching_has_dynamic_contiguous_copy(mod),
                "libcall_inlining": False,
            }
            # Ownership has served every TA mapping/lowering gate. Preserve it
            # in the immutable manifest, not as an unknown HACC LLVM attribute.
            if not ascend.passes.ttir.clear_block_batching_owner(mod):
                raise BatchCompileError("MAPPING_OWNER_LOST", stage="ttadapter")

        _export_profile_metadata(mod, metadata)
        linalg_text = _serialize_module(mod, opt)
        if "block_batching" in metadata:
            # Check the actual lowered GM helpers, not the presence of scan,
            # reduction or internal SIMT arithmetic in the compute body.
            metadata["block_batching"]["layout"]["lowering_observation"] = {
                "scope": "module",
                "stage": "ttadapter",
                "indirect_load_ops":
                len(re.findall(r"\b(?:func\.)?call\s+@triton_indirect_load(?:_\d+)?\b", linalg_text)),
                "indirect_store_ops":
                len(re.findall(r"\b(?:func\.)?call\s+@triton_indirect_store(?:_\d+)?\b", linalg_text)),
                "memref_copy_ops": len(re.findall(r"\bmemref\.copy\b", linalg_text)),
                "linalg_transpose_ops": len(re.findall(r"\blinalg\.transpose\b", linalg_text)),
            }

        if opt.debug:
            dump_manager = get_dump_manager(metadata["hash"])
            dump_manager.put(linalg_text, "kernel.ttadapter.mlir", binary=False)

        if "block_batching" in metadata:
            report = metadata["block_batching"]
            refusal = batching_vv_memory_lowering_refusal(report)
            if refusal:
                analysis = {
                    key: report[key]
                    for key in ("selected_axis", "operations", "layout", "computation", "admission")
                }
                report["admission"]["memory_lowering"] = "rejected"
                return BatchDecline(refusal, "ttadapter", analysis={"stage": "ttadapter", **analysis})
            report["admission"]["memory_lowering"] = "proven"

        return linalg_text


def __get_metadata_attr_by_callback(lib, postfix: str, metadata, meta_key: str):
    func_symbol = metadata["kernel_name"] + postfix
    if hasattr(lib, func_symbol):
        callback_func = getattr(lib, func_symbol)
        callback_func.restype = ctypes.c_int64
        callback_func.argtypes = []
        metadata[meta_key] = callback_func()


def __load_metadata_by_callback(callback_path: str, metadata):
    # The callback library is only used to evaluate a few constant callbacks,
    # so unload it once the values have been copied into metadata. Keeping it
    # mapped leaks several VMAs per compilation, which eventually exhausts
    # vm.max_map_count in long running processes that JIT many kernels.
    lib = ctypes.CDLL(callback_path)
    try:
        __get_metadata_attr_by_callback(lib, "_infer_task_type_function", metadata, "bs_task_type")
        __get_metadata_attr_by_callback(lib, "_infer_workspace_shape_function", metadata, "workspace_size")
        __get_metadata_attr_by_callback(lib, "_infer_sync_block_lock_num_function", metadata, "sync_block_lock_layout")
        __get_metadata_attr_by_callback(lib, "_infer_sync_block_lock_init_function", metadata, "lock_init_val")
    finally:
        handle, lib._handle = lib._handle, None
        try:
            _ctypes.dlclose(handle)
        except (AttributeError, OSError) as exc:
            # Unloading is an optimisation, so a platform without dlclose or a
            # failing dlclose must not turn a successful compilation into an error.
            warnings.warn(f"could not unload {callback_path}: {exc}")


def _parse_linalg_metadata(linalg: str, metadata: dict):
    """
    Parse Linalg IR to extract metadata required for NPU compilation.
    Extracts and updates the following fields in metadata:
      - mix_mode
      - kernel_name
      - tensor_kinds
      - shared (currently hardcoded)
      - name (kernel_name)

    Additionally, removes the mix_mode attribute from the IR.
    """
    # --- Regular expressions and examples ---

    DISABLE_AUTO_TILE_AND_BIND_SUBBLOCK_REGEX = r'hivm.disable_auto_tile_and_bind_subblock'

    # Inserted by DiscreteMaskAccessConversionPass / MemOpConverter when discrete
    # masked stores need cross-block exclusion (e.g. hivm.sync_block_lock).
    SYNC_BLOCK_LOCK_REGEX = r'\bsync_block_lock\b'

    # Example: mix_mode = "aiv" -> aiv
    MIX_MODE_REGEX = r'mix_mode\s*=\s*"([^"]+)"'

    # Example: parallel_mode = "mix_simd_simt" -> mix_simd_simt
    PARALLEL_MODE_REGEX = r'parallel_mode\s*=\s*"([^"]+)"'

    # Example: func.func @gather_sorted_kernel(%arg0: ...) -> gather_sorted_kernel
    KERNEL_NAME_REGEX = r"func\.func\s+@(\w+)"

    # Example: %arg1: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32} -> ('1', '0')
    TENSOR_KIND_REGEX = r'%arg(\d+):[^,)]*?\{[^}]*?tt\.tensor_kind\s*=\s*([^:\s}]+)\s*:[^}]*?\}'

    # Example: bitcode = "a.bc"
    BITCODES_REGEX = r'bitcode\s*=\s*(?:"([^"]+)"|\'([^\']+)\'|(\w+))'

    # Note: Compiled Kernel requires to estimate size of shared memory to occupy
    # Currently, NPU backend does not limit on shared memory
    metadata["shared"] = 1
    module_attrs = re.search(r'\bmodule(?:\s+@\w+)?\s+attributes\s*\{([^}]*)\}', linalg)
    metadata["has_full_row_copy"] = bool(module_attrs and re.search(r'\btt\.full_row_copy\b', module_attrs.group(1)))
    # Force disable auto tile and bind subblock if attribute is present in module
    metadata["auto_tile_and_bind_subblock"] = not re.search(DISABLE_AUTO_TILE_AND_BIND_SUBBLOCK_REGEX, linalg)
    # Turn off auto-blockify only for the ORDERED (token-ring) sync_block_lock:
    if re.search(SYNC_BLOCK_LOCK_REGEX, linalg) and not re.search(r"sync_block_lock_unordered", linalg):
        metadata["has_auto_blockify_blacklist_op"] = True
    # Mixed kernels use (block, subblock) as the unordered-lock participant
    # identity. Pure AIV kernels keep subblock tiling disabled: they neither
    # need it nor necessarily have the FFTS runtime resource it requires.
    has_unordered_sync_block_lock = re.search(r"sync_block_lock_unordered", linalg) is not None
    metadata["has_unordered_sync_block_lock"] = has_unordered_sync_block_lock
    if has_unordered_sync_block_lock:
        mix_mode = re.search(MIX_MODE_REGEX, linalg).group(1)
        if mix_mode != "mix":
            metadata["auto_tile_and_bind_subblock"] = False
        # One metadata cache line for runtime participant_num, plus one
        # choosing and one ticket cache line per participant. Each cache line is
        # 8 i64. This fallback is for one lock; the bishengir callback supplies
        # the exact total after lowering.
        metadata["sync_block_lock_layout"] = 1 << 32
        metadata["lock_init_val"] = 0
    # the mix mode is also encoded into metadata['name'] for runtime to distinguish
    metadata["mix_mode"] = re.search(MIX_MODE_REGEX, linalg).group(1)
    metadata["parallel_mode"] = re.search(PARALLEL_MODE_REGEX, linalg).group(1)
    metadata["kernel_name"] = re.search(KERNEL_NAME_REGEX, linalg).group(1)
    # Check the function load_binary in npu_driver.py.
    metadata["name"] = metadata["kernel_name"]
    # Parse all tensor kinds from arguments
    metadata["tensor_kinds"] = [int(kind) for _, kind in re.findall(TENSOR_KIND_REGEX, linalg)]
    # init the ub bits of triton kernel for inductor autotune using
    metadata["required_ub_bits"] = 0

    # Parse all bitcode paths
    bitcodes = re.findall(BITCODES_REGEX, linalg)
    metadata["bitcodes"] = [val for group in bitcodes for val in group if val]
    return linalg, metadata


def _parse_ttir_metadata(ttir: str, metadata: dict):
    """
    Parse TTIR to extract metadata required for NPU compilation.
    Extracts and updates the following fields in metadata:
      - kernel_name
      - shared (currently hardcoded)
    """
    # --- Regular expressions and examples ---
    # Example: tt.func @gather_sorted_kernel(%arg0: ...) -> gather_sorted_kernel
    KERNEL_NAME_REGEX = r"tt\.func\spublic\s+@(\w+)"

    # Example: %arg1: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32} -> ('1', '0')
    TENSOR_KIND_REGEX = r'%arg(\d+):[^,)]*?\{[^}]*?tt\.tensor_kind\s*=\s*([^:\s}]+)\s*:[^}]*?\}'

    # Note: Compiled Kernel requires to estimate size of shared memory to occupy
    # Currently, NPU backend does not limit on shared memory
    metadata["shared"] = 1
    metadata["profile_scratch_size"] = 0
    metadata["profile_scratch_align"] = 1
    # Note: Currently, for TTIR inputs, we only support vector kernels.
    metadata["mix_mode"] = "aiv"
    metadata["kernel_name"] = re.search(KERNEL_NAME_REGEX, ttir).group(1)
    metadata["name"] = metadata["kernel_name"]
    # Keep this as compiler-derived safety metadata.  In particular, do not
    # trust a caller-provided False value to override an unsafe TTIR pattern.
    metadata["has_auto_blockify_blacklist_op"] = bool(_get_auto_blockify_blacklist_reasons(ttir))
    # Parse all tensor kinds from arguments
    metadata["tensor_kinds"] = [int(kind) for _, kind in re.findall(TENSOR_KIND_REGEX, ttir)]
    return metadata


def get_common_bishengir_compile_options(metadata):
    bishengir_target = metadata['target'].arch
    if _is_a5_target_arch(bishengir_target):
        bishengir_target = "Ascend950"
    bishengir_target_opt = f"--target={bishengir_target}"
    return [bishengir_target_opt]


# Native controls exposed through NPUOptions. The native frontend owns the
# semantic contract between controls; this boundary validates types, CLI
# spelling and frontend availability only.
_NATIVE_COMPILER_OPTION_SPECS = {
    "enable_vf_operand_substitution": ("--enable-vf-operand-substitution", bool, None),
    "enable_fused_multiply_add": ("--enable-fused-multiply-add", bool, None),
    "enable_cvp_plan_analysis": ("--enable-cvp-plan-analysis", bool, None),
    "enable_cvp_rematerialization": ("--enable-cvp-rematerialization", bool, None),
    "enable_cvp_reduction_scaling": ("--enable-cvp-reduction-scaling", bool, None),
    "enable_cvp_reduction_major_layout": ("--enable-cvp-reduction-major-layout", bool, None),
    "enable_cvp_dense_operand": ("--enable-cvp-dense-operand", bool, None),
    "allow_cvp_sum_reassociation": ("--allow-cvp-sum-reassociation", bool, None),
    "cvp_stage_fusion": ("--cvp-stage-fusion", str, ("none", "reduce-exp-state")),
    "cvp_reduction_chains": ("--cvp-reduction-chains", int, (1, 2)),
    "enable_cvp_persistent_pipeline": ("--enable-cvp-persistent-pipeline", bool, None),
    "disable_cvp_loop_coalescing": ("--disable-cvp-loop-coalescing", bool, None),
    "enable_cvp_state_copy_forward": ("--enable-cvp-state-copy-forward", bool, None),
    "enable_cvp_final_output_forward": ("--enable-cvp-final-output-forward", bool, None),
    "enable_cvp_output_copy_forward": ("--enable-cvp-output-copy-forward", bool, None),
    "enable_cvp_scalar_input_forward": ("--enable-cvp-scalar-input-forward", bool, None),
    "cvp_persistent_pipeline_mode": ("--cvp-persistent-pipeline-mode", str, ("skew", )),
    "cvp_inner_unroll": ("--cvp-inner-unroll", int, (1, )),
    "cvp_invariant_cache_mode": ("--cvp-invariant-cache-mode", str, ("none", "cached", "auto")),
    "cvp_invariant_cache_consider_overlapping": ("--cvp-invariant-cache-consider-overlapping", bool, None),
    "enable_cvp_cube_banked_ready": ("--enable-cvp-cube-banked-ready", bool, None),
    "enable_cvp_cube_overlap": ("--enable-cvp-cube-overlap", bool, None),
    "enable_cvp_cube_derived_drain": ("--enable-cvp-cube-derived-drain", bool, None),
}

# These controls changed names with the versioned stage contract. Reject them
# before option filtering so an old spelling cannot silently disable a feature.
_RETIRED_CVP_OPTIONS = {
    'enable_cvp_attention_analysis': 'enable_cvp_plan_analysis',
    'enable_cvp_attention_score_rematerialization': 'enable_cvp_rematerialization',
    'enable_cvp_attention_max_scaling': 'enable_cvp_reduction_scaling',
    'enable_cvp_attention_key_major': 'enable_cvp_reduction_major_layout',
    'enable_cvp_attention_dense_p': 'enable_cvp_dense_operand',
    'allow_cvp_attention_sum_reassociation': 'allow_cvp_sum_reassociation',
    'cvp_attention_producer_fusion': 'cvp_stage_fusion',
    'cvp_attention_reduction_chains': 'cvp_reduction_chains',
    'enable_cvp_query_pipeline': 'enable_cvp_persistent_pipeline',
    'enable_cvp_query_state_copy_forward': 'enable_cvp_state_copy_forward',
    'enable_cvp_query_final_output_forward': 'enable_cvp_final_output_forward',
    'enable_cvp_query_output_copy_forward': 'enable_cvp_output_copy_forward',
    'enable_cvp_query_scalar_input_forward': 'enable_cvp_scalar_input_forward',
    'cvp_query_pipeline_mode': 'cvp_persistent_pipeline_mode',
    'cvp_query_key_unroll': 'cvp_inner_unroll',
}


def _reject_retired_cvp_options(options):
    for old_name, current_name in _RETIRED_CVP_OPTIONS.items():
        if old_name in options:
            raise ValueError(f"{old_name} was renamed to {current_name}; use the current option")


def _validate_native_compiler_options(options):
    _reject_retired_cvp_options(options)
    for name, (_flag, expected_type, choices) in _NATIVE_COMPILER_OPTION_SPECS.items():
        value = options.get(name)
        if value is None:
            continue
        type_name = {bool: "boolean", str: "string", int: "integer"}[expected_type]
        if type(value) is not expected_type:
            raise TypeError(f"{name} must be a {type_name} or None")
        if choices is not None and value not in choices:
            raise ValueError(f"{name} must be one of: {', '.join(map(str, choices))}, or None")


def _uses_native_compiler_options(options):
    return any(options.get(name) is not None for name in _NATIVE_COMPILER_OPTION_SPECS)


def _resolve_persistent_buffer_policy(options):
    """Protect tightly coupled buffers for the persistent stage pipeline."""
    value = options.get("disable_tightly_coupled_buffer_reuse")
    if value is not None and type(value) is not bool:
        raise TypeError("disable_tightly_coupled_buffer_reuse must be a boolean or None")
    if value is None:
        return options.get("enable_cvp_persistent_pipeline") is True
    return value


def _probe_compiler_help(compiler_path, env):
    try:
        result = subprocess.run([compiler_path, "--help"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        return None, None, error
    return result.returncode, result.stdout or "", None


def _advertises_compiler_option(help_text, flag):
    return re.search(r"(?m)^\s*" + re.escape(flag) + r"(?:[=\s]|$)", help_text) is not None


def _native_compiler_compile_options(metadata, compiler_path, env):
    _validate_native_compiler_options(metadata)
    requested = []

    vf_requested = metadata.get("enable_vf_operand_substitution")
    # The implicit DCVP setting predates capability probing. Keep its rc=3
    # safety fallback independent of checks for explicitly requested controls.
    implicit_vf = (vf_requested is None and metadata.get("enable_dynamic_cv_pipeline") is True
                   and _is_a5_target_arch(metadata.get("target_arch", metadata.get("arch", "")))
                   and not metadata.get("disable_vf_operand_substitution", False))
    if vf_requested and metadata.get("disable_vf_operand_substitution", False):
        raise ValueError("explicit VF operand substitution conflicts with the compiler safety disable")

    for name, (flag, _expected_type, _choices) in _NATIVE_COMPILER_OPTION_SPECS.items():
        value = metadata.get(name)
        if value is not None:
            requested.append((flag, value))

    returncode, help_text, help_error = _probe_compiler_help(compiler_path, env)
    options = []

    # This switch is optional even on CANN 9.2: packaged and source-built
    # frontends can differ. An absent or failed probe keeps frontend defaults.
    metaop_flag = "--enable-optimized-metaop"
    if help_error is None and returncode == 0 and _advertises_compiler_option(help_text, metaop_flag):
        options.append(f"{metaop_flag}={is_cann_version_at_least(9, 2, 0)}")

    if implicit_vf:
        options.append("--enable-vf-operand-substitution=True")
    if not requested:
        return options
    if help_error is not None:
        raise RuntimeError("cannot verify requested native NPU compiler options") from help_error
    if returncode != 0:
        raise RuntimeError("selected NPU compiler did not return a successful --help")
    for flag, value in requested:
        if not _advertises_compiler_option(help_text, flag):
            raise RuntimeError(f"selected NPU compiler does not support requested {flag}")
        options.append(f"{flag}={value}")
    return options


@functools.lru_cache()
def _supports_full_row_copy_inlining(compiler_path):
    try:
        result = subprocess.run([compiler_path, "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and "--enable-lib-call-no-inline" in result.stdout


def _full_row_copy_compile_options(metadata, compiler_path):
    # A shared noinline load helper loses constant-width specialization when
    # the masked tail also calls it. Scope this to compiler-versioned A5 SIMD
    # loads; other kernels retain the NPU compiler's default inlining policy.
    from triton.backends.ascend.utils import is_register_based_arch

    if (metadata.get("has_full_row_copy", False) and is_register_based_arch(metadata["target"].arch)
            and metadata.get("mix_mode") == "aiv" and metadata.get("parallel_mode") == "simd"
            and _supports_full_row_copy_inlining(compiler_path)):
        return ["--enable-lib-call-no-inline=false"]
    return []


def _masked_batch_compile_options(metadata):
    report = metadata.get("block_batching", {})
    if report.get("cv_lowering") not in CV_MASKED_BATCH_LOWERINGS:
        return []
    # Masked ND2NZ must retain the allocation's complete fractal footprint.
    # Its current batch libcall does not initialize extra fractal blocks when
    # trimming a rectangle shrinks that footprint (e.g. f32 K32 -> K23).
    # A vector-ND2NZ option alone does not fix this. Keep source masks and
    # require unchanged 32-byte padding quanta in both axes as well as the
    # allocation footprint. Physical 16-row NZ extents alone do not suffice
    # for transposed f32 K tails on the packaged batch-DMA implementation.
    if (not metadata["target"].arch.startswith("Ascend950")
            or report.get("guard", {}).get("require_same_fractal_bounds") is not True):
        return BatchDecline("CV_MASKED_BATCH_MEMORY_LOWERING_UNSUPPORTED", "npubin")
    report["cv_memory_lowering"] = "full_reduction_guard_v3"
    # Prepared TTIR restores the proof but not stage-local option mutations.
    # Resolve the default here for both fresh and restored frontend artifacts.
    if metadata.get("enable_hivm_batch_matmul") is None:
        metadata["enable_hivm_batch_matmul"] = True
    return []


def get_auto_bind_sub_block_option(metadata):
    # auto_tile_and_bind_subblock is read from the module.
    # enable_auto_bind_sub_block is set by the user and has a higher priority.
    enable_auto_bind_sub_block = metadata["enable_auto_bind_sub_block"]
    return (metadata["auto_tile_and_bind_subblock"]
            if enable_auto_bind_sub_block is None else enable_auto_bind_sub_block)


def _save_npuir_debug_output(stdout_bytes: bytes, stderr_bytes: bytes, tmpdir: str, metadata_hash: str):
    stdout = stdout_bytes.decode('utf-8', errors='replace') if stdout_bytes else ''
    stderr = stderr_bytes.decode('utf-8', errors='replace') if stderr_bytes else ''
    combined = stdout + stderr
    if not combined.strip():
        combined = "No output captured."
    output_path = os.path.join(tmpdir, "kernel.npuir.mlir")
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(combined)

    dump_manager = get_dump_manager(metadata_hash)
    dump_manager.put(Path(output_path).read_text(encoding='utf-8'), "kernel.npuir.mlir", binary=False)


def _run_vendor_npubin(cmd, env, opt, metadata, tmpdir, bin_path, *, cv_resources):
    from .block_batching_vendor import classify_vendor_failure, require_candidate_binary
    report = metadata.get("block_batching")
    try:
        result = subprocess.run(cmd, env=env, capture_output=True, check=True)
    except subprocess.CalledProcessError as error:
        if opt.debug:
            _save_npuir_debug_output(error.stdout, error.stderr, tmpdir, metadata["hash"])
        if report is not None:
            decline = classify_vendor_failure(error, report, opt, cv_resources=cv_resources)
            if decline is not None:
                return decline
        raise
    if opt.debug:
        _save_npuir_debug_output(result.stdout, result.stderr, tmpdir, metadata["hash"])
    if report is not None:
        require_candidate_binary(bin_path, result)
    return result


def _dump_kernel_binary(metadata_hash: str, bin_path: str):
    """Copy the compiled kernel object into the TRITON_DEBUG dump directory."""
    dump_manager = get_dump_manager(metadata_hash)
    dump_manager.put(Path(bin_path).read_bytes(), os.path.basename(bin_path), binary=True)


def _finish_batch_compilation(metadata, opt, npu_compiler_path, bin_path):
    if "block_batching" in metadata:
        if _batching_backend_revision(npu_compiler_path) != opt.block_batching_backend_revision:
            raise BatchCompileError("BACKEND_CHANGED_DURING_COMPILE", stage="npubin")
        decline = validate_compilation_result(metadata)
        if decline is not None:
            return decline
        metadata["block_batching_binary_sha256"] = hashlib.sha256(Path(bin_path).read_bytes()).hexdigest()
        metadata["block_batching_plan_sha256"] = metadata["block_batching"]["guard"]["plan_fingerprint"]
    return Path(bin_path).read_bytes()


def try_compile_with_config(linalg: str, ub_config: Dict[str, Any], metadata: dict, opt) -> Tuple[bool, str]:
    """
    Try to compile with given UB config, return (success, error_msg).
    If compilation fails due to UB overflow or other errors, returns (False, error_msg).
    If compilation succeeds, returns (True, "").
    """
    # Must import from ubtuner.py - this is the single source of truth
    from triton.backends.ascend.runtime.ubtuner import UB_TO_NPU_OPTION_MAP
    option_mapping = UB_TO_NPU_OPTION_MAP

    metadata = dict(metadata)

    for ub_key, meta_key in option_mapping.items():
        if ub_key in ub_config:
            metadata[meta_key] = ub_config[ub_key]

    # Choose compile function based on options
    if opt.compile_on_910_95:
        compile_func = linalg_to_bin_enable_npu_compile_910_95
    else:
        compile_func = linalg_to_bin_enable_npu_compile_A2_A3

    try:
        compiled = compile_func(linalg, metadata, opt)
        if isinstance(compiled, BatchDecline):
            return False, compiled.reason
        return (True, "")
    except subprocess.CalledProcessError as e:
        error_msg = e.stderr.decode('utf-8') if e.stderr else str(e)
        return (False, error_msg)
    except Exception as e:
        return (False, str(e))


def linalg_to_bin_enable_npu_compile_910_95(linalg: str, metadata, opt):
    linalg, metadata = _parse_linalg_metadata(linalg, metadata)
    _finalize_program_launch_policy(metadata, opt)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_file_name = "kernel.ttadapter.mlir"
        ttadapter_path = os.path.join(tmpdir, tmp_file_name)
        Path(ttadapter_path).write_text(linalg)
        bin_file = os.path.join(tmpdir, "kernel")
        if _check_bishengir_api_change():
            bin_file_with_ext = "kernel.o"
        else:
            bin_file_with_ext = "kernel_reloc.o"
        bin_path = os.path.join(tmpdir, bin_file_with_ext)
        callback_path = os.path.join(tmpdir, "libkernel.so")
        _compile_option_list = get_common_bishengir_compile_options(metadata)
        proton_metadata_path = None
        if metadata.get("proton_collection") == "perf_monitor":
            proton_metadata_path = Path(tmpdir) / "proton_metadata.json"
            _compile_option_list.append(f"--proton-metadata-output={proton_metadata_path}")

        multibuffer_mode = metadata.get("multibuffer_mode")
        if multibuffer_mode is not None:
            mode_arg = "[" + ",".join(f"({level},{count})" for level, count in multibuffer_mode) + "]"
            _compile_option_list.append(f"--multibuffer-mode={mode_arg}")

        multibuffer = metadata.get("multibuffer")
        num_stages = metadata.get("num_stages")

        if multibuffer is not None or num_stages is not None:
            multi_buffer_value = True
            if multibuffer is not None and not multibuffer:
                multi_buffer_value = False
            elif num_stages is not None and num_stages == 1:
                multi_buffer_value = False
            _compile_option_list += [
                f"--enable-auto-multi-buffer={multi_buffer_value}",
            ]

        vf_fusion_mode = metadata["vf_fusion_mode"]
        if vf_fusion_mode is not None:
            _compile_option_list += [
                f"--vf-fusion-mode={vf_fusion_mode}",
            ]

        enable_preload = metadata["enable_preload"]
        if enable_preload is not None:
            _compile_option_list += [
                f"--enable-preload={enable_preload}",
            ]

        disable_tightly_coupled_buffer_reuse = metadata["disable_tightly_coupled_buffer_reuse"]
        if disable_tightly_coupled_buffer_reuse:
            _compile_option_list += ["--disable-tightly-coupled-buffer-reuse"]

        _compile_option_list += [
            f"--enable-auto-bind-sub-block={get_auto_bind_sub_block_option(metadata)}",
        ]

        has_limit, aic, aiv = _compile_device_limit(opt)
        if _is_a5_target_arch(metadata["target"].arch) or has_limit:
            _compile_option_list += [
                f"--custom-aic-number={aic}",
            ]
            _compile_option_list += [
                f"--custom-aiv-number={aiv}",
            ]

        if force_disable_ffts(opt.target_arch):
            _compile_option_list += ["--disable-ffts"]
        if _is_ascend_sanitizer_enabled():
            _compile_option_list += ["--enable-sanitizer=true"]
        if not _is_debug_line_info_disabled():
            _compile_option_list += ["--enable-debug-info=true"]
        if _enable_msdebug():
            _compile_option_list += ["--enable-debug-variables=true"]
        if _enable_print_ub_bits():
            _compile_option_list += ["--enable-print-memory-allocated-size"]

        enable_hivm_auto_cv_balance = metadata["enable_hivm_auto_cv_balance"]
        if enable_hivm_auto_cv_balance is not None:
            _compile_option_list += \
                [f"--enable-hivm-auto-cv-balance={enable_hivm_auto_cv_balance}"]

        sync_solver = metadata["sync_solver"]
        if sync_solver is not None:
            _compile_option_list += \
                [f"--enable-hivm-graph-sync-solver={sync_solver}"]

        unit_flag = metadata["unit_flag"]
        if unit_flag is not None:
            _compile_option_list += \
                [f"--enable-hivm-unit-flag-sync={unit_flag}"]

        inject_barrier_all = metadata["inject_barrier_all"]
        if inject_barrier_all is not None:
            _compile_option_list += \
                [f"--enable-hivm-inject-barrier-all-sync={inject_barrier_all}"]

        inject_block_all = metadata["inject_block_all"]
        if inject_block_all is not None:
            _compile_option_list += \
                [f"--enable-hivm-inject-block-all-sync={inject_block_all}"]

        limit_auto_multi_buffer_only_for_local_buffer = metadata["limit_auto_multi_buffer_only_for_local_buffer"]
        if limit_auto_multi_buffer_only_for_local_buffer is not None:
            _compile_option_list += \
                [f"--limit-auto-multi-buffer-only-for-local-buffer={limit_auto_multi_buffer_only_for_local_buffer}"]

        set_workspace_multibuffer = metadata["set_workspace_multibuffer"]
        if set_workspace_multibuffer is not None:
            _compile_option_list += \
                [f"--set-workspace-multibuffer={set_workspace_multibuffer}"]

        auto_multi_buffer = metadata["limit_auto_multi_buffer_of_local_buffer"]
        if auto_multi_buffer is None:
            auto_multi_buffer = "no-limit"
        _compile_option_list += \
            [f"--limit-auto-multi-buffer-of-local-buffer={auto_multi_buffer}"]
        auto_multi_buffer_buffer = metadata["limit_auto_multi_buffer_buffer"]
        if auto_multi_buffer_buffer is not None:
            _compile_option_list += \
                [f"--limit-auto-multi-buffer-buffer={auto_multi_buffer_buffer}"]

        enable_mixed_cv = metadata["enable_mixed_cv"]
        if enable_mixed_cv is not None:
            _compile_option_list += \
                [f"--enable-mixed-cv={enable_mixed_cv}"]

        enable_flatten = metadata["enable_flatten"]
        if enable_flatten is not None:
            _compile_option_list += \
                [f"--enable-flatten={enable_flatten}"]

        enable_auto_vectorize_v2 = metadata["enable_auto_vectorize_v2"]
        if enable_auto_vectorize_v2 is not None:
            _compile_option_list += \
                [f"--enable-auto-vectorize-v2={enable_auto_vectorize_v2}"]
        auto_vectorize_v2_max_fused_ops_num = metadata["auto_vectorize_v2_max_fused_ops_num"]
        if auto_vectorize_v2_max_fused_ops_num is not None:
            _compile_option_list += \
                [f"--hfusion-max-fused-ops-in-auto-vectorize-v2={auto_vectorize_v2_max_fused_ops_num}"]
        prevec_max_fused_ops_num = metadata["prevec_max_fused_ops_num"]
        if prevec_max_fused_ops_num is not None:
            _compile_option_list += \
                [f"--hfusion-max-fused-elementwise-ops={prevec_max_fused_ops_num}"]

        disable_auto_inject_block_sync = metadata["disable_auto_inject_block_sync"]
        if disable_auto_inject_block_sync is not None:
            _compile_option_list += \
                [f"--disable-auto-inject-block-sync={disable_auto_inject_block_sync}"]

        bitcodes = metadata["bitcodes"]
        if bitcodes is not None:
            for bitcode in bitcodes:
                _compile_option_list += \
                    [f"--link-aicore-bitcode={bitcode}"]

        if metadata["auto_blockify_enabled"]:
            _compile_option_list += ["--enable-auto-blockify-loop"]
        npu_compiler_path, env = _get_npucompiler_path()
        _compile_option_list += _native_compiler_compile_options(metadata, npu_compiler_path, env)
        if npu_compiler_path.endswith("bishengir-compile"):
            _compile_option_list += [
                "--enable-hfusion-compile=true",
                "--enable-triton-kernel-compile=true",
            ]
            if metadata.get("parallel_mode") == "mix_simd_simt":
                num_warps = metadata.get("num_warps") or opt.num_warps
                _compile_option_list += [f"--num-warps={num_warps}"]
            if getattr(opt, "enable_tla_mode", False):
                _compile_option_list += ["--enable-tla-mode=true"]
            _compile_option_list += _full_row_copy_compile_options(metadata, npu_compiler_path)
            if "block_batching" in metadata:
                for option in batching_memory_compile_options(metadata, npu_compiler_path,
                                                              _supports_full_row_copy_inlining):
                    if option not in _compile_option_list:
                        _compile_option_list.append(option)
            if metadata.get("enable_vf_stack_limit"):
                _compile_option_list += ["--enable-vf-stack-limit"]
        bisheng_options = metadata["bisheng_options"]
        if bisheng_options is not None:
            _compile_option_list += [f"--append-bisheng-options={bisheng_options}"]
        if opt.debug:
            _compile_option_list += ["--mlir-print-ir-after-failure"]
            _compile_option_list += ["--mlir-print-stacktrace-on-diagnostic"]

        vf_merge_level = metadata["vf_merge_level"]
        if vf_merge_level is not None:
            _compile_option_list += [f"--enable-vf-merge-level={vf_merge_level}"]

        hfusion_enable_multiple_consumer_fusion = metadata["hfusion_enable_multiple_consumer_fusion"]
        if hfusion_enable_multiple_consumer_fusion is not None:
            _compile_option_list += [
                f"--hfusion-enable-multiple-consumer-fusion={hfusion_enable_multiple_consumer_fusion}"
            ]

        plan_memory_strategy = metadata["plan_memory_strategy"]
        if plan_memory_strategy is not None:
            _compile_option_list += [f"--plan-memory-strategy={plan_memory_strategy}"]

        if opt.debug:
            save_temps = _get_save_temps_dir(metadata["hash"])
            _compile_option_list += [f"--save-temps={save_temps}"]

        masked_options = _masked_batch_compile_options(metadata)
        if isinstance(masked_options, BatchDecline):
            return masked_options
        _compile_option_list += masked_options
        if npu_compiler_path.endswith("bishengir-compile") and metadata.get("enable_hivm_batch_matmul"):
            _compile_option_list += ["--enable-hivm-batch-matmul"]
        cmd_list = ([npu_compiler_path, ttadapter_path] + _compile_option_list + ["-o", bin_file])

        if opt.debug or knobs.autotuning.print:
            print_cmd_list = cmd_list.copy()
            print_cmd_list[1], print_cmd_list[-1] = _get_dump_paths(metadata["hash"], ttadapter_path, bin_path)
            print(f"[DEBUG] cmd_list: {shlex.join(print_cmd_list)}")

        ret = _run_vendor_npubin(cmd_list, env, opt, metadata, tmpdir, bin_path, cv_resources=True)
        if isinstance(ret, BatchDecline):
            return ret

        if proton_metadata_path is not None:
            metadata["proton_metadata"] = json.loads(proton_metadata_path.read_text(encoding="utf-8"))

        stdout_str = ret.stdout.decode('utf-8') if ret.stdout else ''
        match = re.search(r'UB\s+size\s*=\s*(\d+)\s*bits', stdout_str)
        if match:
            # get the ub bits of triton kernel from bisheng for inductor autotune using
            metadata["required_ub_bits"] = int(match.group(1))

        if not Path(bin_path).exists():
            error_msg = ret.stderr.decode('utf-8') if ret.stderr else ''
            print(f"[DEBUG] {bin_path} is not found")
            print(f"[DEBUG] Stderr:\n{error_msg}")
            raise subprocess.CalledProcessError(ret.returncode, cmd_list, ret.stdout, ret.stderr)

        if opt.debug:
            _dump_kernel_binary(metadata["hash"], bin_path)

        if Path(callback_path).is_file():
            __load_metadata_by_callback(callback_path, metadata)

        return _finish_batch_compilation(metadata, opt, npu_compiler_path, bin_path)


def linalg_to_bin_enable_npu_compile_A2_A3(linalg: str, metadata, opt):
    linalg, metadata = _parse_linalg_metadata(linalg, metadata)
    _finalize_program_launch_policy(metadata, opt)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_file_name = "kernel.ttadapter.mlir"
        ttadapter_path = os.path.join(tmpdir, tmp_file_name)
        Path(ttadapter_path).write_text(linalg)
        bin_file = os.path.join(tmpdir, "kernel")
        if _check_bishengir_api_change():
            bin_file_with_ext = "kernel.o"
        else:
            bin_file_with_ext = "kernel_reloc.o"
        if _check_bishengir_is_regbased():
            bishengir_hivm_opt = "--reg-based=true"
        else:
            bishengir_hivm_opt = "--enable-hivm-compile=true"
        bin_path = os.path.join(tmpdir, bin_file_with_ext)
        callback_path = os.path.join(tmpdir, "libkernel.so")
        _compile_option_list = [
            f"--target={opt.target_arch}",
        ]

        multibuffer_mode = metadata.get("multibuffer_mode")
        if multibuffer_mode is not None:
            mode_arg = "[" + ",".join(f"({level},{count})" for level, count in multibuffer_mode) + "]"
            _compile_option_list.append(f"--multibuffer-mode={mode_arg}")

        multibuffer = metadata.get("multibuffer")
        num_stages = metadata.get("num_stages")

        if multibuffer is not None or num_stages is not None:
            multi_buffer_value = True
            if multibuffer is not None and not multibuffer:
                multi_buffer_value = False
            elif num_stages is not None and num_stages == 1:
                multi_buffer_value = False
            _compile_option_list.append(f"--enable-auto-multi-buffer={multi_buffer_value}")

        enable_ubuf_saving = metadata["enable_ubuf_saving"]
        if enable_ubuf_saving is not None:
            _compile_option_list += [
                f"--enable-ubuf-saving={enable_ubuf_saving}",
            ]

        disable_size_align_for_cast = metadata["disable_size_align_for_cast"]
        if disable_size_align_for_cast is not None:
            _compile_option_list += [
                f"--disable-size-align-for-cast={disable_size_align_for_cast}",
            ]

        enable_preload = metadata["enable_preload"]
        if enable_preload is not None:
            _compile_option_list += [
                f"--enable-preload={enable_preload}",
            ]

        _compile_option_list += [
            f"--enable-auto-bind-sub-block={get_auto_bind_sub_block_option(metadata)}",
        ]

        if _is_ascend_sanitizer_enabled():
            _compile_option_list += ["--enable-sanitizer=true"]
        if not _is_debug_line_info_disabled():
            _compile_option_list += ["--enable-debug-info=true"]

        if _enable_print_ub_bits():
            _compile_option_list += ["--enable-print-memory-allocated-size"]

        if _enable_dump_memory_info():
            _compile_option_list += ["--enable-memory-display=true"]

        if _enable_msdebug():
            _compile_option_list += ["--enable-debug-variables=true"]

        enable_hivm_auto_cv_balance = metadata["enable_hivm_auto_cv_balance"]
        if enable_hivm_auto_cv_balance is not None:
            _compile_option_list += \
                [f"--enable-hivm-auto-cv-balance={enable_hivm_auto_cv_balance}"]

        sync_solver = metadata["sync_solver"]
        if sync_solver is not None:
            _compile_option_list += [
                f"--enable-hivm-graph-sync-solver={sync_solver}",
                f"--enable-hivm-cross-core-gss={sync_solver}",
            ]

        unit_flag = metadata["unit_flag"]
        if unit_flag is not None:
            _compile_option_list += \
                [f"--enable-hivm-unit-flag-sync={unit_flag}"]

        enable_flatten = metadata["enable_flatten"]
        if enable_flatten is not None:
            _compile_option_list += \
                [f"--enable-flatten={enable_flatten}"]

        enable_auto_vectorize_v2 = metadata["enable_auto_vectorize_v2"]
        if enable_auto_vectorize_v2 is not None:
            _compile_option_list += \
                [f"--enable-auto-vectorize-v2={enable_auto_vectorize_v2}"]

        inject_barrier_all = metadata["inject_barrier_all"]
        if inject_barrier_all is not None:
            _compile_option_list += \
                [f"--enable-hivm-inject-barrier-all-sync={inject_barrier_all}"]

        inject_block_all = metadata["inject_block_all"]
        if inject_block_all is not None:
            _compile_option_list += \
                [f"--enable-hivm-inject-block-all-sync={inject_block_all}"]

        limit_auto_multi_buffer_only_for_local_buffer = metadata["limit_auto_multi_buffer_only_for_local_buffer"]
        if limit_auto_multi_buffer_only_for_local_buffer is not None:
            _compile_option_list += \
                [f"--limit-auto-multi-buffer-only-for-local-buffer={limit_auto_multi_buffer_only_for_local_buffer}"]

        set_workspace_multibuffer = metadata["set_workspace_multibuffer"]
        if set_workspace_multibuffer is not None:
            _compile_option_list += \
                [f"--set-workspace-multibuffer={set_workspace_multibuffer}"]

        tile_mix_vector_loop = metadata["tile_mix_vector_loop"]
        if tile_mix_vector_loop is not None:
            _compile_option_list += \
                [f"--tile-mix-vector-loop={tile_mix_vector_loop}"]

        tile_mix_cube_loop = metadata["tile_mix_cube_loop"]
        if tile_mix_cube_loop is not None:
            _compile_option_list += \
                [f"--tile-mix-cube-loop={tile_mix_cube_loop}"]

        auto_multi_buffer = metadata["limit_auto_multi_buffer_of_local_buffer"]
        if auto_multi_buffer is not None:
            _compile_option_list += \
                [f"--limit-auto-multi-buffer-of-local-buffer={auto_multi_buffer}"]

        disable_auto_inject_block_sync = metadata["disable_auto_inject_block_sync"]
        if disable_auto_inject_block_sync is not None:
            _compile_option_list += \
                [f"--disable-auto-inject-block-sync={disable_auto_inject_block_sync}"]

        bitcodes = metadata["bitcodes"]
        if bitcodes is not None:
            for bitcode in bitcodes:
                _compile_option_list += \
                    [f"--link-aicore-bitcode={bitcode}"]

        _compile_option_list += [f"--link-aicore-bitcode={get_libdevice(opt.target_arch)}"]

        if metadata["auto_blockify_enabled"]:
            _compile_option_list += ["--enable-auto-blockify-loop"]
        npu_compiler_path, env = _get_npucompiler_path()
        _compile_option_list += _native_compiler_compile_options(metadata, npu_compiler_path, env)
        if npu_compiler_path.endswith("bishengir-compile"):
            _compile_option_list += [
                "--enable-hfusion-compile=true",
                bishengir_hivm_opt,
                "--enable-triton-kernel-compile=true",
            ]

        if opt.debug:
            _compile_option_list += ["--mlir-print-ir-after-failure"]
            _compile_option_list += ["--mlir-print-stacktrace-on-diagnostic"]

        if opt.debug:
            save_temps = _get_save_temps_dir(metadata["hash"])
            _compile_option_list += [f"--save-temps={save_temps}"]

        masked_options = _masked_batch_compile_options(metadata)
        if isinstance(masked_options, BatchDecline):
            return masked_options
        _compile_option_list += masked_options
        if metadata.get("enable_hivm_batch_matmul"):
            _compile_option_list += ["--enable-hivm-batch-matmul"]

        cmd_list = ([npu_compiler_path, ttadapter_path] + _compile_option_list + ["-o", bin_file])

        if opt.debug or knobs.autotuning.print:
            print_cmd_list = cmd_list.copy()
            print_cmd_list[1], print_cmd_list[-1] = _get_dump_paths(metadata["hash"], ttadapter_path, bin_path)
            print(f"[DEBUG] cmd_list: {shlex.join(print_cmd_list)}")

        ret = _run_vendor_npubin(cmd_list, env, opt, metadata, tmpdir, bin_path, cv_resources=True)
        if isinstance(ret, BatchDecline):
            return ret

        stdout_str = ret.stdout.decode('utf-8') if ret.stdout else ''
        match = re.search(r'UB\s+size\s*=\s*(\d+)\s*bits', stdout_str)
        if match:
            metadata["required_ub_bits"] = int(match.group(1))

        if not Path(bin_path).exists():
            error_msg = ret.stderr.decode('utf-8') if ret.stderr else ''
            print(f"[DEBUG] {bin_path} is not found")
            print(f"[DEBUG] Stderr:\n{error_msg}")
            raise subprocess.CalledProcessError(ret.returncode, cmd_list, ret.stdout, ret.stderr)

        if opt.debug:
            _dump_kernel_binary(metadata["hash"], bin_path)

        if Path(callback_path).is_file():
            __load_metadata_by_callback(callback_path, metadata)

        return _finish_batch_compilation(metadata, opt, npu_compiler_path, bin_path)


def get_libdevice(arch: str):
    if not isinstance(arch, str):
        raise ValueError(f"unsupported Ascend architecture for libdevice: {arch!r}")

    if arch.startswith(("Ascend910_96", "Ascend960")):
        filename = "libdevice.9201.bc"
    elif arch.startswith(("Ascend910_95", "Ascend950")):
        filename = "libdevice.10.bc"
    elif arch.startswith(("Ascend910B", "Ascend910_93")):
        filename = "libdevice.220.bc"
    else:
        raise ValueError(f"unsupported Ascend architecture for libdevice: {arch!r}")

    current = os.path.dirname(__file__)
    return os.path.join(current, "lib", filename)


def _is_register_based_target_arch(arch: str) -> bool:
    """Delegate to the arch table in utils.

    Imported lazily to avoid an import cycle: ``utils`` is imported during
    backend registration and still loading when this module is first pulled
    in, so the helper is not yet bound at import time.
    """
    from triton.backends.ascend.utils import is_register_based_arch
    return is_register_based_arch(arch)


def _is_a5_target_arch(arch: str) -> bool:
    return isinstance(arch, str) and arch.startswith(("Ascend910_95", "Ascend950"))


def _get_libdevice_compile_state() -> bool:
    return bool(os.getenv("TRITON_ENABLE_LIBDEVICE", False))


_CANONICAL_COMPILE_MODES = ("simd", "simd_simt_template", "simt_only")
_COMPILE_MODE_ALIASES = {
    "unstructured_in_simt": "simd_simt_template",
}


def _normalize_compile_mode(compile_mode, arch: str) -> str:
    """Validate and canonicalize the public compile-mode contract.

    ``simd_simt_template`` is the portable default: it retains the ordinary
    SIMD pipeline on A2/A3 and enables the existing template-SIMT subpaths on
    Ascend 950.  ``unstructured_in_simt`` is an equivalent spelling of that mode.
    Pure-SIMT remains an Ascend 950-only explicit compile mode.
    """
    if not isinstance(compile_mode, str):
        raise ValueError("compile_mode must be a string; expected one of: " + ", ".join(_CANONICAL_COMPILE_MODES))

    canonical_mode = _COMPILE_MODE_ALIASES.get(compile_mode, compile_mode)
    if canonical_mode not in _CANONICAL_COMPILE_MODES:
        raise ValueError(f"invalid compile_mode={compile_mode!r}; expected one of: " +
                         ", ".join(_CANONICAL_COMPILE_MODES))

    if canonical_mode == "simt_only" and not _is_register_based_target_arch(arch):
        raise ValueError('compile_mode="simt_only" is supported only on Ascend 950/960 targets.')
    return canonical_mode


@dataclass(frozen=True)
class NPUOptions:
    debug: bool = False
    sanitize_overflow: bool = True
    # Backend-only construction input.  AscendBackend.parse_options injects
    # GPUTarget.arch and never forwards a user-supplied compile option.
    arch: InitVar[str] = ""
    rule_mask: InitVar[int] = DEFAULT_GRAPH_OPTIMIZATION_RULE_MASK
    # This becomes compiler metadata, so its name must also be valid for the
    # namedtuple constructed by CompiledKernel on Python 3.10.
    target_arch: str = field(init=False, repr=False)

    cluster_dims: tuple = (1, 1, 1)
    num_warps: int = 32
    num_ctas: int = 1
    # Keep an omitted stage count distinct from an explicit mode.
    num_stages: Optional[int] = None
    # Ascend threads-per-warp is a backend capability, not a compile option.
    warp_size: int = field(default=32, init=False)
    ir_override: Optional[str] = None  # filename of a user-defined IR (*.{ttir|ttadapter|npubin})

    # Deprecated constructor-only compatibility input.  The supplied value is
    # ignored and replaced with the lowering selector derived from GPUTarget.arch.
    compile_on_910_95: Optional[bool] = field(default=None, repr=False, kw_only=True)
    enable_warp_specialization: bool = False
    enable_persistent: bool = False
    optimize_epilogue: bool = False
    enable_fp_fusion: bool = True
    launch_cooperative_grid: bool = False
    backend_name: str = 'cann'
    instrumentation_mode: str = ""
    # Proton profile scratch bytes per block; 0 (default) keeps the
    # driver-side profile scratch path inert.
    profile_scratch_size: int = 0
    enable_graph_optimize: bool = True
    block_auto_contract: Optional[str] = None
    # Parent-resolved (architecture, graph core count, effective core limit,
    # SIMT stack bytes). Included in the normal option hash and worker request.
    block_compile_context: Optional[Tuple] = None
    # JIT launches inject "auto" when omitted. This internal default also
    # serves direct compilation without a launch contract, which uses F1.
    block_batching_factor: Union[int, str] = 1
    block_batching_axis: int = -1
    # Original launch extents, including resolved callable grids for automatic
    # axis selection. This compile option distinguishes cached axis choices when
    # runtime grid dimensions change. VV permits partial final groups.
    block_batching_grid: Tuple[int] = None
    block_batching_layout: str = "auto"
    block_batching_implementation: int = field(default=IMPLEMENTATION_VERSION, init=False)
    block_batching_backend_revision: str = field(default="", init=False)
    supported_fp8_dtypes: Tuple[str] = ("fp8e5", "fp8e4b15", "fp8e4nv", "fp8e4b8", "fp8e5b16")
    deprecated_fp8_dtypes: Tuple[str] = ()
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    vf_merge_level: int = 1
    default_dot_input_precision: str = "ieee"
    allowed_dot_input_precisions: Tuple[str] = ("ieee", "hf32")
    max_num_imprecise_acc_default: int = 0
    extern_libs: dict = None
    # Backend-managed BiSheng arguments. Keep the name discoverable so legacy
    # launch keywords are accepted, but never forward a user-supplied value.
    bisheng_options: Optional[str] = field(default=None, init=False)
    multibuffer: bool = True
    # Public dictionaries are stored as sorted pairs for hashing and JSON caches.
    multibuffer_mode: Optional[Union[Dict[str, int], Tuple[Tuple[str, int], ...]]] = None
    vf_fusion_mode: str = None
    enable_ubuf_saving: bool = None
    disable_size_align_for_cast: bool = None
    enable_preload: bool = None
    enable_auto_bind_sub_block: bool = None
    disable_tightly_coupled_buffer_reuse: Optional[bool] = None
    enable_hivm_auto_cv_balance: bool = None
    # None selects batch MMA only for proved full A5 block-batching tiles.
    # True retains the explicit masked path; False retains the legacy lowering.
    enable_hivm_batch_matmul: Optional[bool] = None
    # Only takes effect on the Ascend 950 non-pure-SIMT BiShengIR compilation path.
    enable_vf_stack_limit: bool = False
    sync_solver: bool = None
    unit_flag: bool = None
    enable_flatten: bool = None
    enable_auto_vectorize_v2: bool = None
    auto_vectorize_v2_max_fused_ops_num: int = None
    prevec_max_fused_ops_num: int = None
    inject_barrier_all: bool = None
    inject_block_all: bool = None
    limit_auto_multi_buffer_only_for_local_buffer: bool = None
    limit_auto_multi_buffer_of_local_buffer: str = None
    limit_auto_multi_buffer_buffer: str = None
    set_workspace_multibuffer: int = None
    tile_mix_vector_loop: int = None
    tile_mix_cube_loop: int = None
    disable_auto_inject_block_sync: bool = None
    enable_mixed_cv: bool = None
    enable_dynamic_cv_pipeline: bool = None
    enable_outer_main_loop: bool = False
    enable_tla_mode: bool = field(default=False, init=False)
    # None preserves the existing compiler defaults and DCVP-derived VF policy.
    # FMA permission is independent of reduction-tree reassociation.
    enable_vf_operand_substitution: Optional[bool] = None
    enable_fused_multiply_add: Optional[bool] = None
    enable_cvp_plan_analysis: Optional[bool] = None
    enable_cvp_rematerialization: Optional[bool] = None
    enable_cvp_reduction_scaling: Optional[bool] = None
    enable_cvp_reduction_major_layout: Optional[bool] = None
    enable_cvp_persistent_pipeline: Optional[bool] = None
    disable_cvp_loop_coalescing: Optional[bool] = None
    enable_cvp_state_copy_forward: Optional[bool] = None
    enable_cvp_final_output_forward: Optional[bool] = None
    enable_cvp_output_copy_forward: Optional[bool] = None
    enable_cvp_scalar_input_forward: Optional[bool] = None
    cvp_persistent_pipeline_mode: Optional[str] = None
    cvp_inner_unroll: Optional[int] = None
    cvp_invariant_cache_mode: Optional[str] = None
    cvp_invariant_cache_consider_overlapping: Optional[bool] = None
    enable_cvp_cube_banked_ready: Optional[bool] = None
    enable_cvp_cube_overlap: Optional[bool] = None
    enable_cvp_cube_derived_drain: Optional[bool] = None
    enable_cvp_dense_operand: Optional[bool] = None
    cvp_stage_fusion: Optional[str] = None
    cvp_reduction_chains: Optional[int] = None
    allow_cvp_sum_reassociation: Optional[bool] = None
    enable_cube_block_merge: bool = False
    hfusion_enable_multiple_consumer_fusion: bool = None
    buf_slot_num_of_veccore: int = None
    buf_slot_num_of_crosscore: int = None
    buf_slot_num_of_gm: int = None

    # plan memory strategy: "default" (default) or "largest-first"
    plan_memory_strategy: str = None
    # Internal launch metadata.  The mode is initially derived from
    # compile_mode, then replaced with the mode emitted by TritonToLinalg.
    parallel_mode: str = field(default="simd", init=False)
    # Internal pure-SIMT state, derived from the effective lowering mode.
    is_pure_simt: bool = field(default=False, init=False)
    # Only takes effect on the pure-SIMT path.
    shared_mem_dynamic_size: int = None
    # Ascend 950 pure-SIMT-only option passed as -simt-optimization-mode
    # to bishengir-compile. Its value grammar belongs to the toolchain.
    # Individual digits are passed to various passes to control behavior,
    # and are parsed right-to-left.
    # For example, a value of 101 is interpreted as 0000101.
    # If left as 0, bishengir-compile sets this to 900101
    simt_optimization_mode: int = 0000000
    # Canonical modes: SIMD (D), SIMD with template-SIMT (P), and pure-SIMT
    # (T). ``unstructured_in_simt`` is an equivalent P spelling.
    compile_mode: str = "simd_simt_template"
    # disable simt fma optimization to get high precision
    disable_fma: bool = False

    # superblocking factor
    superblock_factor: int = 1

    # ChunkCoalescing: number of tiles along the outermost grid axis.
    # Auto-injected from static grid tuples; enables safe coalescing for
    # unmasked kernels whose grid dims are compile-time known.
    grid_num_tiles: int = None

    # Force an explicit restoring transpose for ordinary loads on compile_on_910_95 targets.
    force_explicit_load_transpose: bool = False

    # Deprecated names remain visible to callers that use parse_options({})
    # to distinguish compile options from kernel arguments. Their public
    # values are ignored (or routed to canonical options) before construction.
    add_auto_scheduling: bool = field(default=False, init=False)
    allow_fp8e4nv: bool = field(default=False, init=False)
    auto_blockify_size: int = field(default=1, init=False)
    auto_tile_and_bind_subblock: bool = field(default=True, init=False)
    code_motion: Optional[bool] = field(default=None, init=False)
    enable_auto_blockify: Optional[bool] = field(default=None, init=False)
    enable_bishengir_simt_optimization: int = field(default=0, init=False)
    enable_buffer_insert_optimization: bool = field(default=True, init=False)
    enable_cce_vf_auto_sync: Optional[bool] = field(default=None, init=False)
    enable_cce_vf_remove_membar: Optional[bool] = field(default=None, init=False)
    enable_cross_if_fusion: bool = field(default=False, init=False)
    enable_drop_unit_dims: Optional[bool] = field(default=None, init=False)
    enable_linearize: Optional[bool] = field(default=None, init=False)
    enable_mask_fallback_conversion: bool = field(default=False, init=False)
    enable_nd2nz_on_vector: bool = field(default=False, init=False)
    enable_select_analysis: bool = field(default=True, init=False)
    enable_simt_reorder_instruction: bool = field(default=False, init=False)
    enable_sync_block_lock: Optional[bool] = field(default=None, init=False)
    enable_ub_refine_opt: bool = field(default=False, init=False)
    enable_vf_fusion: Optional[bool] = field(default=None, init=False)
    force_simt_only: bool = field(default=False, init=False)
    force_simt_template: bool = field(default=False, init=False)
    graph_optimize_emit_remarks: bool = field(default=False, init=False)
    graph_optimize_max_rewrites_per_function: int = field(default=64, init=False)
    graph_optimize_rule_mask: int = field(default=DEFAULT_GRAPH_OPTIMIZATION_RULE_MASK, init=False)
    graph_optimize_ub_capacity_bytes: Optional[int] = field(default=None, init=False)
    has_auto_blockify_blacklist_op: Optional[bool] = field(default=None, init=False)
    inter_cache_num: Optional[int] = field(default=None, init=False)
    intra_cache_num: Optional[int] = field(default=None, init=False)
    kernel_name: str = field(default="triton_", init=False)
    llvm_version: int = field(default=15, init=False)
    load_cache_num: Optional[int] = field(default=None, init=False)
    mix_mode: str = field(default="", init=False)
    ops_reorder: Optional[bool] = field(default=None, init=False)
    optimize_dynamic_offset: bool = field(default=False, init=False)
    simt_reorder_instruction: bool = field(default=False, init=False)
    storage_align: Optional[bool] = field(default=None, init=False)
    stream: Optional[int] = field(default=None, init=False)
    use_bytecode: bool = field(default=False, init=False)

    def __post_init__(self, arch, rule_mask):
        BatchRequest(1 if self.block_batching_factor == "auto" else self.block_batching_factor,
                     self.block_batching_axis)
        if self.block_batching_grid is not None:
            grid = tuple(self.block_batching_grid)
            if len(grid) != 3 or any(type(x) is not int or x < 1 for x in grid):
                raise ValueError("block_batching_grid must be three positive integers")
            object.__setattr__(self, "block_batching_grid", grid)
        if self.block_batching_layout not in ("auto", "semantic_only"):
            raise ValueError("block_batching_layout must be auto or semantic_only")
        if self.block_batching_factor == 1:
            object.__setattr__(self, "block_batching_layout", "semantic_only")
        if self.block_batching_factor == "auto" or self.block_batching_factor > 1:
            compiler_path, _ = _get_npucompiler_path()
            object.__setattr__(self, "block_batching_backend_revision", _batching_backend_revision(compiler_path))
        from triton.backends.ascend import _apply_ascend_patch

        if self.ir_override and self.ir_override.endswith((".mlirbc", ".bcmlir")):
            raise ValueError(
                "The .mlirbc and .bcmlir stages have been removed; use BishengIR text with the .ttadapter extension")
        _apply_ascend_patch()
        object.__setattr__(self, "target_arch", arch)
        if arch:
            object.__setattr__(
                self,
                "bisheng_options",
                "-cce-link-aicore-ll-module " + get_libdevice(arch),
            )
        # Plain init=False defaults live on the class. Materialize them in
        # the instance because both Inductor and JIT inspect options.__dict__.
        for name, option_field in self.__dataclass_fields__.items():
            if not option_field.init and name not in self.__dict__:
                object.__setattr__(self, name, option_field.default)
        # Keep the legacy name discoverable while its property and all
        # compiler decisions continue to use the injected target architecture.
        self.__dict__["arch"] = arch
        object.__setattr__(self, "multibuffer_mode", _multibuffer_mode_to_tuple(self.multibuffer_mode))
        if self.multibuffer_mode is not None and self.num_stages is not None:
            raise ValueError("num_stages and multibuffer_mode cannot be specified together")
        if self.multibuffer_mode is None and self.num_stages is None:
            object.__setattr__(self, "num_stages", 2)
        if self.compile_on_910_95 is not None:
            _warn_deprecated_npu_option("compile_on_910_95")
        object.__setattr__(
            self,
            "compile_on_910_95",
            _is_register_based_target_arch(arch),
        )
        if not self.compile_on_910_95:
            object.__setattr__(self, "force_explicit_load_transpose", False)
        try:
            normalized_rule_mask = normalize_graph_optimization_rule_mask(rule_mask)
        except ProgramGridContractError as error:
            raise ValueError(f"invalid GraphOptimize rule_mask: {error}") from error
        if normalized_rule_mask != DEFAULT_GRAPH_OPTIMIZATION_RULE_MASK:
            object.__setattr__(self, "rule_mask", normalized_rule_mask)

        compile_mode = str(_normalize_compile_mode(self.compile_mode, arch))
        object.__setattr__(self, "compile_mode", compile_mode)

        if compile_mode == "simt_only":
            object.__setattr__(self, "is_pure_simt", True)
            object.__setattr__(self, "parallel_mode", "simt")
        else:
            object.__setattr__(self, "parallel_mode", "simd")

        _validate_native_compiler_options(self.__dict__)
        if self.disable_fma and self.enable_fused_multiply_add:
            warnings.warn("disable_fma=True takes priority over enable_fused_multiply_add=True", stacklevel=2)
            object.__setattr__(self, "enable_fused_multiply_add", False)
        object.__setattr__(self, "disable_tightly_coupled_buffer_reuse",
                           _resolve_persistent_buffer_policy(self.__dict__))
        if _uses_native_compiler_options(self.__dict__) and (not _is_a5_target_arch(arch) or self.is_pure_simt):
            raise ValueError("native compiler controls require an Ascend 950/910_95 SIMD compilation")

        if self.is_pure_simt:
            if self.shared_mem_dynamic_size is None:
                object.__setattr__(self, "shared_mem_dynamic_size", 122880)
        else:
            object.__setattr__(self, "shared_mem_dynamic_size", 221184)

        if self.block_compile_context is not None:
            arch, cores, limit, stack = self.block_compile_context
            if arch != self.target_arch or (cores is not None and (type(cores) is not int or cores < 0)):
                raise ValueError("invalid block compilation architecture/core count")
            if self.enable_graph_optimize and cores is None:
                raise ValueError("block compilation requires a graph core count")
            if limit is not None:
                limited, aic, aiv = limit
                if type(limited) is not bool or any(type(n) is not int or n <= 0 for n in (aic, aiv)):
                    raise ValueError("invalid block compilation device limit")
                limit = tuple(limit)
            if self.compile_on_910_95 and limit is None:
                raise ValueError("block compilation requires effective device limits")
            if stack is not None and (type(stack) is not int or stack <= 0):
                raise ValueError("invalid block compilation SIMT stack size")
            if self.is_pure_simt and stack is None:
                raise ValueError("block compilation requires a SIMT stack size")
            object.__setattr__(self, "block_compile_context", (arch, cores, limit, stack))

    def hash(self):
        key = "_".join([f"{name}-{val}" for name, val in self.__dict__.items()])
        key = "_".join([key, get_cann_version_file_hash()])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _get_npu_options_arch(options: NPUOptions) -> str:
    """Expose the injected target to the established lowering builder API.

    ``arch`` is an ``InitVar`` rather than a user compile option. Its legacy
    name is also serialized for option discovery, while this view always
    returns the target injected by ``AscendBackend.parse_options``.
    """
    return options.target_arch


NPUOptions.arch = property(_get_npu_options_arch)


def _get_compile_on_register_based(options) -> bool:
    """Modern accessor for the register-based (A5/A6) compile pipeline."""
    from triton.backends.ascend.utils import is_register_based_arch
    return is_register_based_arch(options.target_arch)


NPUOptions.compile_on_register_based = property(_get_compile_on_register_based)

_INTERNAL_NPU_OPTION_MARKERS = frozenset({
    "target_arch",
    "compile_on_910_95",
    "parallel_mode",
    "is_pure_simt",
})


def _is_internal_npu_options(options, target_arch: str) -> bool:
    """Recognize an NPUOptions metadata round trip by backend-only fields."""
    return (_INTERNAL_NPU_OPTION_MARKERS <= options.keys() and options.get("target_arch") == target_arch
            and options.get("compile_on_910_95") == _is_register_based_target_arch(target_arch))


def _normalize_bishengir_simt_optimization_for_context(options: NPUOptions, raw_options) -> None:
    """Restrict the vendor SIMT optimization switch to its Ascend 950 pure-SIMT path."""
    option_name = "simt_optimization_mode"
    if option_name not in raw_options:
        return

    if _is_register_based_target_arch(options.target_arch) and options.is_pure_simt:
        # The BiShengIR toolchain owns the option's value grammar; keep the
        # Python boundary free of numeric or range validation.
        return

    warnings.warn(
        "simt_optimization_mode only takes effect for Ascend 950 "
        "pure-SIMT compilation; ignoring the explicit value.",
        UserWarning,
        stacklevel=3,
    )
    object.__setattr__(options, option_name, 0)


def ttir_to_npubin(mod, metadata, opt):
    _export_program_grid_metadata(mod, metadata, require_row_contract=True)
    ttir_code = _serialize_module(mod, opt)
    metadata = _parse_ttir_metadata(ttir_code, metadata)
    _finalize_program_launch_policy(metadata, opt)

    with tempfile.TemporaryDirectory() as tmpdir:
        # prepare input
        src_path = os.path.join(tmpdir, "kernel.ttir.mlir")
        Path(src_path).write_text(ttir_code)
        # prepare output
        bin_file = os.path.join(tmpdir, "kernel")
        bin_path = os.path.join(tmpdir, "kernel.o")
        # build compile options
        _compile_option_list = get_common_bishengir_compile_options(metadata)
        if opt.is_pure_simt:
            if _is_ascend_sanitizer_enabled():
                _compile_option_list += ["--enable-sanitizer=true"]
            if not _is_debug_line_info_disabled():
                _compile_option_list += ["--enable-debug-info=true"]
            if _enable_msdebug():
                _compile_option_list += ["--enable-debug-variables=true"]
            _compile_option_list += ["--enable-hivm-compile=false"]
            _compile_option_list += ["--enable-triton-ir-compile"]
            _compile_option_list += ["--pure-simt"]
            _compile_option_list += [f"--num-warps={opt.num_warps}"]
            _compile_option_list += [f"--threads-per-warp={opt.warp_size}"]
            if opt.simt_optimization_mode != 0000000:
                _compile_option_list += [f"--simt-optimization-mode={opt.simt_optimization_mode}"]
            context = getattr(opt, "block_compile_context", None)
            stack = context[3] if context is not None else get_simt_stack_limit()
            _compile_option_list += [f"--simt-stack-limit={stack}"]
            if opt.shared_mem_dynamic_size is not None:
                _compile_option_list += [f"--shared-mem-dynamic-size={opt.shared_mem_dynamic_size}"]
            if opt.disable_fma:
                _compile_option_list += [f"--disable-fma"]
            if opt.compile_on_910_95:
                has_limit, aic, aiv = _compile_device_limit(opt)
                if _is_a5_target_arch(metadata["target"].arch) or has_limit:
                    _compile_option_list += [
                        f"--custom-aic-number={aic}",
                        f"--custom-aiv-number={aiv}",
                    ]

            bisheng_options = metadata["bisheng_options"]
            if bisheng_options is not None:
                _compile_option_list += [f"--append-bisheng-options={bisheng_options}"]

            if _is_auto_map_parallel_blocks_enabled() and not metadata.get("row_coalescing_applied", False):
                _compile_option_list += ["--enable-auto-blockify-loop"]
                if opt.superblock_factor > 1:
                    _compile_option_list += [f"--super-block-factor={opt.superblock_factor}"]

        npu_compiler_path, env = _get_npucompiler_path()
        cmd_list = ([npu_compiler_path, src_path] + _compile_option_list + ["-o", bin_file])
        ret = subprocess.run(cmd_list, env=env, capture_output=True, check=True)
        if not Path(bin_path).exists():
            error_msg = ret.stderr.decode('utf-8')
            print(f"[DEBUG] {bin_path} is not found")
            print(f"[DEBUG] Stderr:\n{error_msg}")
            raise subprocess.CalledProcessError(ret.returncode, cmd_list, ret.stdout, ret.stderr)
        return Path(bin_path).read_bytes()


def get_simt_stack_limit():
    # simt_stack_limit resolution precedence:
    #  1. torch_npu's acl_default.json "StackSize":{"simt_stack_size":N}.
    #  2. The kernel-time default simt_stack_limit=1152.
    _simt_stack_limit = 1152
    try:
        import importlib.util
        import sys
        package = sys.modules.get("torch_npu")
        origin = package.__file__ if package is not None else importlib.util.find_spec("torch_npu").origin
        torch_npu_basic_path = os.path.dirname(origin)
        _acl_cfg_path = os.path.join(torch_npu_basic_path, "acl_default.json")
        with open(_acl_cfg_path, "r") as f:
            _acl_cfg = json.load(f)
        _cfg_stack = _acl_cfg.get("StackSize", {}).get("simt_stack_size", None)
        if isinstance(_cfg_stack, int) and not isinstance(_cfg_stack, bool) and _cfg_stack > 0:
            _simt_stack_limit = _cfg_stack
    except Exception as e:
        print(f"[DEBUG] read acl_default.json failed: {e}")
    return _simt_stack_limit


class AscendBackend(BaseBackend):
    # Set by proton's InstrumentationHook; mirrors CUDABackend.instrumentation.
    instrumentation = None

    @staticmethod
    def get_jit_reuse_handler():
        # Reuse the existing backend continuation; batching owns its launch
        # hints and leaves the common JIT and reuse implementation unchanged.
        from .block_batching import get_launch_handler

        return get_launch_handler()

    @staticmethod
    def get_exact_request_scope():
        from .reuse.context import exact_request_scope

        return exact_request_scope()

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == "npu"

    @staticmethod
    def use_alignment_specialization(options: dict) -> bool:
        # The binder runs before parse_options. Normalize its option copy so
        # legacy selectors affect alignment specialization and the cache key.
        normalized = _remove_deprecated_npu_options(options, in_place=True)
        return normalized.get("compile_mode", NPUOptions.compile_mode) == "simt_only"

    _warm_binding_policy = use_alignment_specialization

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        if target.backend == "npu":
            self.binary_ext = "npubin"

    def parse_options(self, opts) -> Any:
        # TODO: get available targets when building options?
        if self.target.backend == "npu":
            _reject_retired_cvp_options(opts)
            _warn_deprecated_ascend_env_vars()
            option_names = {
                name
                for name, option_field in NPUOptions.__dataclass_fields__.items()
                if option_field.init and name not in {"arch", "compile_on_910_95"}
            }
            # Serialized NPUOptions include backend-only derived fields.  Use
            # those provenance markers instead of depending on every public
            # field being present, which changes whenever the dataclass evolves.
            internal_options = _is_internal_npu_options(opts, self.target.arch)
            # Normalize a copy, except for the legacy launch keyword below.
            # NPUOptions retains compatibility defaults for legacy names so
            # JIT and Inductor can still recognize them as compile options.
            normalized_opts = opts if internal_options else _remove_deprecated_npu_options(opts)
            frontend_kind = normalized_opts.get("_frontend_kind")
            if frontend_kind not in (None, "triton", "tla"):
                raise ValueError(f"unsupported Ascend frontend kind: {frontend_kind!r}")
            args = {k: normalized_opts[k] for k in option_names if k in normalized_opts}
            options = NPUOptions(arch=self.target.arch, **args)
            # Frontend identity comes from the source.
            # A launch keyword alone cannot select TLA.
            object.__setattr__(options, "enable_tla_mode", frontend_kind == "tla")
            # DynamicCV is A5-only. A6 remains register-based but must not
            # enter the DynamicCV lowering or pass its compiler flags.
            if not _is_a5_target_arch(self.target.arch):
                object.__setattr__(options, "enable_dynamic_cv_pipeline", False)
            elif options.enable_dynamic_cv_pipeline is None:
                object.__setattr__(options, "enable_dynamic_cv_pipeline", options.compile_on_910_95)
            if not internal_options:
                _normalize_bishengir_simt_optimization_for_context(options, normalized_opts)
                # Community JIT rejects the legacy launch keyword "stream"
                # even when options.__dict__ recognizes it. Consume it at
                # the Ascend boundary; the returned compatibility field stays
                # None and the runtime still selects the current stream.
                opts.pop("stream", None)
        else:
            raise NotImplementedError(f"Backend '{self.target.backend}' is not supported. "
                                      "Please ensure the target backend is set to 'npu'.")
        return options

    def pack_metadata(self, metadata):
        # collect necessary metadata to launch kernels
        # TORCHINDUCTOR_UNIQUE_KERNEL_NAMES=1 could set unique name.
        # Get this name as the kernel_name to CANN runtime.
        # kernel_name is unique to Ascend backend and should not be public.
        # CANN runtime limits the length of kernel name <= 50.
        # Considering '\n' is appended, thus the real kernel name <= 49.
        KERNEL_NAME_MAX_LEN = 49
        kernel_name_orig = metadata.kernel_name
        if len(kernel_name_orig) > KERNEL_NAME_MAX_LEN:
            kernel_name = kernel_name_orig[-KERNEL_NAME_MAX_LEN:]
        else:
            kernel_name = kernel_name_orig
        return {
            "kernel_name": kernel_name,
            "hash": metadata.hash,
            "debug": metadata.debug,
            "tensor_kinds": metadata.tensor_kinds,
            "profile_scratch_size": getattr(metadata, "profile_scratch_size", 0),
            "num_warps": getattr(metadata, "num_warps", 0),
        }

    def get_codegen_implementation(self, options):
        # Note: a dict of functions is required to generate vendor-specific code piecies
        #       e.g. convert custom types like fp8e4b15
        codegen_fns = {
            "min_dot_size": min_dot_size(self.target),
            "get_overflow_check_loc": ascend_ir.get_overflow_check_loc,
        }
        return codegen_fns

    def load_dialects(self, ctx):
        from triton._C.libtriton import buffer_ir
        from triton._C.libtriton.ascend import ir as ascend_ir
        if distributed is not None:
            distributed.ir.load_dialects(ctx)
        buffer_ir.load_dialects(ctx)
        ascend_ir.load_dialects(ctx)
        ascend.load_dialects(ctx)
        if AscendBackend.instrumentation:
            AscendBackend.instrumentation.load_dialects(ctx)

    def compilation_cache_scope(self, src, key):
        from triton.runtime.cache import get_cache_manager
        if hasattr(src, "block_batching_source_hash") and _active_attempt.get() is None:
            from .block_batching_worker import flat_cache
            return flat_cache(key)
        return nullcontext(get_cache_manager(key))

    def make_compilation_writer(self, src, options, cache, override_enabled):
        # The backend instance belongs to this compilation. Keep the source
        # available to the debug stage without serializing its path in metadata.
        self._debug_jit_fn = getattr(src, "fn", None)
        if not hasattr(src, "block_batching_source_hash"):
            return nullcontext(cache)
        if options.block_batching_factor > 1 and (override_enabled or options.ir_override):
            raise BatchCompileError("unisolated candidate override reached stage writer", stage="config")
        from triton.runtime.cache import FileCacheManager
        if type(cache) is not FileCacheManager:
            raise BatchCompileError("custom cache reached frozen source writer", stage="config")
        attempt = _active_attempt.get()
        if attempt is not None:
            return nullcontext(attempt.bind_writer(src, cache, options))
        from .block_batching_worker import baseline_writer
        return baseline_writer(cache)

    def compile_bundle(self, src, options, compile_variant, *, env_vars=None):
        if options.get("block_batching_factor", 1) != 1:
            options = self.prepare_block_compile_options(options)
        if options.get("block_batching_factor") == "auto":
            from .block_auto import compile_auto_bundle
            return compile_auto_bundle(self, src, options, compile_variant, env_vars=env_vars)
        from .block_batching_worker import compile_bundle
        return compile_bundle(self, src, options, compile_variant)

    def prepare_block_compile_options(self, values, *, cache=None):
        """Resolve hardware inputs in the caller, before any candidate/cache lookup."""
        key = None
        if cache is not None:
            # Only memoize target preparation, never the launch contract or its
            # guards. The owning JIT cache scopes this state to a device and
            # clears it with the executable handles. Full toolchain identity is
            # still checked on compilation and persistent artifact lookup,
            # including forced compilation. It need not repeat on a JIT hit.
            inputs = {
                k: v
                for k, v in values.items()
                if k in NPUOptions.__dataclass_fields__ and k not in ("block_auto_contract", "block_batching_grid")
            }
            from .reuse.snapshot import encode, SourceNotSerializable
            try:
                token = json.dumps(encode(inputs), separators=(",", ":"))
            except SourceNotSerializable:
                pass  # Preserve the ordinary option validation for exotic inputs.
            else:
                key = ("block_compile_context", os.getpid(), str(self.target), token, knobs.ascend.compile_only,
                       knobs.ascend.npu_compiler_path, knobs.cache.dir, os.getenv("NPU_DEVICE_LIMIT"),
                       os.getenv("ASCEND_HOME_PATH"))
                contexts = cache.get("block_compile_contexts", {})
                if key in contexts:
                    return dict(values, block_compile_context=contexts[key])
        options = self.parse_options(dict(values))
        if options.block_compile_context is not None:
            if values.get("block_batching_factor") == "auto" and options.block_compile_context[2] is None:
                raise ValueError("automatic TTIR selection requires explicit AIC/AIV core counts")
            context = options.block_compile_context
        else:
            if knobs.ascend.compile_only:
                raise ValueError("compile-only block batching requires explicit block_compile_context")
            context = (self.target.arch, _graph_optimize_core_num(options) if options.enable_graph_optimize else None,
                       _compile_device_limit(options)
                       if options.compile_on_910_95 or values.get("block_batching_factor") == "auto" else None,
                       get_simt_stack_limit() if options.is_pure_simt else None)
        # A failed device query remains retryable. Pure-SIMT reads a mutable
        # runtime configuration file, so it retains the existing refresh path.
        if key is not None and not options.is_pure_simt and context[1] != 0:
            contexts = cache.setdefault("block_compile_contexts", {})
            if len(contexts) >= 16:
                contexts.clear()
            contexts[key] = context
        return dict(values, block_compile_context=context)

    def add_stages(self, stages, options, language):
        if self.target.backend == "npu":
            if options.enable_tla_mode:
                stages["ttir"] = lambda src, metadata: make_tla_ttir(src, metadata, options)
                stages["ttadapter"] = lambda src, metadata: tla_to_ttadapter(src, metadata, options)
            else:
                stages["ttir"] = lambda src, metadata: make_ttir(src, metadata, options)
                if not options.is_pure_simt:
                    stages["ttadapter"] = lambda src, metadata: ttir_to_linalg(src, metadata, options)
            if options.is_pure_simt and not options.enable_tla_mode:
                stages["npubin"] = lambda src, metadata: ttir_to_npubin(src, metadata, options)
            else:
                if options.compile_on_910_95:
                    stages["npubin"] = (
                        lambda src, metadata: linalg_to_bin_enable_npu_compile_910_95(src, metadata, options))
                else:
                    stages["npubin"] = (
                        lambda src, metadata: linalg_to_bin_enable_npu_compile_A2_A3(src, metadata, options))
                stages["npubin"] = _with_debug_line(stages["npubin"], options, getattr(self, "_debug_jit_fn", None))
        else:
            raise NotImplementedError(f"Backend '{self.target.backend}' is not supported. "
                                      "Please ensure the target backend is set to 'npu'.")
        attempt = _active_attempt.get()
        if attempt is not None:
            for ext, stage in stages.items():
                stages[ext] = attempt.wrap(ext, stage)

    def hash(self):
        compiler, environment = _get_npucompiler_path()
        # Triton hashes the in-process IR implementation in triton_key().
        # The native frontend consumes ttadapter text directly.
        identity = toolchain_fingerprint(compiler, None, (), get_libdevice(self.target.arch), environment)
        return str((self.target, _get_libdevice_compile_state(), identity))

    def get_module_map(self) -> Dict[str, ModuleType]:
        from triton.language.extra.cann import libdevice

        return {"triton.language.extra.libdevice": libdevice}
