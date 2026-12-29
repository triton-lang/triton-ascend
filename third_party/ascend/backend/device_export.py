# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Export callable Ascend device functions as relocatable objects."""

from copy import copy
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from triton import knobs
from triton._C.libtriton import ascend, ir, passes
from triton.runtime.cache import get_cache_key, get_cache_manager

from . import device_object
from .utils import _get_npucompiler_path


def _toolchain_key(module):
    driver = Path(_get_npucompiler_path()[0]).resolve()
    files = [driver, *device_object.native_tools()]
    # Some NPUIR distributions delegate the A5 pipeline to a sibling binary.
    files.extend(path for name in ("hivmc", "hivmc-a5") if (path := driver.with_name(name)).is_file())
    # NPUIR selects the core and template optimization level during lowering.
    files.extend(sorted((driver.parent.parent / "lib").glob("meta_op.*.c310.*.bc")))

    def collect_bitcode(op):
        path = op.get_str_attr("bitcode")
        if path:
            files.append(path)

    module.walk(collect_bitcode)
    return tuple(
        (str(path), device_object.file_digest(path)) for path in dict.fromkeys(Path(f).resolve() for f in files))


def compile_device_library(backend, source, options, env_vars):
    """Compile through Triton's cache and return paths in the requested output location."""
    from .compiler import _compile_device_limit, _is_a5_target_arch, _split_bitcode_options, get_simt_stack_limit

    if not _is_a5_target_arch(options.target_arch):
        raise NotImplementedError("Device library export requires an A5 target")
    if options.is_pure_simt and options.enable_tla_mode:
        raise ValueError("SIMT device exports require a Triton source")
    output = Path(options.output_file) if options.output_file is not None else None
    if output is not None and not output.is_dir() and output.suffix != ".o":
        raise ValueError("output_file must be a .o filename or an existing directory")
    symbol = options.export_symbol or source.name
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", symbol):
        raise ValueError(f"Invalid device export symbol: {symbol!r}")
    signature = tuple(source.signature[name]
                      for i, name in enumerate(source.fn.arg_names)
                      if (i, ) not in source.constants)
    if options.program_context == "explicit":
        if options.enable_tla_mode:
            raise ValueError("explicit program context requires a Triton source")
        # Each GM pointer crosses the device boundary as one address.
        signature = tuple("u64" if isinstance(ty, str) and ty.startswith("*") else ty
                          for ty in signature) + ("i32", ) * 6
    scalar_types = {"i1", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "fp16", "bf16", "fp32", "fp64"}
    if any(not isinstance(ty, str) or ty not in scalar_types for ty in signature):
        raise ValueError("Device exports require scalar signatures; use u64 for GM addresses")

    if options.is_pure_simt and options.block_compile_context is None:
        # Snapshot the stack and core limits once for the cache key and lowering.
        # Offline exports get core counts from the full SoC name.
        offline = knobs.ascend.compile_only and not os.getenv("NPU_DEVICE_LIMIT")
        limit = None if offline else _compile_device_limit(options)
        context = (backend.target.arch, None, limit, get_simt_stack_limit())
        options = copy(options)
        object.__setattr__(options, "block_compile_context", context)

    # Imported bitcode paths are attached to calls when the Python helper is traced.
    # Include their contents in the cache key before reusing a native object.
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = source.make_ir(backend.target, options, backend.get_codegen_implementation(options),
                            backend.get_module_map(), context)
    if options.program_context == "explicit":
        # Inline helpers before replacing grid queries and hashing the device ABI.
        pm = ir.pass_manager(context)
        passes.common.add_inliner(pm)
        passes.common.add_symbol_dce(pm)
        pm.run(module, "inline_program_helpers")
        entry = module.get_function(module.get_entry_func_name())
        if ascend.ir.bind_program_context(entry) != len(signature):
            raise ValueError("program context signature mismatch")
    key = get_cache_key(source, backend, options, env_vars)
    # The traced calls include selected symbols and pinned native object digests.
    flags, paths = _split_bitcode_options(options.bisheng_options)
    # Key and lower from the same snapshot even if the caller rebuilds in place.
    pinned = [device_object.pin_file(Path(path)) for path in paths]
    bitcode_keys = tuple(digest for digest, _ in pinned)
    toolchain = _toolchain_key(module)
    digest = hashlib.sha256(f"{key}:{toolchain}:{bitcode_keys}:{module.str_nodebug()}".encode()).hexdigest()
    stem = f"{symbol[:80]}_{digest}"
    cache = get_cache_manager(digest)
    lock_dir = Path(knobs.cache.dir)
    lock_dir.mkdir(parents=True, exist_ok=True)

    with (lock_dir / f".{stem}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for mode in ("aic", "aiv", "mix"):
            cached = cache.get_file(f"{stem}.{mode}.o")
            if cached and not knobs.compilation.always_compile:
                break
        else:
            link_inputs = flags, tuple(path for _, path in pinned)
            data, mode = _lower_object(backend, module, source.language, options, symbol, digest, link_inputs)
            device_object.check_relocatable(data, symbol)
            cached = cache.put(data, f"{stem}.{mode}.o")
        if output is None:
            return device_object.describe_object(symbol, signature, cached, mode)
        if output.is_dir():
            output = output / f"{stem}.o"
        output = output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            staged = Path(tmp) / output.name
            shutil.copyfile(cached, staged)
            os.replace(staged, output)
        return device_object.describe_object(symbol, signature, output, mode)


def _lower_object(backend, module, language, options, symbol, digest, link_inputs):
    entry = module.get_function(module.get_entry_func_name())
    # NPUIR's scalar custom-op lowering calls this symbol.
    builder = ir.builder(module.context)
    entry.set_attr("sym_name", builder.get_string_attr(f"_mlir_ciface_{symbol}"))
    entry.set_attr("export_device", builder.get_unit_attr())
    metadata = {
        "target": backend.target, **options.__dict__, "hash": digest, "export_symbol": symbol, "export_link_inputs":
        link_inputs
    }
    stages = {}
    backend.add_stages(stages, options, language)
    try:
        for stage in stages.values():
            module = stage(module, metadata)
    except subprocess.CalledProcessError as error:
        diagnostic = error.stderr.decode(errors="replace") if error.stderr else str(error)
        raise RuntimeError(f"NPUIR object export failed:\n{diagnostic}") from error
    return module, metadata["mix_mode"]
