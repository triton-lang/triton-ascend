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
"""JIT/AOT loader and hardware probe for the standalone C++17 Ascend CCU runtime extension."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig

_EXT_MOD = None


def _resolve_python_include() -> str:
    for candidate in (
            sysconfig.get_path("include"),
            sysconfig.get_config_var("INCLUDEPY"),
            sysconfig.get_config_var("CONFINCLUDEPY"),
            str(Path(sys.base_prefix) / "Headers"),
            str(Path(sys.prefix) / "Headers"),
    ):
        if candidate and (Path(candidate) / "Python.h").is_file():
            return str(candidate)
    return str(sysconfig.get_path("include") or "")


def _find_cpp_source() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parent / "csrc" / "ccu_runtime_ext.cpp",
        here.parents[3] / "csrc" / "ascend_ccu" / "ccu_runtime_ext.cpp",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Cannot locate ccu_runtime_ext.cpp (searched: {[str(p) for p in candidates]})")


def _resolve_cxx() -> str:
    env_cxx = os.environ.get("CXX")
    for candidate in (env_cxx, "g++", "c++", "clang++"):
        if candidate and shutil.which(candidate):
            return candidate
    return "g++"


def load_ccu_ext():
    """Load prebuilt or JIT-compiled ``_C_ascend_ccu`` extension safely across MPI/torchrun ranks."""
    global _EXT_MOD
    if _EXT_MOD is not None:
        return _EXT_MOD

    cpp_path = _find_cpp_source()
    cpp_bytes = cpp_path.read_bytes()
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    digest = hashlib.sha256(cpp_bytes + ext_suffix.encode("utf-8")).hexdigest()[:16]

    default_cache = Path.home() / ".cache" / "triton_ascend_ccu"
    cache_env = os.environ.get("TRITON_ASCEND_CCU_CACHE_DIR") or os.environ.get("TRITON_DIST_CCU_CACHE_DIR")
    cache_dir = Path(cache_env) if cache_env else default_cache
    cache_dir.mkdir(parents=True, exist_ok=True)

    so_path = cache_dir / f"_C_ascend_ccu_{digest}{ext_suffix}"
    lock_path = cache_dir / f"_C_ascend_ccu_{digest}.lock"

    if not so_path.is_file():
        with open(lock_path, "w", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                if not so_path.is_file():
                    tmp_so = cache_dir / f"_C_ascend_ccu_{digest}.tmp.{os.getpid()}{ext_suffix}"
                    py_inc = _resolve_python_include()
                    cmd = [
                        _resolve_cxx(),
                        "-O3",
                        "-std=c++17",
                        "-shared",
                        "-fPIC",
                        f"-I{py_inc}",
                        str(cpp_path),
                    ]
                    if platform.system() == "Darwin":
                        cmd.extend(["-undefined", "dynamic_lookup"])
                    else:
                        cmd.append("-ldl")
                    cmd.extend(["-o", str(tmp_so)])
                    subprocess.check_call(cmd)
                    os.replace(tmp_so, so_path)
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    spec = importlib.util.spec_from_file_location("_C_ascend_ccu", str(so_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT_MOD = mod
    return _EXT_MOD


def is_ccu_available(device_index: int | None = None) -> bool:
    """Return ``True`` if running on an Ascend A5 (950) NPU with IO-Die CCU runtime support."""
    try:
        import torch
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    if not hasattr(torch, "npu") or not torch.npu.is_available() or torch.npu.device_count() < 1:
        return False
    try:
        dev = int(torch.npu.current_device()) if device_index is None else int(device_index)
        name = str(torch.npu.get_device_name(dev))
    except Exception:
        return False
    if "950" not in name:
        return False
    try:
        ext = load_ccu_ext()
        return bool(ext.has_hcomm_symbols())
    except Exception:
        return False
