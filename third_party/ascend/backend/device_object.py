# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Native A5 device objects and the CANN device linker."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from os import PathLike
from pathlib import Path
import subprocess
from typing import NamedTuple

from triton.runtime.cache import get_cache_manager


class PreparedDeviceLibraries(NamedTuple):
    module: object
    dependencies: list
    cache_key: str


@dataclass(frozen=True)
class ObjectVariant:
    core: str
    symbol: str


@dataclass(frozen=True)
class DeviceObject:
    symbol: str
    signature: tuple[str, ...]
    object_file: Path
    variants: tuple[ObjectVariant, ...]


def file_digest(path):
    stat = path.stat()
    return _file_digest(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


@lru_cache(maxsize=128)
def _file_digest(path, identity):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_relocatable(data, path):
    # ELF64, little endian, ET_REL, EM_ASCEND.
    if data[:6] != b"\x7fELF\x02\x01" or data[16:20] != b"\x01\x00\x29\x10":
        raise ValueError(f"Expected a relocatable device ELF object: {path}")


def pin_file(path, *, relocatable=False):
    digest = file_digest(path)
    cache = get_cache_manager(digest)
    filename = "device.o" if relocatable else "device.bc"
    cached = cache.get_file(filename)
    if cached is None:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"Device library changed during compilation: {path}")
        if relocatable:
            check_relocatable(data, path)
        cached = cache.put(data, filename)
    return digest, cached


def cache_import(op, record=None):
    kind = "object_file" if hasattr(op, "object_file") else "bitcode"
    path = Path(getattr(op, kind)).absolute()
    digest, cached = pin_file(path, relocatable=kind == "object_file")
    if record is not None:
        # __init__ or a property can choose a different file on the next trace.
        cls = type(op)
        dynamic = bool(cls.signature.parameters) or not isinstance(getattr(cls, kind, None), (str, PathLike))
        record((op.name, kind, digest, dynamic, str(path), *_declaration_attrs(op)))
    return digest, cached


def _declaration_attrs(op):
    return (str(op.symbol), str(op.core), str(op.pipe), str(getattr(op, "mode",
                                                                    None)), getattr(op, "auto_bind_sub_block", True))


def libraries_current(kernel):
    metadata = getattr(kernel, "metadata", None)
    if metadata is None:
        # Helper exports have their own object cache.
        return False
    dependencies = getattr(metadata, "device_library_dependencies", ())
    if not dependencies:
        return True
    from triton.language.extra.cann.extension.custom_op import _custom_op_registry

    for name, kind, digest, dynamic, path, *attrs in dependencies:
        if dynamic:
            return False
        op = _custom_op_registry.get(name)
        filename = getattr(op, kind, None)
        if not isinstance(filename, (str, PathLike)) or str(Path(filename).absolute()) != path:
            return False
        if _declaration_attrs(op) != tuple(attrs):
            return False
        if file_digest(Path(path)) != digest:
            return False
    return True


def get_objects(digests):
    objects = []
    for digest in dict.fromkeys(digests):
        path = get_cache_manager(digest).get_file("device.o")
        if path is None:
            raise FileNotFoundError(f"Missing device object {digest} from the Triton cache")
        objects.append(path)
    return objects


def device_link(inputs, output, *, relocatable=False, sanitizer=False):
    from .utils import _get_ascend_path

    _, linker, _ = native_tools()
    args = [linker, "-m", "aicorelinux", "-Ttext", "0", "-q", "-r" if relocatable else "-static"]
    if sanitizer:
        args.extend([
            "-L" + str(_get_ascend_path() / "tools/mssanitizer/lib64"), "-lsanitizer_stub_dav-c220-vec",
            "-lsanitizer_stub_dav-c220-cube"
        ])
    _run([*args, *inputs, "-o", output])


def _run(args):
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{Path(args[0]).name} failed:\n{result.stderr}")


def native_tools():
    from .utils import _get_bisheng_path

    bisheng = Path(_get_bisheng_path())
    return (bisheng, bisheng.with_name("ld.lld"), bisheng.with_name("llvm-objcopy"))


def _export_variants(symbol, mode):
    entry = "_mlir_ciface_" + symbol
    if mode == "mix":
        return tuple(ObjectVariant(core, f"{entry}_mix_{core}") for core in ("aic", "aiv"))
    return (ObjectVariant(mode, entry), )


def localize_export(path, symbol, mode):
    # Each helper owns its linked dependencies. Only its entry points may
    # resolve references from another object in the final device link.
    _, _, objcopy = native_tools()
    keep = [f"--keep-global-symbol={v.symbol}" for v in _export_variants(symbol, mode)]
    _run([objcopy, *keep, path])


def describe_object(symbol, signature, output, mode):
    return DeviceObject(symbol, signature, Path(output), _export_variants(symbol, mode))
