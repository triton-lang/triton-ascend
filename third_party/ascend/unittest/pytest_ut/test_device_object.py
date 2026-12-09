import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.ascend import device_object
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.language.extra.cann import extension as al

pytestmark = pytest.mark.backend("none")


@pytest.fixture
def declare(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))

    monkeypatch.setattr("triton.language.extra.cann.extension.custom_op._custom_op_registry", {})

    def register(**kwargs):
        name = "test_device_library"
        op = type(name, (), dict(core=al.CORE.VECTOR, pipe=al.PIPE.PIPE_S, mode=al.MODE.SIMD, **kwargs))
        return al.register_custom_op(op)

    return register


@pytest.mark.parametrize("attribute", ["object_file", "bitcode"])
def test_cache_identifies_and_pins_library_contents(tmp_path, declare, monkeypatch, attribute):
    native = attribute == "object_file"
    path = tmp_path / ("helper.o" if native else "helper.bc")
    op = declare(symbol="helper", **{attribute: path})
    backend = AscendBackend(GPUTarget("npu", "Ascend950PR_9579", 0))

    with pytest.raises(FileNotFoundError):
        device_object.cache_import(op())
    header = b"\x7fELF\x02\x01" + bytes(10) + b"\x01\x00\x29\x10" if native else b"BC\xc0\xde"

    @triton.jit
    def caller(addr):
        al.custom("test_device_library", addr)

    # Exercise the JIT's in-memory lookup without loading an NPU binary.
    target = backend.target
    monkeypatch.setattr(
        triton.runtime.driver, "_active",
        SimpleNamespace(get_current_device=lambda: 0, get_current_stream=lambda device: 0,
                        get_current_target=lambda: target))

    def compile_stub(key, signature, device, constexprs, options, attrs, warmup):
        kernel_cache = caller.device_caches[device][0]
        dependencies = []
        device_object.cache_import(op(), dependencies.append)
        metadata = SimpleNamespace(device_library_dependencies=dependencies)
        kernel_cache[key] = SimpleNamespace(metadata=metadata)
        return kernel_cache[key]

    monkeypatch.setattr(caller, "_do_compile", compile_stub)
    path.write_bytes(header + b"a")
    compiled = caller.warmup(2**33, grid=(1, ))
    assert caller.warmup(2**33, grid=(1, )) is compiled
    first, first_path = device_object.cache_import(op())
    # A warm launch must not stat or hash unrelated registered libraries.
    for i in range(129):
        al.register_custom_op(type(f"unused_{i}", (op, ), {"name": f"unused_{i}", attribute: tmp_path / str(i)}))
    visited = []
    original = device_object.file_digest

    def track(path):
        visited.append(path)
        return original(path)

    monkeypatch.setattr(device_object, "file_digest", track)
    assert caller.warmup(2**33, grid=(1, )) is compiled
    assert visited == [path]
    replacement = tmp_path / "replacement"
    replacement.write_bytes(header + b"b")
    replacement.replace(path)
    second, second_path = device_object.cache_import(op())
    assert caller.warmup(2**33, grid=(1, )) is not compiled
    assert first != second
    assert [Path(p).read_bytes() for p in (first_path, second_path)] == [header + b"a", header + b"b"]
    if native:
        assert device_object.get_objects([first, second, first]) == [first_path, second_path]


def test_async_compile_pins_each_object_before_submission(tmp_path, declare, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from triton.runtime._async_compile import AsyncCompileMode

    path = tmp_path / "helper.o"
    declare(symbol="helper", object_file=path)
    header = b"\x7fELF\x02\x01" + bytes(10) + b"\x01\x00\x29\x10"
    target = GPUTarget("npu", "Ascend950DT", 0)
    monkeypatch.setattr(
        triton.runtime.driver, "_active",
        SimpleNamespace(get_current_device=lambda: 0, get_current_stream=lambda device: 0,
                        get_current_target=lambda: target))

    @triton.jit
    def caller(addr):
        al.custom("test_device_library", addr)

    def compile_stub(src, target, options, _env_vars, _prepared):
        _, dependencies, _ = _prepared
        digest = dependencies[0][2]
        return Path(device_object.get_objects([digest])[0]).read_bytes()

    _ = caller.device_caches[0]
    monkeypatch.setattr(caller, "compile", compile_stub)
    with ThreadPoolExecutor(1) as pool, AsyncCompileMode(pool):
        ready = Event()
        pool.submit(ready.wait, 10)
        try:
            path.write_bytes(header + b"first")
            first = caller.warmup(2**33, grid=(1, ))
            path.write_bytes(header + b"second")
            second = caller.warmup(2**33, grid=(1, ))
        finally:
            ready.set()
        assert first.result() == header + b"first"
        assert second.result() == header + b"second"


def test_instance_selected_bitcode_changes_caller_key(tmp_path, declare):
    first, second = tmp_path / "first.bc", tmp_path / "second.bc"
    first.write_bytes(b"v1")
    second.write_bytes(b"v2")
    selected = first

    def init(self, addr):
        self.bitcode = selected

    declare(symbol="helper", __init__=init)

    @triton.jit
    def caller(addr):
        al.custom("test_device_library", addr)

    backend = AscendBackend(GPUTarget("npu", "Ascend950PR_9579", 0))
    source = ASTSource(caller, {"addr": "u64"})
    options = backend.parse_options({})

    def trace():
        _, dependencies, key = backend.prepare_device_libraries(source, options)
        kernel = SimpleNamespace(metadata=SimpleNamespace(device_library_dependencies=dependencies))
        assert not device_object.libraries_current(kernel)
        return key

    initial = trace()
    selected = second
    assert trace() != initial
    selected = first
    assert trace() == initial
    first.write_bytes(b"v3")
    assert trace() != initial


def test_invalid_object_declarations(tmp_path, declare, monkeypatch):
    path = tmp_path / "helper.o"
    with pytest.raises(ValueError, match="symbol"):
        declare(object_file=path)
    with pytest.raises(ValueError, match="exclusive"):
        declare(symbol="op", object_file=path, bitcode="helper.bc")
    op = declare(symbol="helper", object_file=path)
    path.write_bytes(b"BC\xc0\xde")
    with pytest.raises(ValueError, match="relocatable device ELF"):
        device_object.cache_import(op())

    # The producer replaced the file between fingerprinting and pinning.
    monkeypatch.setattr(Path, "read_bytes", lambda self: b"replacement")
    with pytest.raises(RuntimeError, match="changed during compilation"):
        device_object.cache_import(op())


requires_toolchain = pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in ("bishengir-compile", "bisheng", "llvm-nm")),
    reason="requires the A5 language compiler, CANN, and llvm-nm")


@requires_toolchain
def test_native_export_and_source_free_import(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_COMPILE_ONLY", "1")
    examples = Path(__file__).resolve().parents[2] / "examples/device_object"
    consumer = tmp_path / "consumer"
    consumer.mkdir()
    shutil.copy(examples / "call.py", consumer)
    target = "Ascend950PR_9579"
    library = consumer / "helper.o"
    binary = consumer / "caller.npubin"
    export_env = dict(os.environ, TRITON_CACHE_DIR=str(tmp_path / "export-cache"))
    import_env = dict(os.environ, TRITON_CACHE_DIR=str(tmp_path / "import-cache"))
    export = [
        sys.executable, "-m", "triton.tools.compile",
        str(examples / "vector_add.py"), "-n", "vector_add", f"--target=npu:{target}:0", "--num-stages", "1", "--emit",
        "obj", "-o",
        str(library)
    ]
    compile_caller = [sys.executable, "call.py", library.name, "--compile-only", binary.name, "--target", target]
    previous = None
    for block in (256, 128):
        subprocess.run([*export, "-s", f"u64,u64,u64,i32,i32,{block}"], check=True, cwd=tmp_path, env=export_env)
        assert library.read_bytes()[16:18] == b"\x01\x00"  # ET_REL
        subprocess.run(compile_caller, check=True, cwd=consumer, env=import_env)
        image = binary.read_bytes()
        assert image[16:18] == b"\x02\x00" and image != previous  # ET_EXEC
        assert "_mlir_ciface_vector_add" in subprocess.check_output(["llvm-nm", "--defined-only", binary], text=True)
        assert not subprocess.check_output(["llvm-nm", "--undefined-only", binary]).strip()
        previous = image

    result = subprocess.run([*compile_caller, "--symbol", "absent"], cwd=consumer, env=import_env, text=True,
                            capture_output=True)
    assert result.returncode and "undefined symbol: _mlir_ciface_absent" in result.stderr


@triton.jit
def mixed_exp(a, b, c, tile, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    offsets = tile * BLOCK * BLOCK + idx[:, None] * BLOCK + idx[None, :]
    left = tl.load(a.to(tl.pointer_type(tl.float16)) + offsets)
    right = tl.load(b.to(tl.pointer_type(tl.float16)) + offsets)
    value = tl.exp(tl.dot(left, right))
    tl.store(c.to(tl.pointer_type(tl.float32)) + offsets, value)


@triton.jit
def mixed_caller(a, b, c):
    x, y, z = a.to(tl.uint64), b.to(tl.uint64), c.to(tl.uint64)
    tile = tl.program_id(0)
    al.custom("test_cube_call", x, y, z, tile)
    al.custom("test_vector_call", x, y, z, tile)
    tl.debug_barrier()
    with al.scope(core_mode="vector"):
        al.sync_block_set("vector", "cube", 15, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
        al.sync_block_wait("cube", "vector", 14, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
    with al.scope(core_mode="cube"):
        al.sync_block_wait("vector", "cube", 15, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
        al.sync_block_set("cube", "vector", 14, al.PIPE.PIPE_S, al.PIPE.PIPE_S)


@requires_toolchain
def test_mixed_object_and_two_core_declarations(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_COMPILE_ONLY", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr("triton.language.extra.cann.extension.custom_op._custom_op_registry", {})
    target = GPUTarget("npu", "Ascend950PR_9579", 0)
    source = ASTSource(mixed_exp, {"a": "u64", "b": "u64", "c": "u64", "tile": "i32"}, {"BLOCK": 32})
    library = triton.compile(source, target=target, options={"emit": "obj", "num_stages": 1})
    symbols = subprocess.check_output(["llvm-nm", "-g", "--defined-only", library.object_file], text=True)
    assert [(v.core, v.symbol) for v in library.variants] == [("aic", "_mlir_ciface_mixed_exp_mix_aic"),
                                                              ("aiv", "_mlir_ciface_mixed_exp_mix_aiv")]
    for variant, name, core in zip(library.variants, ("test_cube_call", "test_vector_call"),
                                   (al.CORE.CUBE, al.CORE.VECTOR)):
        assert variant.symbol in symbols
        al.register_custom_op(
            type(
                name, (),
                dict(core=core, mode=al.MODE.SIMD, pipe=al.PIPE.PIPE_S, auto_bind_sub_block=False,
                     object_file=library.object_file, symbol=variant.symbol.removeprefix("_mlir_ciface_"))))
    source = ASTSource(mixed_caller, {"a": "*fp16", "b": "*fp16", "c": "*fp32"})
    caller = triton.compile(source, target=target, options={"num_stages": 1})
    path = tmp_path / "mixed.npubin"
    path.write_bytes(caller.asm["npubin"])
    assert not subprocess.check_output(["llvm-nm", "--undefined-only", path]).strip()
    symbols = subprocess.check_output(["llvm-nm", "-g", "--defined-only", path], text=True)
    assert all(v.symbol in symbols for v in library.variants)


@triton.jit
def cube_wrapper(dst, value):
    al.custom("test_cce_cube_write", dst, value)


@triton.jit
def two_cube_writes(dst, value):
    al.custom("test_first_write", dst.to(tl.uint64), value)
    al.custom("test_second_write", dst.to(tl.uint64), value + 1)


@requires_toolchain
def test_export_cube_wrapper_with_cce_object(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_COMPILE_ONLY", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr("triton.language.extra.cann.extension.custom_op._custom_op_registry", {})
    cce = tmp_path / "write.cce"
    cce.write_text('extern "C" __aicore__ void _mlir_ciface_write(unsigned long long dst, int value) {'
                   '  *((__gm__ int *)dst) = value;\n}\n')
    obj = tmp_path / "write.o"
    subprocess.run(
        ["bisheng", "-xcce", "-O2", "--cce-aicore-only", "--cce-aicore-arch=dav-c310-cube", "-dc", cce, "-o", obj],
        check=True)

    @al.register_custom_op
    class Write:
        name = "test_cce_cube_write"
        core = al.CORE.CUBE
        pipe = al.PIPE.PIPE_S
        symbol = "write"
        object_file = obj

    source = ASTSource(cube_wrapper, {"dst": "u64", "value": "i32"})
    target = GPUTarget("npu", "Ascend950PR_9579", 0)
    for name in ("first_write", "second_write"):
        helper = triton.compile(source, target=target, options={"emit": "obj", "export_symbol": name, "num_stages": 1})
        entry = f"_mlir_ciface_{name}"
        assert [(v.core, v.symbol) for v in helper.variants] == [("aic", entry)]
        defined = subprocess.check_output(["llvm-nm", "-g", "--defined-only", helper.object_file], text=True)
        assert [line.split()[-1] for line in defined.splitlines()] == [entry]
        al.register_custom_op(
            type(f"test_{name}", (),
                 dict(core=al.CORE.CUBE, pipe=al.PIPE.PIPE_S, symbol=name, object_file=helper.object_file)))

    caller = ASTSource(two_cube_writes, {"dst": "*i32", "value": "i32"})
    binary = tmp_path / "linked.npubin"
    binary.write_bytes(triton.compile(caller, target=target).asm["npubin"])
    assert binary.read_bytes()[16:18] == b"\x02\x00"
    assert not subprocess.check_output(["llvm-nm", "--undefined-only", binary]).strip()


@triton.jit(noinline=True)
def _tile_id():
    return tl.program_id(0)


@triton.jit
def _store_tile_id(addr):
    tl.store(addr.to(tl.pointer_type(tl.int32)), _tile_id())


@requires_toolchain
def test_export_rejects_implicit_grid_in_callee(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    source = ASTSource(_store_tile_id, {"addr": "u64"})
    target = GPUTarget("npu", "Ascend950PR_9579", 0)
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        triton.compile(source, target=target, options={"emit": "obj"})
    assert "explicit program ID/count" in capfd.readouterr().err


@requires_toolchain
def test_dependency_free_disk_hit_skips_frontend(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    target = GPUTarget("npu", "Ascend950PR_9579", 0)
    options = {"block_compile_context": (target.arch, 28, (False, 28, 56), None)}
    source = ASTSource(_store_tile_id, {"addr": "u64"})
    first = triton.compile(source, target=target, options=options)
    monkeypatch.setattr(source, "make_ir", lambda *args: pytest.fail("retraced a cached kernel"))
    cached = triton.compile(source, target=target, options=options)
    assert cached.hash == first.hash
