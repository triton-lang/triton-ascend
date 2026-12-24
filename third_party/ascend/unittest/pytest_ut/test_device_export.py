from pathlib import Path
import shlex

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.backends.ascend.compiler import AscendBackend

pytestmark = pytest.mark.backend("none")


@triton.jit
def device_noop(X):
    pass


@pytest.mark.parametrize("options,signature,error", [
    ({"emit": "invalid"}, "u64", "output kind"),
    ({"emit": "obj", "output_file": "output.txt"}, "u64", "output_file"),
    ({"emit": "obj", "export_symbol": "bad-name"}, "u64", "symbol"),
    ({"emit": "obj"}, "*fp32", "scalar signatures"),
])
def test_reject_invalid_export(options, signature, error):
    with pytest.raises(ValueError, match=error):
        triton.compile(ASTSource(device_noop, {"X": signature}), target=GPUTarget("npu", "Ascend950DT", 0),
                       options=options)


@pytest.mark.parametrize("arch,options", [
    ("Ascend960", {}),
    ("Ascend910B1", {}),
    ("Ascend950DT", {"compile_mode": "simt_only"}),
])
def test_export_requires_a5_linalg(arch, options):
    with pytest.raises(NotImplementedError, match="A5 Linalg"):
        triton.compile(ASTSource(device_noop, {"X": "u64"}), target=GPUTarget("npu", arch, 0),
                       options={"emit": "obj", **options})


@pytest.mark.parametrize("mode", ["aic", "aiv", "mix"])
def test_export_cache_and_named_output(tmp_path, monkeypatch, mode):
    from triton.backends.ascend import device_export, device_object

    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    builds = []
    driver = tmp_path / "bin/bishengir-compile"
    driver.parent.mkdir()
    driver.write_bytes(b"driver")
    template = tmp_path / "lib/meta_op.aic.c310.O2.bc"
    template.parent.mkdir()
    template.write_bytes(b"v1")
    imported = tmp_path / "custom.bc"
    imported.write_bytes(b"custom")
    monkeypatch.setattr(device_export, "_get_npucompiler_path", lambda: (driver, None))
    monkeypatch.setattr(device_object, "native_tools", lambda: (driver, driver, driver))
    header = b"\x7fELF\x02\x01" + bytes(10) + b"\x01\x00\x29\x10"

    def lower(backend, module, language, options, symbol, digest, link_inputs):
        builds.append(symbol)
        return header + digest.encode(), mode

    monkeypatch.setattr(device_export, "_lower_object", lower)
    source = ASTSource(device_noop, {"X": "u64"})
    make_ir = source.make_ir

    def make_ir_with_import(*args):
        from triton._C.libtriton import ir
        module = make_ir(*args)
        entry = module.get_function(module.get_entry_func_name())
        entry.set_attr("bitcode", ir.builder(module.context).get_string_attr(str(imported)))
        return module

    monkeypatch.setattr(source, "make_ir", make_ir_with_import)
    target = GPUTarget("npu", "Ascend950DT", 0)

    def export(**opts):
        return triton.compile(source, target=target, options={"emit": "obj", **opts})

    cached = export()
    assert cached.object_file.is_relative_to(cache_dir)
    cores = ["aic", "aiv"] if mode == "mix" else [mode]
    assert [v.core for v in cached.variants] == cores
    named = tmp_path / "build/named.o"
    first = export(output_file=str(named))
    assert first.object_file == named
    data = named.read_bytes()
    named.write_bytes(b"overwritten")
    assert export(output_file=str(named)).object_file.read_bytes() == data
    directory = export(output_file=str(named.parent))
    assert directory.object_file.parent == named.parent
    assert directory.object_file.read_bytes() == data
    assert builds == ["device_noop"]
    assert not list(cache_dir.rglob("device_noop*.bc"))

    cached.object_file.unlink()
    assert export().object_file.read_bytes() == data
    template.write_bytes(b"v2")
    rebuilt = export().object_file.read_bytes()
    assert rebuilt != data
    imported.write_bytes(b"custom v2")
    assert export().object_file.read_bytes() != rebuilt
    assert export(export_symbol="renamed").symbol == "renamed"
    assert builds == ["device_noop"] * 4 + ["renamed"]

    extra = tmp_path / "extra module.aic.c310.bc"
    extra.write_bytes(b"first")
    flags = shlex.join(
        ["-cce-link-aicore-ll-module",
         str(imported), "-mllvm", "-foo", "-cce-link-aicore-ll-module",
         str(extra)])

    def rebuild_during_lowering(backend, module, language, options, symbol, digest, link_inputs):
        remaining, (first, second) = link_inputs
        assert remaining == "-mllvm -foo"
        assert Path(first).read_bytes() == imported.read_bytes()
        extra.write_bytes(b"second")
        return header + Path(second).read_bytes(), mode

    monkeypatch.setattr(device_export, "_lower_object", rebuild_during_lowering)
    # Backend extensions can supply link modules after public option parsing.
    parse = AscendBackend.parse_options

    def add_modules(self, opts):
        options = parse(self, opts)
        object.__setattr__(options, "bisheng_options", flags)
        return options

    monkeypatch.setattr(AscendBackend, "parse_options", add_modules)
    before = export().object_file
    assert before.read_bytes() == header + b"first"
    after = export().object_file
    assert after != before and after.read_bytes() == header + b"second"
    extra.write_bytes(b"first")
    assert export().object_file == before
    assert extra.read_bytes() == b"first"  # Cache hit skipped lowering.

    # An old driver can accept the relocation flag while returning ET_EXEC.
    driver.write_bytes(b"incompatible compiler")
    executable = header[:16] + b"\x02" + header[17:]
    monkeypatch.setattr(device_export, "_lower_object", lambda *args: (executable, mode))
    count = len(list(cache_dir.rglob("*.o")))
    with pytest.raises(ValueError, match="relocatable device ELF"):
        export(output_file=str(named))
    assert named.read_bytes() == data
    assert len(list(cache_dir.rglob("*.o"))) == count
