# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1 staging option behavior and migration diagnostics."""
import pytest

from triton.backends.ascend.compiler import AscendBackend, NPUOptions
from triton.backends.compiler import GPUTarget


@pytest.fixture(scope="session", autouse=True)
def assign_npu():
    """Keep these host-only option checks independent of device setup."""
    yield


def test_new_l1_sets_pointer_contract(monkeypatch):
    monkeypatch.delenv("TRITON_L1_CACHE_PASS", raising=False)
    opt = NPUOptions(enable_l1_staging=True, l1_pointer_args_noalias=False)
    assert opt.enable_l1_staging is True
    assert opt.l1_pointer_args_noalias is True


@pytest.mark.parametrize("enabled", [False, True])
def test_removed_legacy_option_fails_clearly(monkeypatch, enabled):
    monkeypatch.delenv("TRITON_L1_CACHE_PASS", raising=False)
    with pytest.raises(ValueError, match="enable_l1_prefetch was removed; use enable_l1_staging"):
        NPUOptions(enable_l1_prefetch=enabled)


def test_removed_legacy_environment_fails_clearly(monkeypatch):
    monkeypatch.setenv("TRITON_L1_CACHE_PASS", "1")
    with pytest.raises(ValueError, match="enable_l1_prefetch was removed; use enable_l1_staging"):
        NPUOptions()


@pytest.mark.parametrize("enabled", [False, True])
def test_renamed_option_rejects_explicit_requests(monkeypatch, enabled):
    monkeypatch.delenv("TRITON_L1_CACHE_PASS", raising=False)
    with pytest.raises(ValueError, match="enable_l1_program_split was renamed to enable_l1_staging"):
        NPUOptions(enable_l1_program_split=enabled)
    backend = AscendBackend(GPUTarget("npu", "Ascend950PR_9579", 0))
    with pytest.raises(ValueError, match="enable_l1_program_split was renamed to enable_l1_staging"):
        backend.parse_options({"enable_l1_program_split": enabled})


@pytest.mark.parametrize("enabled", [None, False, True])
def test_public_option_parsing_and_metadata_round_trip(monkeypatch, enabled):
    monkeypatch.delenv("TRITON_L1_CACHE_PASS", raising=False)
    backend = AscendBackend(GPUTarget("npu", "Ascend950PR_9579", 0))
    requested = {} if enabled is None else {"enable_l1_staging": enabled}
    parsed = backend.parse_options(requested)
    assert parsed.enable_l1_staging is bool(enabled)
    assert parsed.l1_pointer_args_noalias is (True if enabled else None)
    assert parsed.enable_l1_program_split is None
    restored = backend.parse_options(dict(parsed.__dict__))
    assert restored.enable_l1_staging is bool(enabled)
    assert restored.l1_pointer_args_noalias is parsed.l1_pointer_args_noalias


@pytest.mark.parametrize(("arch", "enabled", "expected"), [
    ("Ascend950PR_9579", None, "Ascend950"),
    ("Ascend950PR_9579", False, "Ascend950"),
    ("Ascend950PR_9579", True, "Ascend950PR_9579"),
    ("Ascend910_9589", True, "Ascend910_9589"),
    ("Ascend960", True, "Ascend960"),
])
def test_compiler_target_binds_the_split_sidecar(arch, enabled, expected):
    from triton.backends.ascend.compiler import get_common_bishengir_compile_options

    metadata = {"target": GPUTarget("npu", arch, 0)}
    if enabled is not None:
        metadata["enable_l1_staging"] = enabled
    assert get_common_bishengir_compile_options(metadata) == [f"--target={expected}"]
