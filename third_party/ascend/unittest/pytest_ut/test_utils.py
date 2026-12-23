import os
import platform
import hashlib
from unittest.mock import patch, mock_open
import unittest
import pytest
from triton.backends.ascend.utils import (
    _get_or_build_npu_artifact,
    get_cann_version_file_hash,
    get_machine_arch,
)


def _file_cache_manager(tmp_path, key="npu-artifact"):
    """A real FileCacheManager rooted in tmp_path, independent of TRITON_CACHE_DIR."""
    from triton.runtime.cache import FileCacheManager

    cache = FileCacheManager(key)
    cache.cache_dir = str(tmp_path / key)
    cache.lock_path = str(tmp_path / key / "lock")
    os.makedirs(cache.cache_dir, exist_ok=True)
    return cache


def test_get_or_build_npu_artifact_valid_entry_is_reused(tmp_path):
    cache = _file_cache_manager(tmp_path)
    entry = os.path.join(cache.cache_dir, "compiler-version.json")
    with open(entry, "wb") as fp:
        fp.write(b"good")
    before = os.stat(entry)
    build = unittest.mock.Mock(return_value=b"rebuilt")

    result = _get_or_build_npu_artifact(cache, "compiler-version.json", build, validate=lambda _: True)

    assert result == entry
    assert os.stat(entry).st_ino == before.st_ino
    with open(entry, "rb") as fp:
        assert fp.read() == b"good"
    build.assert_not_called()
    assert sorted(os.listdir(cache.cache_dir)) == ["compiler-version.json"]


def test_get_or_build_npu_artifact_invalid_entry_is_retired_not_replaced(tmp_path):
    cache = _file_cache_manager(tmp_path)
    entry = os.path.join(cache.cache_dir, "compiler-version.json")
    with open(entry, "wb") as fp:
        fp.write(b"corrupted")
    # A peer that already opened the entry must keep reading the old content.
    with open(entry, "rb") as holder:
        result = _get_or_build_npu_artifact(cache, "compiler-version.json", lambda: b"rebuilt",
                                            validate=lambda _: False)

        assert result == entry
        with open(entry, "rb") as fp:
            assert fp.read() == b"rebuilt"
        assert os.pread(holder.fileno(), 32, 0) == b"corrupted"

    retired = [name for name in os.listdir(cache.cache_dir) if name.startswith("compiler-version.json.old-")]
    assert len(retired) == 1
    with open(os.path.join(cache.cache_dir, retired[0]), "rb") as fp:
        assert fp.read() == b"corrupted"


def test_get_or_build_npu_artifact_missing_entry_is_built(tmp_path):
    cache = _file_cache_manager(tmp_path)
    entry = os.path.join(cache.cache_dir, "compiler-version.json")
    build = unittest.mock.Mock(return_value=b"fresh")

    result = _get_or_build_npu_artifact(cache, "compiler-version.json", build, validate=lambda _: False)

    assert result == entry
    with open(entry, "rb") as fp:
        assert fp.read() == b"fresh"
    build.assert_called_once_with()
    assert sorted(os.listdir(cache.cache_dir)) == ["compiler-version.json", "lock"]


def test_get_or_build_npu_artifact_custom_manager_keeps_put_contract():
    from triton.runtime.cache import FileCacheManager

    class RemoteManager(FileCacheManager):

        def __init__(self):  # noqa: D107  pylint: disable=super-init-not-called
            self.cache_dir = "/nonexistent-npu-artifact-cache"
            self.lock_path = None
            self.puts = []

        def get_file(self, filename):
            return None

        def put(self, data, filename, binary=True):
            self.puts.append((data, filename, binary))
            return "/remote/" + filename

    manager = RemoteManager()

    assert _get_or_build_npu_artifact(manager, "npu_utils.so", lambda: b"so") == "/remote/npu_utils.so"
    assert manager.puts == [(b"so", "npu_utils.so", True)]


@patch.object(platform, "machine")
def test_get_machine_arch_normal_case(mock_machine):
    mock_machine.return_value = "x86_64"
    result = get_machine_arch()
    assert result == "x86_64"


@patch.object(platform, "machine")
def test_get_machine_arch_arm_case(mock_machine):
    mock_machine.return_value = "arm64"
    result = get_machine_arch()
    assert result == "aarch64"


@patch.object(platform, "machine")
def test_get_machine_arch_unknown_case(mock_machine):
    mock_machine.return_value = "unknown"
    with pytest.raises(KeyError):
        get_machine_arch()


def test_get_cann_version_file_hash_normal_case():
    test_version = "9.0.0"
    test_inner_version = "v100rc00"
    test_file_context = f"version={test_version}\ninnerversion={test_inner_version}".encode("utf-8")
    with patch("builtins.open", mock_open(read_data=test_file_context)):
        result = get_cann_version_file_hash()
        excepted_hash = hashlib.sha256(test_file_context).hexdigest()
        assert result == excepted_hash


def test_get_cann_version_file_hash_file_not_find_case():
    with patch("builtins.open") as mock_open_file:
        mock_open_file.side_effect = FileNotFoundError
        with pytest.raises(FileNotFoundError):
            get_cann_version_file_hash()
