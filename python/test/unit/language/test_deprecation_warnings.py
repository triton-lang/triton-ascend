# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Import-time and access-time behaviour of the deprecated CANN math aliases.

``atan2`` / ``isfinited`` / ``finitef`` under ``triton.language.extra.cann.
extension`` are deprecated in favour of their ``libdevice`` counterparts. They
used to be imported eagerly, and ``_deprecated`` warns while decorating a
JITFunction, so a plain ``import triton`` printed three FutureWarnings for APIs
the caller never touched. They are resolved lazily now: importing triton stays
silent, the first access warns once per alias, and later accesses do not warn
again.
"""

import subprocess
import sys
import textwrap

import pytest

ALIASES = {
    "atan2": "triton.language.extra.cann.libdevice.atan2",
    "isfinited": "triton.language.extra.cann.libdevice.isfinited",
    "finitef": "triton.language.extra.cann.libdevice.finitef",
}


def _python(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
    )


def test_import_triton_warns_nothing():
    proc = _python("import triton")
    assert proc.returncode == 0, proc.stderr
    assert "FutureWarning" not in proc.stderr, proc.stderr


@pytest.mark.parametrize("alias", sorted(ALIASES))
def test_first_access_warns_once_and_keeps_the_jit_function(alias):
    proc = _python(
        f"""
        import warnings
        from triton.language.extra.cann import extension

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            first = getattr(extension, {alias!r})
            second = getattr(extension, {alias!r})

        print(len(caught))
        print(type(first).__name__, first is second)
        print(str(caught[0].message) if caught else "")
        """
    )
    assert proc.returncode == 0, proc.stderr
    count, identity, message = proc.stdout.strip().splitlines()
    assert count == "1", proc.stdout
    assert identity == "JITFunction True", proc.stdout
    assert f"extension.{alias} is deprecated" in message
    assert ALIASES[alias] in message


def test_unknown_attribute_still_raises():
    proc = _python(
        """
        from triton.language.extra.cann import extension
        try:
            extension.not_a_real_alias
        except AttributeError as exc:
            print("AttributeError", "not_a_real_alias" in str(exc))
        """
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "AttributeError True"
