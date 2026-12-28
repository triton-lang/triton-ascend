import pytest

from triton.backends.ascend.testing import ProfilerResultMismatchError, _collect_prof_result

pytestmark = pytest.mark.backend("none")


def _profile_batch(tmp_path, durations, *, strict=True):
    rows = "Name,Type,Duration(us)\nother,AI_CORE,100\n"
    rows += "".join(f"target,AI_CORE,{duration}\n" for duration in durations)
    (tmp_path / "kernel_details.csv").write_text(rows)
    return _collect_prof_result(tmp_path, [lambda: None, lambda: None], num_warmup=1, num_active=1,
                                target_kernel_name="target", _raise_on_mismatch=strict)


@pytest.mark.parametrize("count", [0, 3, 5])
def test_filtered_batch_mismatch_triggers_autotune_fallback(tmp_path, count):
    with pytest.raises(ProfilerResultMismatchError) as exc:
        _profile_batch(tmp_path, range(count))
    assert exc.value.target_kernel_name == "target"
    assert exc.value.expected_rows == 4
    assert exc.value.actual_rows == count


def test_short_batch_without_autotune_returns_infinite_timings(tmp_path):
    assert _profile_batch(tmp_path, [10, 20, 30], strict=False) == [float("inf")] * 2


def test_filtered_batch_excludes_each_warmup(tmp_path):
    assert _profile_batch(tmp_path, [10, 20, 30, 40]) == pytest.approx([0.02, 0.04])
