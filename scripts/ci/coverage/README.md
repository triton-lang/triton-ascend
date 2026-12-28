# Ascend Python coverage

**Ascend Python coverage** runs `pytest_ut`, `autotune_ut` and `reuse_ut` on A3 with
Python 3.11 when a pull request opens, reopens, or receives new commits.
A new run cancels any previous coverage run for the same PR.

For a manual run in GitHub Actions or a local run, choose files or directories
within those same three suites. Supply space-separated paths relative to
`third_party/ascend/unittest`, for example
`pytest_ut/test_01_vector_add.py pytest_ut/test_02_fused_softmax.py`.
Directories expand recursively to `test_*.py`. CI runs one file per visible NPU
at a time. Each file gets a fresh pytest process and a temporary Triton cache.
Files with no collected tests are reported separately. A run with no tests fails.
The job timeout is 300 minutes. Use smaller selections for shorter runs.

To reproduce locally, activate the NPU environment, load CANN, and install the
Triton-Ascend wheel built from this checkout. From the repository root run

```bash
python -m pip install coverage==7.18.0
python scripts/ci/coverage/run.py --workers 2 --output /tmp/ascend-coverage-001 \
  pytest_ut autotune_ut reuse_ut
```

Set `--workers` to at most the available NPU count (default 1).
Use a new output directory for each local run. CI publishes the following
artifacts on the Actions run summary page.

- `ascend-coverage-raw-a3-py3.11` contains `outputs.tar.gz`. Extract the ZIP
  and run `tar -tzf outputs.tar.gz` to list the original files.
- `ascend-coverage-a3-py3.11` contains the reports and per-file pytest logs. Extract the ZIP and open
  `html/index.html` alongside its assets.
- `ascend-precision-baseline` contains `test_case_map.json` and the matching
  `outputs/covstub/` source snapshot. After coverage succeeds, the CPU job
  builds the map and reports how many test files map to backend lines and functions.
  Files for which pytest collected no tests carry a `NO_TESTS` marker in the raw
  archive and are excluded from the map.

The XML, JSON and text reports cover Python files under
`third_party/ascend/backend`, including modules that were never loaded.
The summary combines statement and branch coverage. C++ and device code are
outside this measurement.

`outputs.tar.gz` includes the Python source snapshot in `outputs/covstub/backend`
and raw coverage databases under `outputs/triton-ascend@YYYYMMDD/<test>/`.
Raw records use installed wheel paths. The reporting step maps them back to
the checkout. A failed pytest invocation leaves a `FAILED` marker. The job
attempts to publish partial results before reporting failure.
