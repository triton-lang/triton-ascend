# Ascend Python coverage

**Ascend Python coverage** runs `pytest_ut/test_01_vector_add.py` on A3 with
Python 3.11 when a pull request opens, reopens, or receives new commits.
A new run cancels any previous coverage run for the same PR.

For a manual run in GitHub Actions, supply space-separated paths relative to
`third_party/ascend/unittest`, for example
`pytest_ut/test_01_vector_add.py pytest_ut/test_02_fused_softmax.py`.
Directories expand recursively to `test_*.py`. Each file starts a fresh pytest
process with forced Triton compilation. Start with a few files since the
integration job has a 300-minute timeout.

To reproduce locally, activate the NPU environment, load CANN, and install the
Triton-Ascend wheel built from this checkout. From the repository root run

```bash
python -m pip install coverage==7.18.0
python scripts/ci/coverage/run.py --output /tmp/ascend-coverage-001 \
  pytest_ut/test_01_vector_add.py pytest_ut/test_02_fused_softmax.py
```

Use a new output directory for each local run. CI publishes two separate
artifacts on the Actions run summary page.

- `ascend-coverage-raw-a3-py3.11` contains `outputs.tar.gz`. Extract the ZIP
  and run `tar -tzf outputs.tar.gz` to list the original files.
- `ascend-coverage-a3-py3.11` contains the reports. Extract the ZIP and open
  `html/index.html` alongside its assets.

The XML, JSON and text reports cover Python files under
`third_party/ascend/backend`, including modules that were never loaded.
The summary combines statement and branch coverage. C++ and device code are
outside this measurement.

`outputs.tar.gz` includes the Python source snapshot in `outputs/covstub/backend`
and raw coverage databases under `outputs/triton-ascend@YYYYMMDD/<test>/`.
Raw records use installed wheel paths. The reporting step maps them back to
the checkout. A failed pytest invocation leaves a `FAILED` marker. The job
attempts to publish partial results before reporting failure.
