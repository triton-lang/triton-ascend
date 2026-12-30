"""Run selected TritonAutomation pytest suites from testcase/tritonfeaturecases."""
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import torch
import torch_npu  # noqa: F401


def run_suite(suite, devices):
    options = []
    if suite == "triton_community_cases":
        # This suite binds xdist workers to NPUs and contains duplicate module names.
        options = ["--device=npu", "--import-mode=importlib", "-n", str(devices), "--max-worker-restart=0"]
    print(f"Running {suite}", flush=True)
    with TemporaryDirectory(dir=os.environ["RUNNER_TEMP"]) as temp:
        report = Path(temp) / "results.xml"
        # Pytest tracebacks and compiler diagnostics can contain private kernel source.
        result = subprocess.run(
            [
                sys.executable, "-m", "pytest", *options, "-s", "--tb=short", f"--junitxml={report}", ".",
            ],
            cwd=suite,
            env=dict(os.environ, TMPDIR=temp),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        status = result.returncode
        try:
            totals = ElementTree.parse(report).getroot().find("testsuite").attrib
            counts = ", ".join(f"{key}={int(totals[key])}" for key in ("tests", "failures", "errors", "skipped"))
            summary = f"{suite}: {counts}"
        except (FileNotFoundError, ElementTree.ParseError):
            summary = f"{suite}: pytest exited with code {status} without a complete report"
            status = status or 1
        print(summary)
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as stream:
            print(summary, file=stream)
        return status


def main():
    suites = dict.fromkeys(os.environ["SUITES"].split())
    if not suites:
        sys.exit("Select at least one TritonAutomation suite")
    devices = torch.npu.device_count()
    if devices < 1:
        sys.exit("No Ascend NPU is visible to the runner")
    status = 0
    for suite in suites:
        suite_status = run_suite(suite, devices)
        if suite_status and not status:
            status = suite_status
    return status


if __name__ == "__main__":
    sys.exit(main())
