"""Run selected TritonAutomation pytest suites from testcase/tritonfeaturecases."""
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import torch
import torch_npu  # noqa: F401


def pytest_batches(suite):
    if suite != "triton_community_cases":
        yield suite, sys.executable, ["."]
        return

    from openpyxl import load_workbook

    work = Path(os.environ["COMMUNITY_WORK"])
    branch = os.environ["CASES_BRANCH"]
    groups = {"不加 -n": [], "-n 16": []}
    prefix = f"testcase/tritonfeaturecases/{suite}/"
    book = load_workbook(work / "inventory.xlsx", read_only=True, data_only=True)
    try:
        rows = book["用例明细"].values
        headers = next(rows)
        for values in rows:
            row = dict(zip(headers, values))
            if row["克隆分支"] != branch or row["套件"] != suite or row["整理结果"] != "保留":
                continue
            target = row["仓库相对路径及 pytest 节点"].strip()
            if not target.startswith(prefix) or row["并行参数"] not in groups:
                raise ValueError(f"Unsupported community inventory entry at sequence {row['序号']}")
            groups[row["并行参数"]].append(target[len(prefix):])
    finally:
        book.close()
    if not any(groups.values()):
        raise ValueError(f"No retained entries for {suite} on {branch} in the TA 3.10 inventory")

    for mode, nodes in groups.items():
        if nodes:
            options = ["--device=npu", "--import-mode=importlib"]
            if mode == "-n 16":
                options.extend(["-n", "16", "--max-worker-restart=0"])
            label = f"{suite} ({mode}, {len(nodes)} entries)"
            yield label, str(work / "venv/bin/python"), [*options, "--", *nodes]


def run_batch(suite, label, python, arguments):
    print(f"Running {label}", flush=True)
    with TemporaryDirectory(dir=os.environ["RUNNER_TEMP"]) as temp:
        report = Path(temp) / "results.xml"
        env = dict(os.environ, TMPDIR=temp)
        if python != sys.executable:
            bin_dir = Path(python).parent
            env.update(VIRTUAL_ENV=str(bin_dir.parent), PATH=f"{bin_dir}{os.pathsep}{env['PATH']}")
        # Pytest tracebacks and compiler diagnostics can contain private kernel source.
        result = subprocess.run(
            [python, "-m", "pytest", "-s", "--tb=short", f"--junitxml={report}", *arguments],
            cwd=suite,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        status = result.returncode
        try:
            totals = ElementTree.parse(report).getroot().find("testsuite").attrib
            counts = ", ".join(f"{key}={int(totals[key])}" for key in ("tests", "failures", "errors", "skipped"))
            summary = f"{label}: {counts}"
        except (FileNotFoundError, ElementTree.ParseError):
            summary = f"{label}: pytest exited with code {status} without a complete report"
            status = status or 1
        print(summary)
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as stream:
            print(summary, file=stream)
        return status


def main():
    suites = dict.fromkeys(os.environ["SUITES"].split())
    if not suites:
        sys.exit("Select at least one TritonAutomation suite")
    if torch.npu.device_count() < 1:
        sys.exit("No Ascend NPU is visible to the runner")
    status = 0
    for suite in suites:
        for label, python, arguments in pytest_batches(suite):
            batch_status = run_batch(suite, label, python, arguments)
            if batch_status and not status:
                status = batch_status
    return status


if __name__ == "__main__":
    sys.exit(main())
