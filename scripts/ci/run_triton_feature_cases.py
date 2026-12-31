"""Run selected TritonAutomation pytest suites from testcase/tritonfeaturecases."""
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import torch
import torch_npu  # noqa: F401

from triton_feature_inventory import FEATURE_ROOT, load_inventory

# JUnit errors contain private source lines. Only emit dependency identifiers.
PUBLIC_MODULE = r"(?:triton|numpy|scipy|pandas|torch|torch_npu)(?:\.[A-Za-z_]\w*)*"
IMPORT_ERROR = re.compile(
    rf"^(?:E\s+)?(?:ImportError: cannot import name '([A-Za-z_]\w*)' from '({PUBLIC_MODULE})'"
    rf"|ModuleNotFoundError: No module named '({PUBLIC_MODULE})')", re.MULTILINE)
OPTIONAL_COMMUNITY_IMPORTS = {
    "triton._internal_testing.is_hip_gfx11",
    "triton._internal_testing.is_hip_gfx12",
    "triton.tools.triton_to_gluon_translater",
}


def public_import_errors(message):
    return {module or f"{package}.{symbol}" for symbol, package, module in IMPORT_ERROR.findall(message)}


def write_summary(message):
    print(message, flush=True)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as stream:
        print(message, file=stream)


def community_collection_skips(cwd, options, nodes):
    # A single uncollectable explicit node can abort pytest before any healthy tests run.
    # Probe all selected nodes once, without starting xdist workers or running test bodies.
    print(f"Checking collection of {len(nodes)} community entries", flush=True)
    arguments = [*options, "--collect-only", "--rootdir=.", "-o", "junit_family=xunit1", "--", *nodes]
    status, report = run_pytest(cwd, arguments)
    blocked = {}
    if status in (1, 2, 4) and report is not None:
        for case in report.findall("testcase"):
            error = case.find("error[@message='collection failure']")
            if case.get("classname") or not case.get("file") or error is None:
                continue
            # Only the final exception explains why collection stopped.
            last_line = (error.text or "").rstrip().rpartition("\n")[2]
            for reason in public_import_errors(last_line) & OPTIONAL_COMMUNITY_IMPORTS:
                blocked[case.attrib["file"]] = reason
    return blocked


def pytest_batches(suite, inventory):
    checkout = Path(os.environ["CASES_CHECKOUT"])
    if suite not in inventory:
        # Preserve manual runs of directory suites outside the pinned inventory.
        yield suite, checkout / FEATURE_ROOT / suite, ["."]
        return

    cwd = checkout
    groups = inventory[suite]
    options = ["--continue-on-collection-errors"]
    if suite == "triton_community_cases":
        root = FEATURE_ROOT / suite
        cwd = checkout / root
        groups = {mode: [str(Path(node).relative_to(root)) for node in nodes] for mode, nodes in groups.items()}
        options += ["--device=npu", "--import-mode=importlib"]
        blocked = community_collection_skips(cwd, options, [node for nodes in groups.values() for node in nodes])
        options += [f"--timeout={os.environ['COMMUNITY_CASE_TIMEOUT_SECONDS']}", "--timeout-method=signal"]
    else:
        blocked = {}
    if suite == "indirect_operator_cases":
        options.append("--ptfile_path=/data/PytorchFile/indirect_operator_cases")

    for parallel, selected in groups.items():
        mode = "-n 16" if parallel else "不加 -n"
        nodes = []
        reasons = Counter()
        for node in selected:
            reason = blocked.get(node.partition("::")[0])
            if reason:
                reasons[reason] += 1
            else:
                nodes.append(node)
        if reasons:
            details = ", ".join(f"{reason} ({count})" for reason, count in sorted(reasons.items()))
            write_summary(f"{suite} ({mode}): skipped {len(selected) - len(nodes)}/{len(selected)} inventory entries "
                          f"due to unavailable imports: {details}. Remaining entries: {len(nodes)}.")
        if nodes:
            workers = ["-n", "16", "--max-worker-restart=0"] if parallel else []
            label = f"{suite} ({mode}, {len(nodes)} entries)"
            yield label, cwd, [*options, *workers, "--", *nodes]


def run_pytest(cwd, arguments):
    with TemporaryDirectory(dir=os.environ["RUNNER_TEMP"]) as temp, os.fdopen(os.dup(sys.stdout.fileno()), "w") as log:
        report = Path(temp) / "results.xml"
        ci_dir = str(Path(__file__).resolve().parent)
        env = dict(os.environ, TMPDIR=temp, COMMUNITY_PROGRESS_FD=str(log.fileno()))
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (ci_dir, env.get("PYTHONPATH"))))
        # Pytest tracebacks and compiler diagnostics can contain private kernel source.
        result = subprocess.run(
            [
                sys.executable, "-m", "pytest", "-p", "triton_community_progress", "-s", "--tb=short",
                f"--junitxml={report}", *arguments
            ],
            cwd=cwd,
            env=env,
            pass_fds=(log.fileno(), ),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        try:
            suite_xml = ElementTree.parse(report).getroot().find("testsuite")
        except (FileNotFoundError, ElementTree.ParseError):
            suite_xml = None
        return result.returncode, suite_xml


def save_public_junit(directory, suite, label, arguments, report):
    # Private JUnit can contain source, tracebacks, parameter values and captured output.
    # Rebuild the public report from counts, outcomes and known inventory selectors.
    selectors = {}
    if "--" in arguments:
        for node in arguments[arguments.index("--") + 1:]:
            path, *names = node.split("::")
            key = ".".join([path.removesuffix(".py").replace("/", "."), *names])
            selectors[key] = node

    totals = {key: str(int(report.attrib[key])) for key in ("tests", "failures", "errors", "skipped")}
    public = ElementTree.Element("testsuite", name=label, time=str(float(report.attrib["time"])), **totals)
    for index, case in enumerate(report.findall("testcase"), 1):
        name = case.get("name", "").partition("[")[0]
        key = ".".join(filter(None, (case.get("classname"), name)))
        selector = selectors.get(key) or selectors.get(case.get("classname"))
        public_name = f"{selector} #{index}" if selector else f"case-{index}"
        testcase = ElementTree.SubElement(public, "testcase", classname=suite, name=public_name,
                                          time=str(float(case.get("time", "0"))))
        for result in case:
            if result.tag in ("failure", "error", "skipped"):
                message = "TIMEOUT" if "from pytest-timeout." in result.get("message", "") else result.tag
                ElementTree.SubElement(testcase, result.tag, message=message)

    mode = "xdist" if "-n" in arguments else "serial"
    destination = Path(directory) / f"{suite}-{mode}.xml"
    temporary = destination.with_suffix(".tmp")
    ElementTree.ElementTree(public).write(temporary, encoding="utf-8", xml_declaration=True)
    temporary.replace(destination)


def run_batch(suite, label, cwd, arguments):
    print(f"Running {label}", flush=True)
    status, report = run_pytest(cwd, arguments)
    if report is None:
        write_summary(f"{label}: pytest exited with code {status} without a complete report")
        return status or 1
    if directory := os.environ.get("CASE_REPORT_DIR"):
        save_public_junit(directory, suite, label, arguments, report)
    counts = ", ".join(f"{key}={int(report.attrib[key])}" for key in ("tests", "failures", "errors", "skipped"))
    summary = f"{label}: {counts}"
    missing = set()
    for error in report.iter("error"):
        missing.update(public_import_errors(error.text or ""))
    if missing:
        summary += "\nFailed imports: " + ", ".join(sorted(missing))
    write_summary(summary)
    return status


def main():
    suite = os.environ["CASE_SUITE"]
    inventory, _ = load_inventory(os.environ["CASE_INVENTORY"], os.environ["CASES_BRANCH"])
    if torch.npu.device_count() < 1:
        sys.exit("No Ascend NPU is visible to the runner")
    selected = sum(map(len, inventory.get(suite, {}).values()))
    write_summary(f"{suite}: {selected} retained inventory entries" if suite in
                  inventory else f"Directory run: {suite}")
    status = 0
    for label, cwd, arguments in pytest_batches(suite, inventory):
        batch_status = run_batch(suite, label, cwd, arguments)
        if batch_status and not status:
            status = batch_status
    if directory := os.environ.get("CASE_REPORT_DIR"):
        (Path(directory) / "exit-code.txt").write_text(f"{status}\n", encoding="utf-8")
    return status


if __name__ == "__main__":
    sys.exit(main())
