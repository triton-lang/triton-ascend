"""Read the pinned TA inventory for both matrix planning and pytest selection."""
import json
import os
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath

from openpyxl import load_workbook

FEATURE_ROOT = PurePosixPath("testcase/tritonfeaturecases")
LIBDEVICE = {"libdevice_simd_cases", "libdevice_simt_cases"}


def load_inventory(path, branch):
    suites = defaultdict(dict)
    timeouts = {}
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        for values in book["套件索引"].iter_rows(max_col=8, values_only=True):
            suite, indexed_branch, limit = values[1], values[2], values[7]
            if indexed_branch == branch and str(limit).isdigit():
                timeouts[suite] = int(limit)
        rows = book["用例明细"].values
        headers = next(rows)
        for values in rows:
            row = dict(zip(headers, values))
            if row["克隆分支"] != branch or row["整理结果"] != "保留":
                continue
            suite = row["套件"]
            node = row["仓库相对路径及 pytest 节点"].strip()
            file = PurePosixPath(node.partition("::")[0])
            mode = row["并行参数"]
            if (not file.is_relative_to(FEATURE_ROOT) or ".." in file.parts or file.suffix != ".py"
                    or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", suite)
                    or mode not in {"不加 -n", "未提供", "-n 16"}):
                raise ValueError(f"Invalid inventory entry at sequence {row['序号']}")
            parallel = mode == "-n 16"
            suites[suite].setdefault(parallel, []).append(node)
    finally:
        book.close()
    if not suites:
        raise ValueError(f"No retained entries for {branch}")
    return suites, timeouts


def plan():
    inventory, timeouts = load_inventory(os.environ["CASE_INVENTORY"], os.environ["CASES_BRANCH"])
    request = os.environ["SUITES"].split()
    names = list(inventory) if request == ["all"] else list(dict.fromkeys(request))
    if not names or any(not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", s) or s == "all" for s in names):
        raise ValueError("Select 'all' or space-separated suite names")
    matrix = []
    lines = ["| Suite | Inventory entries | Python |", "|---|---:|---|"]
    total = 0
    for suite in names:
        nodes = [node for group in inventory.get(suite, {}).values() for node in group]
        # Some logical suites span physical directories, or share one with another suite.
        directories = sorted({PurePosixPath(node).relative_to(FEATURE_ROOT).parts[0] for node in nodes})
        version = "3.12" if suite in LIBDEVICE else "3.11"
        matrix.append({
            "name": suite, "directories": " ".join(directories or [suite]), "python": version, "timeout":
            timeouts.get(suite, "")
        })
        lines.append(f"| {suite} | {len(nodes) if nodes else 'directory selection'} | {version} |")
        total += len(nodes)
    summary = f"Selected {len(names)} suites and {total} retained inventory entries on {os.environ['CASES_BRANCH']}."
    print(summary, flush=True)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as out:
        print(summary, "", *lines, sep="\n", file=out)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
        print("suites=" + json.dumps(matrix), file=out)
        print("pythons=" + json.dumps(sorted({s["python"] for s in matrix})), file=out)


if __name__ == "__main__":
    plan()
