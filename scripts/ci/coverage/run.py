"""Collect Ascend backend coverage separately for each pytest file."""
import argparse
import os
import subprocess
import sys
import sysconfig
import tarfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory

from coverage import Coverage

CONFIG = Path(__file__).resolve().with_name("coveragerc")
ROOT = CONFIG.parents[3]
SOURCE = Path("third_party/ascend/backend")
TESTS = Path("third_party/ascend/unittest")
SUITES = ("pytest_ut", "autotune_ut", "reuse_ut")


def in_coverage_suite(path):
    return any(path.is_relative_to(ROOT / TESTS / suite) for suite in SUITES)


def test_files(targets):
    files = set()
    for target in targets:
        path = (ROOT / TESTS / target).resolve()
        if not in_coverage_suite(path):
            sys.exit(f"Coverage target must be under {', '.join(SUITES)} in {TESTS}: {target}")
        matches = sorted(path.rglob("test_*.py")) if path.is_dir() else [path]
        if not matches:
            sys.exit(f"No tests in {target}")
        for match in matches:
            if not match.is_file() or not match.match("test_*.py") or not in_coverage_suite(match.resolve()):
                sys.exit(f"Invalid test file: {match}")
            files.add(match.relative_to(ROOT))
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New report directory")
    parser.add_argument("--workers", type=int, default=1, help="Parallel files, one per visible NPU")
    parser.add_argument("targets", nargs="+",
                        help=f"Files or directories under {', '.join(SUITES)}, relative to {TESTS}")
    args = parser.parse_args()
    out = args.output.resolve()
    os.chdir(ROOT)
    files = test_files(args.targets)
    installed = Path(sysconfig.get_path("platlib")) / "triton/backends/ascend"
    sources = sorted(SOURCE.rglob("*.py"))
    for src in sources:
        wheel_file = installed / src.relative_to(SOURCE)
        if not wheel_file.is_file() or wheel_file.read_bytes() != src.read_bytes():
            sys.exit(f"Install the wheel from this checkout before collecting coverage: {src}")

    out.mkdir(parents=True)
    date = datetime.now(timezone.utc).strftime("%Y%m%d")
    root = out / "outputs" / f"triton-ascend@{date}"
    env = dict(os.environ, ASCEND_COVERAGE_SOURCE=str(installed), COVERAGE_RCFILE=str(CONFIG))
    if args.workers < 1:
        parser.error("--workers must be positive")
    devices = Queue()
    if args.workers > 1:
        import torch
        import torch_npu  # noqa: F401

        count = torch.npu.device_count()
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        ids = visible.split(",") if visible else list(map(str, range(count)))
        if args.workers > min(count, len(ids)):
            parser.error(f"Requested {args.workers} workers but only {count} NPUs are visible")
        for device in ids[:args.workers]:
            devices.put(device)

    logs = out / "logs"
    logs.mkdir()

    def run_file(test):
        name = "__".join(test.with_suffix("").parts)
        folder = root / name
        folder.mkdir(parents=True)
        child = dict(env, COVERAGE_FILE=str(folder / "coverage"))
        device = devices.get() if args.workers > 1 else None
        try:
            if device is not None:
                child["ASCEND_RT_VISIBLE_DEVICES"] = device
            print(f"Running {test} on NPU {device or 'default'}", flush=True)
            # Start cold, but preserve normal cache behavior within each test file.
            with TemporaryDirectory() as cache, (logs / f"{name}.log").open("w") as log:
                child["TRITON_CACHE_DIR"] = cache
                result = subprocess.run(
                    [sys.executable, "-m", "coverage", "run", "-m", "pytest", "-q",
                     str(test)],
                    env=child,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            # Directory discovery includes helpers such as test_common.py.
            if result.returncode == 5:
                (folder / "NO_TESTS").touch()
                print(f"NO TESTS {test}", flush=True)
                return "empty"
            if result.returncode or not any(folder.glob("coverage.*")):
                (folder / "FAILED").touch()
                print(f"FAILED {test}", flush=True)
                return "failed"
            print(f"PASSED {test}", flush=True)
            return "passed"
        finally:
            if device is not None:
                devices.put(device)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = dict(zip(files, pool.map(run_file, files)))
    failed = [test for test, status in results.items() if status == "failed"]
    empty = list(results.values()).count("empty")
    if empty == len(files):
        sys.exit("No tests collected")

    # Keep the per-file databases for test selection, even on a failed run.
    with tarfile.open(out / "outputs.tar.gz", "w:gz") as archive:
        archive.add(root, arcname=f"outputs/{root.name}")
        for src in sources:
            archive.add(src, arcname=Path("outputs/covstub/backend") / src.relative_to(SOURCE))

    # Combine wheel paths against this checkout and count unexecuted modules too.
    os.environ["ASCEND_COVERAGE_SOURCE"] = str(SOURCE.resolve())
    cov = Coverage(config_file=str(CONFIG), data_file=str(out / ".coverage"), data_suffix=False)
    cov.combine(data_paths=[str(p) for p in root.glob("*/coverage.*")], strict=True, keep=True)
    cov.save()
    if not any(cov.get_data().lines(str(src.resolve())) for src in sources):
        sys.exit("No backend lines recorded. Check wheel paths and coverage mapping.")
    with (out / "summary.txt").open("w") as summary:
        cov.report(file=summary)
    cov.xml_report(outfile=str(out / "coverage.xml"))
    cov.json_report(outfile=str(out / "coverage.json"))
    cov.html_report(directory=str(out / "html"))
    print((out / "summary.txt").read_text().splitlines()[-1])
    print(f"Reports: {out} | Files: {len(files)} | No tests: {empty} | Failed: {len(failed)}")
    if failed:
        sys.exit("Failed: " + ", ".join(map(str, failed)))


if __name__ == "__main__":
    main()
