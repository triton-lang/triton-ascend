"""Collect Ascend backend coverage separately for each pytest file."""
import argparse
import os
import subprocess
import sys
import sysconfig
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from coverage import Coverage

CONFIG = Path(__file__).resolve().with_name("coveragerc")
ROOT = CONFIG.parents[3]
SOURCE = Path("third_party/ascend/backend")
TESTS = Path("third_party/ascend/unittest")


def test_files(targets):
    files = set()
    for target in targets:
        path = (TESTS / target).resolve()
        if not path.is_relative_to(ROOT / TESTS):
            sys.exit(f"Target outside {TESTS}: {target}")
        matches = sorted(path.rglob("test_*.py")) if path.is_dir() else [path]
        if not matches:
            sys.exit(f"No tests in {target}")
        for match in matches:
            if not match.is_file() or not match.match("test_*.py") or not match.resolve().is_relative_to(ROOT / TESTS):
                sys.exit(f"Invalid test file: {match}")
            files.add(match.relative_to(ROOT))
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New report directory")
    parser.add_argument("targets", nargs="+", help=f"Files or directories relative to {TESTS}")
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
    env = dict(os.environ, ASCEND_COVERAGE_SOURCE=str(installed), COVERAGE_RCFILE=str(CONFIG),
               TRITON_ALWAYS_COMPILE="1")
    failed = []
    for test in files:
        folder = root / "__".join(test.with_suffix("").parts)
        folder.mkdir(parents=True)
        env["COVERAGE_FILE"] = str(folder / "coverage")
        print(f"Running {test}", flush=True)
        result = subprocess.run([sys.executable, "-m", "coverage", "run", "-m", "pytest", "-q", str(test)], env=env)
        if result.returncode or not any(folder.glob("coverage.*")):
            (folder / "FAILED").touch()
            failed.append(test)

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
    print(f"Reports: {out} | Files: {len(files)} | Failed: {len(failed)}")
    if failed:
        sys.exit("Failed: " + ", ".join(map(str, failed)))


if __name__ == "__main__":
    main()
