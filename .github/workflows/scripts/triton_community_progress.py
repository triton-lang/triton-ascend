"""Show pytest progress for public inventory selectors without printing private test output."""
import os


def pytest_configure(config):
    if not hasattr(config, "workerinput"):
        config.pluginmanager.register(CommunityProgress(config.args, int(os.environ["COMMUNITY_PROGRESS_FD"])))


class CommunityProgress:

    def __init__(self, selectors, fd):
        self.fd = fd
        self.selectors = set(selectors)
        self.files = {selector.partition("::")[0] for selector in selectors}
        self.started = 0
        self.active = {}

    def emit(self, line):
        os.write(self.fd, (line + "\n").encode())

    def pytest_collectstart(self, collector):
        if collector.nodeid in self.files:
            self.emit(f"COLLECT {collector.nodeid}")

    def pytest_runtest_logstart(self, nodeid):
        self.started += 1
        # Parameter IDs can contain private data. Log only a selector from the inventory.
        selector = nodeid.partition("[")[0]
        if selector not in self.selectors:
            file = selector.partition("::")[0]
            selector = file if file in self.files else "selected case"
        self.active[nodeid] = f"[{self.started}] {selector}"
        self.emit(f"START {self.active[nodeid]}")

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.failed or report.skipped:
            outcome = report.outcome.upper()
            if report.failed and "from pytest-timeout." in report.longreprtext:
                outcome = "TIMEOUT"
            if hasattr(report, "wasxfail"):
                outcome = "XFAIL" if report.skipped else "XPASS"
            label = self.active.get(report.nodeid, "selected case")
            self.emit(f"{outcome} {label} ({report.when}, {report.duration:.2f}s)")

    def pytest_runtest_logfinish(self, nodeid):
        self.active.pop(nodeid, None)
