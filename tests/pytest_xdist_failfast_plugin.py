"""xdist fail-fast pytest plugin for ops-tilelang.

PR workers stop before starting queued tests. Other parallel runs with
``-x`` retain the controller's SIGINT behavior.
"""

import os
import signal
import tempfile
import threading
from pathlib import Path

import pytest


def pytest_configure(config):
    stop_file = getattr(config, 'workerinput', {}).get('ut_stop_file')
    if stop_file:
        config.pluginmanager.register(_StopQueuedTests(Path(stop_file)))
        return

    num_processes = getattr(config.option, 'numprocesses', None)
    maxfail = getattr(config.option, 'maxfail', 0)
    should_interrupt_on_fail = maxfail == 1 and num_processes
    if not should_interrupt_on_fail:
        return

    if hasattr(config.option, 'maxworkerrestart'):
        config.option.maxworkerrestart = 0
    if hasattr(config, 'workerinput'):
        return

    if not config.pluginmanager.has_plugin('tk_xdist_failfast'):
        plugin = _StopOnFailPlugin(config) if os.getenv('UT_FAIL_FAST') == '1' else _InterruptOnFailPlugin()
        config.pluginmanager.register(plugin, 'tk_xdist_failfast')


class _StopOnFailPlugin:
    def __init__(self, config):
        # Local xdist workers share the filesystem. Keep concurrent runs isolated.
        directory = tempfile.TemporaryDirectory(prefix='ops-ut-')
        config.add_cleanup(directory.cleanup)
        self.stop_file = Path(directory.name) / 'failed'
        self.worker_crashed = False

    def pytest_testnodedown(self, error):
        if error is not None:
            self.worker_crashed = True

    def pytest_sessionfinish(self, session, exitstatus):
        # A worker can die during collection before xdist has a test failure to report.
        if self.worker_crashed and exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_configure_node(self, node):
        node.workerinput['ut_stop_file'] = str(self.stop_file)

    def pytest_runtest_logreport(self, report):
        if report.failed and not self.stop_file.exists():
            self.stop_file.touch()


class _StopQueuedTests:
    def __init__(self, stop_file):
        self.stop_file = stop_file

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_protocol(self, item):
        if not self.stop_file.exists():
            return None
        item.session.shouldstop = 'Another worker already reported a failure'
        return True


class _InterruptOnFailPlugin:
    """Controller-side plugin that turns the first failure into SIGINT."""

    def __init__(self):
        self.triggered = False
        self.first_failure_report = None
        self.timer = None
        self.session_finished = False

    def pytest_runtest_logreport(self, report):
        if self.triggered:
            return
        if report.when not in ('setup', 'call', 'teardown') or not report.failed:
            return

        self.triggered = True
        self.first_failure_report = report
        self.timer = threading.Timer(0.1, self._interrupt_pytest_session)
        self.timer.start()

    def pytest_sessionfinish(self, session, exitstatus):
        self.session_finished = True
        if self.timer is not None:
            self.timer.cancel()

    def pytest_terminal_summary(self, terminalreporter, config):
        if self.first_failure_report is None:
            return

        # The full traceback is already printed by pytest's native FAILURES
        # section (the failure report reaches the controller before the
        # delayed SIGINT fires), so only point at the triggering test here.
        terminalreporter.section('First Failure Before Session Interrupt')
        terminalreporter.write_line(self.first_failure_report.nodeid)

    def _interrupt_pytest_session(self):
        if self.session_finished:
            return
        os.kill(os.getpid(), signal.SIGINT)
