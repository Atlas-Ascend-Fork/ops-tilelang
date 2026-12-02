# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT

"""Exercise Git execution through the selectors' public entry points."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1]
COMMIT = 'a' * 40


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f'git_execution_{name}', SCRIPTS / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: module}):
        spec.loader.exec_module(module)
    return module


class GitExecutionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='ops-tilelang-git-execution-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / 'repository with spaces'
        files = {
            'src/cann_ops_tilelang/__init__.py': 'from .foo import foo\n',
            'src/cann_ops_tilelang/foo.py': 'def foo():\n    return 1\n',
            'tests/test_foo.py': 'from cann_ops_tilelang import foo\n',
        }
        for relative, source in files.items():
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source, encoding='utf-8')
        self.selectors = {
            'base': _load_script('select_base_ref'),
            'tests': _load_script('select_tests'),
        }

    def test_missing_git_returns_conservative_result_without_starting_a_process(self):
        for name in self.selectors:
            with self.subTest(selector=name):
                with patch('shutil.which', return_value=None) as which, patch('subprocess.run') as run:
                    result = self._select(name)
                self._assert_conservative(name, result)
                which.assert_called_once_with('git')
                run.assert_not_called()

    def test_resolved_executable_and_repository_paths_keep_spaces_in_single_arguments(self):
        relative_executable = Path('git tools') / 'git executable'
        absolute_executable = str(relative_executable.resolve())

        def completed(command, **kwargs):
            if command[3] == 'rev-parse':
                return subprocess.CompletedProcess(command, 0, stdout=COMMIT + '\n', stderr='')
            return subprocess.CompletedProcess(command, 128, stdout='', stderr='cannot read object database')

        for name in self.selectors:
            with self.subTest(selector=name):
                with (
                    patch('shutil.which', return_value=str(relative_executable)) as which,
                    patch('subprocess.run', side_effect=completed) as run,
                ):
                    result = self._select(name)
                if name == 'base':
                    self.assertEqual(result, COMMIT)
                else:
                    self._assert_conservative(name, result)
                self.assertGreater(run.call_count, 0)
                self.assertEqual(which.call_count, run.call_count)
                for call in run.call_args_list:
                    command = call.args[0]
                    self.assertIsInstance(command, list)
                    self.assertEqual(command[:2], [absolute_executable, '-C'])
                    self.assertEqual(Path(command[2]).resolve(), self.root.resolve())
                    self.assertTrue(Path(command[0]).is_absolute())
                    self.assertFalse(call.kwargs.get('shell', False))
                self.assertEqual(
                    run.call_args_list[0].args[0][3:], ['rev-parse', '--verify', '--quiet', 'HEAD^{commit}']
                )

    def test_git_oserror_returns_conservative_result(self):
        executable = str(self.root / 'git tools' / 'git executable')
        for name in self.selectors:
            with self.subTest(selector=name):
                with (
                    patch('shutil.which', return_value=executable),
                    patch('subprocess.run', side_effect=OSError('executable is unavailable')) as run,
                ):
                    result = self._select(name)
                self._assert_conservative(name, result)
                run.assert_called_once()

    def test_git_availability_is_resolved_for_each_selection(self):
        executable = str(self.root / 'git tools' / 'git executable')
        for name in self.selectors:
            with self.subTest(selector=name):
                with (
                    patch('shutil.which', side_effect=[None, executable]) as which,
                    patch(
                        'subprocess.run', return_value=subprocess.CompletedProcess([], 128, stdout='', stderr='')
                    ) as run,
                ):
                    self._assert_conservative(name, self._select(name))
                    self._assert_conservative(name, self._select(name))
                self.assertEqual(which.call_count, 2)
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0][0], str(Path(executable).resolve()))

    def _select(self, name):
        selector = self.selectors[name]
        if name == 'base':
            return selector.select_base_ref(self.root, base_ref='HEAD')
        return selector.select_tests(self.root, ['src/cann_ops_tilelang/__init__.py'], [], base_ref='HEAD')

    def _assert_conservative(self, name, result):
        if name == 'base':
            self.assertIsNone(result)
        else:
            self.assertEqual(result.mode, 'full', result)
            self.assertEqual(result.targets, ('tests',))


if __name__ == '__main__':
    unittest.main()
