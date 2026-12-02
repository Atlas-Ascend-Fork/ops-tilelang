# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT

"""Verify absolute-path selector loading without global import-path changes."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SELECTOR = Path(__file__).resolve().parents[1] / 'select_tests.py'

PROBE = """
import ast
import importlib.util
import sys
import types
from pathlib import Path

selector_path, repository, foreign_directory = map(Path, sys.argv[1:4])
shadow_kind = sys.argv[4]
foreign_module = None
if shadow_kind == "path":
    # Deliberately expose the decoy, never the selector/helper directory.
    sys.path.insert(0, str(foreign_directory))
elif shadow_kind == "module":
    foreign_module = types.ModuleType("initializer_annotations")
    def reject_foreign_helper(*args, **kwargs):
        raise AssertionError("foreign cached helper was called")
    foreign_module.safe_registration_annotations = reject_foreign_helper
    foreign_module.safe_type_expression = reject_foreign_helper
    sys.modules["initializer_annotations"] = foreign_module

original_path = list(sys.path)
assert str(selector_path.parent) not in original_path
spec = importlib.util.spec_from_file_location("selector_loaded_by_absolute_path", selector_path)
selector = importlib.util.module_from_spec(spec)
# Dataclasses resolve their defining module through sys.modules.
sys.modules[spec.name] = selector
spec.loader.exec_module(selector)
assert sys.path == original_path, (original_path, sys.path)
if foreign_module is not None:
    assert sys.modules["initializer_annotations"] is foreign_module

expected_helper = selector_path.with_name("initializer_annotations.py").resolve()
for function in (selector.safe_type_expression, selector.safe_registration_annotations):
    assert Path(function.__code__.co_filename).resolve() == expected_helper
assert selector.safe_type_expression(ast.parse("int", mode="eval").body, {}, set())
assert not selector.safe_type_expression(ast.parse("unknown()", mode="eval").body, {}, set())

result = selector.select_tests(repository, ["src/cann_ops_tilelang/foo.py"], [])
assert result.mode == "incremental", result
assert result.targets == ("tests/test_foo.py",), result
assert sys.path == original_path, (original_path, sys.path)
print("loaded adjacent helper without changing sys.path")
"""


class SelectorLoadingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='ops-tilelang-selector-loading-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.selector = self.root / 'isolated scripts' / 'select_tests.py'
        self.selector.parent.mkdir()
        shutil.copyfile(SELECTOR, self.selector)
        shutil.copyfile(
            SELECTOR.with_name('initializer_annotations.py'), self.selector.with_name('initializer_annotations.py')
        )
        self.foreign = self.root / 'foreign helpers'
        self.foreign.mkdir()
        (self.foreign / 'initializer_annotations.py').write_text(
            'raise AssertionError("foreign helper file was imported")\n', encoding='utf-8'
        )
        self.repository = self.root / 'repository'
        files = {
            'src/cann_ops_tilelang/__init__.py': '',
            'src/cann_ops_tilelang/foo.py': 'def foo():\n    return 1\n',
            'tests/test_foo.py': 'from cann_ops_tilelang.foo import foo\n',
        }
        for relative, source in files.items():
            path = self.repository / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source, encoding='utf-8')

    def test_absolute_path_load_does_not_require_helper_directory_on_sys_path(self):
        self._assert_loads('none')

    def test_foreign_helper_file_cannot_shadow_the_adjacent_helper(self):
        self._assert_loads('path')

    def test_cached_same_name_module_cannot_replace_the_adjacent_helper(self):
        self._assert_loads('module')

    def _assert_loads(self, shadow_kind):
        result = subprocess.run(
            [
                sys.executable,
                '-I',
                '-B',
                '-c',
                PROBE,
                str(self.selector),
                str(self.repository),
                str(self.foreign),
                shadow_kind,
            ],
            cwd=self.foreign,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(result.returncode, 0, f'{result.stdout}\n{result.stderr}')
        self.assertIn('loaded adjacent helper without changing sys.path', result.stdout)


if __name__ == '__main__':
    unittest.main()
