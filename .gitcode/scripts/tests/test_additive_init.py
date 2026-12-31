# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT

"""CPU regressions for additive exports and Python's import-time behavior."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import test_select_tests as selector_tests


class AdditiveInitTests(unittest.TestCase):
    def setUp(self):
        # Compose the existing fixture instead of inheriting its test methods.
        self.fixture = self._new_fixture()

    def test_new_child_module_cannot_replace_existing_public_callable(self):
        for namespace in (False, True):
            with self.subTest(namespace=namespace):
                self._check_implicit_child_shadow(indirect=False, namespace=namespace)

    def test_transitive_child_import_cannot_replace_existing_public_callable(self):
        self._check_implicit_child_shadow(indirect=True)

    def test_shared_state_initializers_run_full_scope(self):
        fixture = self.fixture
        self._write_state_base()
        fixture.init_git_base()
        self._assert_fixture_test('existing', passes=True)
        fixture.write('src/cann_ops_tilelang/__init__.py', 'from .ops import bar, foo\nfrom .newop import added\n')
        fixture.write(
            'tests/test_added.py', 'from cann_ops_tilelang import added\ndef test_added():\n    assert added() == 3\n'
        )
        changed = ['src/cann_ops_tilelang/__init__.py', 'src/cann_ops_tilelang/newop.py', 'tests/test_added.py']
        sources = {
            'attribute_write': 'state.VALUE = 2\n',
            'augmented_write': 'state.VALUE += 1\n',
            'subscript_write': 'state.TABLE["value"] = 2\n',
            'setter_call': 'state.set_value(2)\n',
            'local_helper_call': 'def install():\n    state.VALUE = 2\ninstall()\n',
            'aliased_call': 'initialize = state.set_value\ninitialize(2)\n',
            'class_body': 'class Initialize:\n    state.VALUE = 2\n',
        }
        for label, source in sources.items():
            with self.subTest(initializer=label):
                fixture.write(
                    'src/cann_ops_tilelang/newop.py',
                    'from . import state\n' + source + 'def added():\n    return 3\n',
                )
                self._assert_fixture_test('added', passes=True)
                self._assert_fixture_test('existing', passes=False)
                fixture.assert_selection(changed, 'full', ['tests'], base_ref='HEAD')

    def test_definition_time_calls_run_full_scope(self):
        fixture = self.fixture
        self._write_state_base()
        fixture.init_git_base()
        self._assert_fixture_test('existing', passes=True)
        fixture.write('src/cann_ops_tilelang/__init__.py', 'from .ops import bar, foo\nfrom .newop import added\n')
        fixture.write(
            'tests/test_added.py', 'from cann_ops_tilelang import added\ndef test_added():\n    assert added() == 3\n'
        )
        changed = ['src/cann_ops_tilelang/__init__.py', 'src/cann_ops_tilelang/newop.py', 'tests/test_added.py']
        sources = {
            'default_argument': 'def added(value=state.set_value(2)):\n    return 3\n',
            'evaluated_annotation': 'def added(value: state.set_value(2) = None):\n    return 3\n',
            'decorator': (
                'def register(fn):\n    state.VALUE = 2\n    return fn\n@register\ndef added():\n    return 3\n'
            ),
        }
        for label, source in sources.items():
            with self.subTest(initializer=label):
                fixture.write('src/cann_ops_tilelang/newop.py', 'from . import state\n' + source)
                self._assert_fixture_test('added', passes=True)
                # Python 3.14+ defers annotation evaluation; the static policy
                # may still conservatively reject this unverified expression.
                deferred_annotation = label == 'evaluated_annotation' and sys.version_info >= (3, 14)
                self._assert_fixture_test('existing', passes=deferred_annotation)
                fixture.assert_selection(changed, 'full', ['tests'], base_ref='HEAD')

    def test_reordering_existing_imports_with_a_new_export_runs_full_scope(self):
        fixture = self.fixture
        fixture.write('src/cann_ops_tilelang/state.py', 'VALUE = 0\n')
        fixture.write(
            'src/cann_ops_tilelang/ops/bar.py', 'from .. import state\nstate.VALUE = 1\ndef bar():\n    return 2\n'
        )
        fixture.write(
            'src/cann_ops_tilelang/ops/foo.py',
            'from .. import state\nCACHED = state.VALUE\ndef foo():\n    return CACHED\n',
        )
        self._write_existing_test()
        fixture.init_git_base()
        self._assert_fixture_test('existing', passes=True)
        fixture.write(
            'src/cann_ops_tilelang/ops/__init__.py',
            'from .foo import foo\nfrom .bar import bar\nfrom .baz import baz\n',
        )
        fixture.write('src/cann_ops_tilelang/ops/baz.py', 'def baz():\n    return 3\n')
        fixture.write(
            'tests/test_added.py', 'from cann_ops_tilelang.ops import baz\ndef test_added():\n    assert baz() == 3\n'
        )
        self._assert_fixture_test('added', passes=True)
        self._assert_fixture_test('existing', passes=False)
        fixture.assert_selection(
            ['src/cann_ops_tilelang/ops/__init__.py', 'src/cann_ops_tilelang/ops/baz.py', 'tests/test_added.py'],
            'full',
            ['tests'],
            base_ref='HEAD',
        )

    def test_new_module_and_export_with_the_same_name_stay_incremental(self):
        fixture = self.fixture
        fixture.init_git_base()
        fixture.write('src/cann_ops_tilelang/ops/baz.py', 'def baz(value=3):\n    return value\n')
        fixture.write(
            'src/cann_ops_tilelang/ops/__init__.py',
            'from .bar import bar\nfrom .foo import foo\nfrom .baz import baz\n',
        )
        fixture.write('src/cann_ops_tilelang/__init__.py', 'from .ops import bar, baz, foo\n')
        fixture.write(
            'tests/test_added.py', 'from cann_ops_tilelang import baz\ndef test_added():\n    assert baz() == 3\n'
        )
        self._assert_fixture_test('added', passes=True)
        fixture.assert_selection(
            [
                'src/cann_ops_tilelang/__init__.py',
                'src/cann_ops_tilelang/ops/__init__.py',
                'src/cann_ops_tilelang/ops/baz.py',
                'tests/test_added.py',
            ],
            'incremental',
            ['tests/test_added.py'],
            base_ref='HEAD',
        )

    def test_reordering_aliases_in_one_existing_import_runs_full_scope(self):
        fixture = self.fixture
        fixture.init_git_base()
        fixture.write('src/cann_ops_tilelang/__init__.py', 'from .ops import foo, bar\nfrom .ops.baz import baz\n')
        fixture.write('src/cann_ops_tilelang/ops/baz.py', 'def baz():\n    return 3\n')
        fixture.write('tests/test_added.py', 'from cann_ops_tilelang import baz\n')
        fixture.assert_selection(
            ['src/cann_ops_tilelang/__init__.py', 'src/cann_ops_tilelang/ops/baz.py', 'tests/test_added.py'],
            'full',
            ['tests'],
            base_ref='HEAD',
        )

    def test_prepended_alias_cannot_initialize_an_existing_reader_early(self):
        for nested in (False, True):
            with self.subTest(nested_package=nested):
                self.fixture = self._new_fixture()
                fixture = self.fixture
                configure_reader = 'from .configure import configure\nfrom .reader import read\n'
                ops_import = 'from .ops import bar, foo\n'
                original_imports = ops_import + configure_reader if nested else configure_reader + ops_import
                fixture.write('src/cann_ops_tilelang/__init__.py', original_imports)
                fixture.write('src/cann_ops_tilelang/state.py', 'VALUE = 0\n')
                fixture.write(
                    'src/cann_ops_tilelang/configure.py',
                    'from . import state\nstate.VALUE = 1\ndef configure():\n    return None\n',
                )
                fixture.write(
                    'src/cann_ops_tilelang/reader.py', 'from .state import VALUE\ndef read():\n    return VALUE\n'
                )
                fixture.write(
                    'tests/test_existing.py',
                    'from cann_ops_tilelang import read\ndef test_existing():\n    assert read() == 1\n',
                )
                fixture.init_git_base()
                self._assert_fixture_test('existing', passes=True)
                if nested:
                    init_path = 'src/cann_ops_tilelang/ops/__init__.py'
                    fixture.write(
                        init_path, 'from .bar import bar\nfrom .foo import foo\nfrom ..reader import read as alias\n'
                    )
                    import_alias = 'from cann_ops_tilelang.ops import alias\n'
                else:
                    init_path = 'src/cann_ops_tilelang/__init__.py'
                    fixture.write(init_path, 'from .reader import read as alias\n' + original_imports)
                    import_alias = 'from cann_ops_tilelang import alias\n'
                fixture.write('tests/test_added.py', import_alias + 'def test_added():\n    assert alias() >= 0\n')
                self._assert_fixture_test('added', passes=True)
                self._assert_fixture_test('existing', passes=False)
                fixture.assert_selection([init_path, 'tests/test_added.py'], 'full', ['tests'], base_ref='HEAD')

    def test_git_object_read_failure_does_not_mean_an_empty_base_initializer(self):
        fixture = self.fixture
        fixture.init_git_base()
        fixture.write('src/cann_ops_tilelang/__init__.py', 'from .ops import bar, foo\nfrom .newop import added\n')
        fixture.write('src/cann_ops_tilelang/newop.py', 'def added():\n    return 3\n')
        fixture.write('tests/test_added.py', 'from cann_ops_tilelang import added\n')
        spec = importlib.util.spec_from_file_location('_additive_init_selector', selector_tests.SELECTOR)
        selector = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: selector}):
            spec.loader.exec_module(selector)
            real_run = subprocess.run

            def fail_object_read(command, *args, **kwargs):
                if command[3] == 'rev-parse':
                    return real_run(command, *args, **kwargs)
                self.assertIn(command[3], ('ls-tree', 'show'))
                return subprocess.CompletedProcess(command, 128, stdout='', stderr='fatal: cannot read object database')

            with patch.object(subprocess, 'run', side_effect=fail_object_read):
                result = selector.select_tests(
                    fixture.root,
                    ['src/cann_ops_tilelang/__init__.py', 'src/cann_ops_tilelang/newop.py', 'tests/test_added.py'],
                    ['pyproject.toml'],
                    base_ref='HEAD',
                )
            self.assertEqual(result.mode, 'full', result)
            self.assertEqual(result.targets, ('tests',))

    def test_new_pure_family_package_stays_incremental(self):
        for namespace in (False, True):
            with self.subTest(namespace=namespace):
                fixture = self._new_fixture()
                fixture.init_git_base()
                changed = [
                    'src/cann_ops_tilelang/__init__.py',
                    'src/cann_ops_tilelang/new_family/qux.py',
                    'tests/new_family/__init__.py',
                    'tests/new_family/test_qux.py',
                ]
                if not namespace:
                    fixture.write(
                        'src/cann_ops_tilelang/new_family/__init__.py', '__all__ = ["qux"]\nfrom .qux import qux\n'
                    )
                    changed.append('src/cann_ops_tilelang/new_family/__init__.py')
                fixture.write('src/cann_ops_tilelang/new_family/qux.py', 'def qux():\n    return 3\n')
                source = 'new_family.qux' if namespace else 'new_family'
                fixture.write(
                    'src/cann_ops_tilelang/__init__.py', f'from .ops import bar, foo\nfrom .{source} import qux\n'
                )
                fixture.write('tests/new_family/__init__.py', '')
                fixture.write('tests/new_family/test_qux.py', 'from cann_ops_tilelang import qux\n')
                fixture.assert_selection(changed, 'incremental', ['tests/new_family/test_qux.py'], base_ref='HEAD')

    def test_calls_and_state_writes_inside_function_bodies_are_not_initializers(self):
        fixture = self.fixture
        self._write_state_base()
        fixture.init_git_base()
        fixture.write('src/cann_ops_tilelang/__init__.py', 'from .ops import bar, foo\nfrom .newop import added\n')
        fixture.write(
            'src/cann_ops_tilelang/newop.py',
            'from . import state\ndef added():\n    state.VALUE = 2\n    state.set_value(2)\n    return 3\n',
        )
        fixture.write('tests/test_added.py', 'from cann_ops_tilelang import added\n')
        self._assert_fixture_test('existing', passes=True)
        fixture.assert_selection(
            ['src/cann_ops_tilelang/__init__.py', 'src/cann_ops_tilelang/newop.py', 'tests/test_added.py'],
            'incremental',
            ['tests/test_added.py'],
            base_ref='HEAD',
        )

    def test_reuse_of_loaded_modules_checks_changes_to_transitive_initializers(self):
        fixture = self.fixture
        fixture.write(
            'src/cann_ops_tilelang/ops/foo.py',
            'from .foo_kernel import kernel\nCACHED = kernel()\ndef foo():\n    return CACHED\n',
        )
        fixture.init_git_base()
        fixture.write(
            'src/cann_ops_tilelang/__init__.py', 'from .ops import bar, foo\nfrom .ops.foo import foo as alias\n'
        )
        fixture.write('tests/test_alias.py', 'from cann_ops_tilelang import alias\n')
        fixture.assert_selection(
            ['src/cann_ops_tilelang/__init__.py', 'tests/test_alias.py'],
            'incremental',
            ['tests/test_foo.py', 'tests/test_alias.py'],
            base_ref='HEAD',
        )
        with self.subTest(changed_transitive_initializer=True):
            self.fixture = self._new_fixture()
            fixture = self.fixture
            root_imports = 'from .ops import bar, foo\nfrom .reader import read\n'
            fixture.write('src/cann_ops_tilelang/__init__.py', root_imports)
            fixture.write('src/cann_ops_tilelang/state.py', 'VALUE = 1\n')
            fixture.write(
                'src/cann_ops_tilelang/initializer.py', 'from .state import VALUE\ndef helper():\n    return VALUE\n'
            )
            fixture.write(
                'src/cann_ops_tilelang/ops/foo.py',
                'from ..initializer import helper\ndef foo():\n    return helper()\n',
            )
            fixture.write(
                'src/cann_ops_tilelang/reader.py', 'from . import state\ndef read():\n    return state.VALUE\n'
            )
            fixture.write(
                'tests/test_existing.py',
                'from cann_ops_tilelang import read\ndef test_existing():\n    assert read() == 1\n',
            )
            fixture.init_git_base()
            self._assert_fixture_test('existing', passes=True)
            fixture.write(
                'src/cann_ops_tilelang/initializer.py',
                'from .state import VALUE\nfrom . import state\nstate.VALUE = 2\ndef helper():\n    return VALUE\n',
            )
            fixture.write('src/cann_ops_tilelang/__init__.py', root_imports + 'from .newop import added\n')
            fixture.write('src/cann_ops_tilelang/newop.py', 'def added():\n    return 3\n')
            fixture.write(
                'tests/test_added.py',
                'from cann_ops_tilelang import added\ndef test_added():\n    assert added() == 3\n',
            )
            self._assert_fixture_test('added', passes=True)
            self._assert_fixture_test('foo', passes=True)
            self._assert_fixture_test('existing', passes=False)
            fixture.assert_selection(
                [
                    'src/cann_ops_tilelang/__init__.py',
                    'src/cann_ops_tilelang/initializer.py',
                    'src/cann_ops_tilelang/newop.py',
                    'tests/test_added.py',
                ],
                'full',
                ['tests'],
                base_ref='HEAD',
            )
        with self.subTest(changed_callee_of_unchanged_bootstrap=True):
            self.fixture = self._new_fixture()
            fixture = self.fixture
            original_imports = 'from .ops import bar, foo\nfrom .bootstrap import marker\nfrom .reader import read\n'
            fixture.write('src/cann_ops_tilelang/__init__.py', original_imports)
            fixture.write('src/cann_ops_tilelang/state.py', 'VALUE = 0\n')
            initializer = 'from . import state\ndef initialize():\n    state.VALUE = {}\n'
            fixture.write('src/cann_ops_tilelang/initializer.py', initializer.format(1))
            fixture.write(
                'src/cann_ops_tilelang/bootstrap.py',
                'from .initializer import initialize\ninitialize()\ndef marker():\n    return 0\n',
            )
            fixture.write(
                'src/cann_ops_tilelang/reader.py', 'from .state import VALUE\ndef read():\n    return VALUE\n'
            )
            fixture.write(
                'tests/test_existing.py',
                'from cann_ops_tilelang import read\ndef test_existing():\n    assert read() == 1\n',
            )
            fixture.write(
                'tests/test_bootstrap.py',
                'from cann_ops_tilelang.bootstrap import marker\ndef test_bootstrap():\n    assert marker() == 0\n',
            )
            fixture.init_git_base()
            self._assert_fixture_test('existing', passes=True)
            fixture.write('src/cann_ops_tilelang/initializer.py', initializer.format(2))
            fixture.write('src/cann_ops_tilelang/__init__.py', original_imports + 'from .newop import added\n')
            fixture.write('src/cann_ops_tilelang/newop.py', 'def added():\n    return 3\n')
            fixture.write(
                'tests/test_added.py',
                'from cann_ops_tilelang import added\ndef test_added():\n    assert added() == 3\n',
            )
            self._assert_fixture_test('bootstrap', passes=True)
            self._assert_fixture_test('added', passes=True)
            self._assert_fixture_test('existing', passes=False)
            fixture.assert_selection(
                [
                    'src/cann_ops_tilelang/__init__.py',
                    'src/cann_ops_tilelang/initializer.py',
                    'src/cann_ops_tilelang/newop.py',
                    'tests/test_added.py',
                ],
                'full',
                ['tests'],
                base_ref='HEAD',
            )

    def test_standard_operator_registrations_stay_incremental(self):
        fixture = self.fixture
        fixture.write('src/cann_ops_tilelang/config.py', 'import os\ndef require_ascend():\n    return None\n')
        fixture.write(
            'src/cann_ops_tilelang/ops/foo.py',
            'from cann_ops_tilelang.config import require_ascend\n'
            'from .foo_kernel import kernel\n'
            'def foo():\n    require_ascend()\n    return kernel()\n',
        )
        fixture.write(
            'src/cann_ops_tilelang/ops/__init__.py',
            "__all__ = ['bar', 'foo']\nfrom .bar import bar\nfrom .foo import foo\n",
        )
        fixture.write(
            'src/cann_ops_tilelang/__init__.py',
            "__all__ = ['bar', 'foo']\nfrom .ops import bar, foo\n",
        )
        fixture.init_git_base()
        fixture.write(
            'src/cann_ops_tilelang/ops/aaa_op_kernel.py',
            'from functools import lru_cache\n'
            'import tilelang\n'
            'from tilelang.ascend import language as T\n\n'
            '_UB_BYTES = 192 * 1024\n\n'
            '@T.macro\n'
            'def _helper(x):\n'
            '    return x\n\n'
            '@lru_cache(maxsize=8)\n'
            'def get_aaa_op_kernel(block_size: int):\n'
            '    @tilelang.jit(out_idx=[-1])\n'
            '    def _kernel():\n'
            '        return _helper(block_size)\n'
            '    return _kernel\n',
        )
        fixture.write(
            'src/cann_ops_tilelang/ops/aaa_op.py',
            'from __future__ import annotations\n'
            'from dataclasses import dataclass\n'
            'from typing import NamedTuple\n'
            'import torch\n'
            'from cann_ops_tilelang.config import require_ascend\n'
            'from .aaa_op_kernel import get_aaa_op_kernel\n\n'
            '_SUPPORTED = (torch.float16, torch.bfloat16)\n\n'
            'class _Args(NamedTuple):\n'
            '    size: int\n\n'
            '@dataclass(frozen=True)\n'
            'class _Cfg:\n'
            '    dtype: torch.dtype = torch.float16\n\n'
            '    @property\n'
            '    def is_fp16(self) -> bool:\n'
            '        return self.dtype == torch.float16\n\n'
            '@torch.library.custom_op("cann_ops_tilelang::aaa_op", mutates_args=())\n'
            'def aaa_op(x: torch.Tensor) -> torch.Tensor:\n'
            '    require_ascend()\n'
            '    return get_aaa_op_kernel(128)(x)\n\n'
            '@aaa_op.register_fake\n'
            'def _aaa_op_fake(x: torch.Tensor) -> torch.Tensor:\n'
            '    return torch.empty_like(x)\n',
        )
        # Ruff isort places aaa_op alphabetically before existing exports.
        fixture.write(
            'src/cann_ops_tilelang/ops/__init__.py',
            "__all__ = ['aaa_op', 'bar', 'foo']\n"
            'from .aaa_op import aaa_op\n'
            'from .bar import bar\n'
            'from .foo import foo\n',
        )
        fixture.write(
            'src/cann_ops_tilelang/__init__.py',
            "__all__ = ['aaa_op', 'bar', 'foo']\nfrom .ops import aaa_op, bar, foo\n",
        )
        fixture.write('tests/test_aaa_op.py', 'from cann_ops_tilelang import aaa_op\n')
        fixture.assert_selection(
            [
                'src/cann_ops_tilelang/__init__.py',
                'src/cann_ops_tilelang/ops/__init__.py',
                'src/cann_ops_tilelang/ops/aaa_op.py',
                'src/cann_ops_tilelang/ops/aaa_op_kernel.py',
                'tests/test_aaa_op.py',
            ],
            'incremental',
            ['tests/test_aaa_op.py'],
            base_ref='HEAD',
        )

    def test_local_negative_fallthrough_stays_incremental_after_merge(self):
        fixture = self.fixture
        init = 'src/cann_ops_tilelang/__init__.py'
        exports = 'from .ops import bar, foo\n'
        fixture.init_git_base()
        for name in ('first', 'second'):
            module = f'src/cann_ops_tilelang/{name}.py'
            test = f'tests/test_{name}.py'
            exports += f'from .{name} import {name}\n'
            fixture.write(init, exports)
            fixture.write(
                module,
                'import sys\nimport torch\n'
                f'@torch.library.custom_op("cann_ops_tilelang::{name}", mutates_args=())\n'
                f'def {name}(x: torch.Tensor) -> torch.Tensor:\n    return x.clone()\n'
                f'@{name}.register_fake\ndef _fake(x):\n    return x.clone()\n'
                f'torch.library.impl("cann_ops_tilelang::{name}", "Negative", torch.library.fallthrough_kernel)\n',
            )
            fixture.write(test, f'from cann_ops_tilelang import {name}\n')
            fixture.assert_selection([init, module, test], 'incremental', [test], base_ref='HEAD')
            if name == 'first':
                fixture.init_git_base()
        # The base registration is still reserved, even with a valid fallthrough.
        path = fixture.root / module
        fixture.write(module, path.read_text(encoding='utf-8').replace('::second', '::first'))
        fixture.assert_selection([init, module, test], 'full', ['tests'], base_ref='HEAD')

    def test_negative_fallthrough_requires_exact_local_registration(self):
        fixture = self.fixture
        fixture.init_git_base()
        init = 'src/cann_ops_tilelang/__init__.py'
        module = 'src/cann_ops_tilelang/newop.py'
        fixture.write(init, 'from .ops import bar, foo\nfrom .newop import added\n')
        fixture.write('tests/test_added.py', 'from cann_ops_tilelang import added\n')
        definition = (
            '@torch.library.custom_op("cann_ops_tilelang::added", mutates_args=())\n'
            'def added(x: torch.Tensor) -> torch.Tensor:\n    return x.clone()\n'
        )
        call = 'torch.library.impl("cann_ops_tilelang::added", "Negative", torch.library.fallthrough_kernel)\n'
        cases = {
            'before declaration': call + definition,
            'unknown operator': definition + call.replace('::added', '::other'),
            'foreign namespace': definition + call.replace('cann_ops_tilelang', 'aten'),
            'dynamic ID': definition + call.replace('"cann_ops_tilelang::added"', 'get_name()'),
            'other dispatch key': definition + call.replace('Negative', 'CPU'),
            'custom kernel': definition + call.replace('torch.library.fallthrough_kernel', 'added'),
            'keyword': definition + call.replace(')\n', ', lib=other)\n'),
            'shadowed torch': definition + 'torch = added\n' + call,
            'duplicate': definition + call * 2,
            'duplicate declaration': definition + call + definition.replace('def added(', 'def other(') + call,
            'sys mutation': 'import sys\nsys.path.clear()\n' + definition,
            'sys snapshot': 'import sys\nOUTPUT = sys.stdout\n' + definition,
            'sys import from': 'from sys import stdout\n' + definition,
            'unknown sys module': 'import sys.unverified\n' + definition,
        }
        for label, body in cases.items():
            with self.subTest(case=label):
                fixture.write(module, 'import torch\n' + body)
                fixture.assert_selection([init, module, 'tests/test_added.py'], 'full', ['tests'], base_ref='HEAD')

        # A second module may claim the same dispatcher ID under a different Python name.
        other = 'src/cann_ops_tilelang/other.py'
        fixture.write(init, 'from .ops import bar, foo\nfrom .newop import added\nfrom .other import other\n')
        fixture.write(module, 'import torch\n' + definition + call)
        fixture.write(other, 'import torch\n' + definition.replace('def added(', 'def other(') + call)
        fixture.write('tests/test_added.py', 'from cann_ops_tilelang import added, other\n')
        fixture.assert_selection([init, module, other, 'tests/test_added.py'], 'full', ['tests'], base_ref='HEAD')

    def test_base_impl_alias_still_requires_full_scope(self):
        fixture = self.fixture
        fixture.write('src/cann_ops_tilelang/registry.py', 'import torch\nregister = torch.library.impl\n')
        fixture.init_git_base()
        init = 'src/cann_ops_tilelang/__init__.py'
        module = 'src/cann_ops_tilelang/newop.py'
        fixture.write(init, 'from .ops import bar, foo\nfrom .newop import added\n')
        fixture.write(
            module,
            'import torch\n@torch.library.custom_op("cann_ops_tilelang::added", mutates_args=())\n'
            'def added(x: torch.Tensor) -> torch.Tensor:\n    return x.clone()\n',
        )
        fixture.write('tests/test_added.py', 'from cann_ops_tilelang import added\n')
        fixture.assert_selection([init, module, 'tests/test_added.py'], 'full', ['tests'], base_ref='HEAD')

    def test_unverified_or_conflicting_runtime_registration_runs_full_scope(self):
        fixture = self.fixture
        fixture.write(
            'src/cann_ops_tilelang/ops/foo.py',
            'import torch\n'
            '@torch.library.custom_op("cann_ops_tilelang::existing_op", mutates_args=())\n'
            'def foo(x: torch.Tensor) -> torch.Tensor:\n    return x.clone()\n',
        )
        fixture.init_git_base()
        fixture.write('src/cann_ops_tilelang/__init__.py', 'from .ops import bar, foo\nfrom .newop import added\n')
        fixture.write('tests/test_added.py', 'from cann_ops_tilelang import added\n')
        sources = {
            'foreign_custom_op_namespace': (
                'import torch\n@torch.library.custom_op("aten::added", mutates_args=())\n'
                'def added(x: torch.Tensor) -> torch.Tensor:\n    return x.clone()\n'
            ),
            'conflicting_base_custom_op': (
                'import torch\n@torch.library.custom_op("cann_ops_tilelang::existing_op", mutates_args=())\n'
                'def added(x: torch.Tensor) -> torch.Tensor:\n    return x.clone()\n'
            ),
            'conflicting_base_custom_op_overload': (
                'import torch\n@torch.library.custom_op("cann_ops_tilelang::existing_op.default", mutates_args=())\n'
                'def added(x: torch.Tensor) -> torch.Tensor:\n    return x.clone()\n'
            ),
            'register_fake_on_existing_op': (
                'import torch\nfrom .ops.foo import foo\n'
                '@foo.register_fake\ndef _override_fake(x):\n    return x\n'
                'def added():\n    return 3\n'
            ),
            'shadowed_builtin_call': 'def max(x):\n    return x\nX = max(1)\ndef added():\n    return X\n',
            'internal_unary_operator_trigger': (
                'from .ops.foo import foo\nALIAS = foo\nX = -ALIAS\ndef added():\n    return X\n'
            ),
            'unknown_external_import': 'import unverified_external_pkg\ndef added():\n    return 3\n',
            'unknown_decorator': 'def custom_reg(fn):\n    return fn\n@custom_reg\ndef added():\n    return 3\n',
        }
        for label, source in sources.items():
            with self.subTest(registration=label):
                fixture.write('src/cann_ops_tilelang/newop.py', source)
                fixture.assert_selection(
                    ['src/cann_ops_tilelang/__init__.py', 'src/cann_ops_tilelang/newop.py', 'tests/test_added.py'],
                    'full',
                    ['tests'],
                    base_ref='HEAD',
                )

    def _new_fixture(self):
        fixture = selector_tests.SelectTestsTests(methodName='runTest')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        return fixture

    def _write_existing_test(self):
        self.fixture.write(
            'tests/test_existing.py', 'from cann_ops_tilelang import foo\ndef test_existing():\n    assert foo() == 1\n'
        )

    def _write_state_base(self):
        self.fixture.write(
            'src/cann_ops_tilelang/state.py',
            'VALUE = 1\nTABLE = {"value": 1}\ndef set_value(value):\n    global VALUE\n    VALUE = value\n',
        )
        self.fixture.write(
            'src/cann_ops_tilelang/ops/foo.py',
            'from .. import state\ndef foo():\n    return state.VALUE + state.TABLE["value"] - 1\n',
        )
        self._write_existing_test()

    def _check_implicit_child_shadow(self, *, indirect, namespace=False):
        self.fixture = self._new_fixture()
        fixture = self.fixture
        self._write_existing_test()
        fixture.init_git_base()
        self._assert_fixture_test('existing', passes=True)
        child_path = 'src/cann_ops_tilelang/foo/leaf.py' if namespace else 'src/cann_ops_tilelang/foo.py'
        fixture.write(child_path, 'def added():\n    return 3\n')
        changed = ['src/cann_ops_tilelang/__init__.py', child_path, 'tests/test_added.py']
        source = 'foo.leaf' if namespace else 'foo'
        if indirect:
            fixture.write('src/cann_ops_tilelang/bridge.py', 'from .foo import added\n')
            changed.append('src/cann_ops_tilelang/bridge.py')
            source = 'bridge'
        fixture.write('src/cann_ops_tilelang/__init__.py', f'from .ops import bar, foo\nfrom .{source} import added\n')
        fixture.write(
            'tests/test_added.py', 'from cann_ops_tilelang import added\ndef test_added():\n    assert added() == 3\n'
        )
        self._assert_fixture_test('added', passes=True)
        self._assert_fixture_test('existing', passes=False)
        fixture.assert_selection(changed, 'full', ['tests'], base_ref='HEAD')

    def _assert_fixture_test(self, name, *, passes):
        environment = os.environ.copy()
        environment['PYTHONPATH'] = str(self.fixture.root / 'src')
        result = subprocess.run(
            [sys.executable, '-B', '-c', f'import runpy; runpy.run_path("tests/test_{name}.py")["test_{name}"]()'],
            cwd=self.fixture.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(result.returncode == 0, passes, f'{name}: {result.stdout}\n{result.stderr}')


if __name__ == '__main__':
    unittest.main()
