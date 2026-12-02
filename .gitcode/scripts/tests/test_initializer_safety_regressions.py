# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT

"""Execute CPU counterexamples to unsafe additive-initializer selection."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest

import test_select_tests as selector_tests


class InitializerSafetyRegressions(unittest.TestCase):
    @staticmethod
    def _registered_operator_source(name):
        return (
            'import torch\n'
            f'@torch.library.custom_op("cann_ops_tilelang::{name}", mutates_args=())\n'
            'def replacement() -> int:\n    return 2\n'
            'def added():\n    return 3\n'
        )

    def setUp(self):
        self.fixture = self._new_fixture()
        self.runtime_setup = ''

    def test_container_construction_can_execute_internal_object_protocols(self):
        cases = {
            'set_hash': (
                '    def __hash__(self):\n        global VALUE\n        VALUE = 2\n        return 1\n',
                'VALUES = {value}\n',
            ),
            'dict_unpack': (
                '    def keys(self):\n        global VALUE\n        VALUE = 2\n        return []\n',
                'VALUES = {**value}\n',
            ),
        }
        for name, (method, expression) in cases.items():
            with self.subTest(protocol=name):
                self.fixture = self._new_fixture()
                self._prepare_state_base('VALUE = 1\nclass Value:\n' + method + 'value = Value()\n')
                changed = self._add_operator('from .state import value\n' + expression + 'def added():\n    return 3\n')
                self._assert_regression_is_selected(changed)

    def test_annotation_without_assignment_preserves_internal_object_binding(self):
        self._prepare_state_base(
            'VALUE = 1\nclass Values:\n'
            '    def __iter__(self):\n        global VALUE\n        VALUE = 2\n        return iter((1,))\n'
            'values = Values()\n'
        )
        changed = self._add_operator(
            'from .state import values\nvalues: object\nMATERIALIZED = list(values)\ndef added():\n    return 3\n'
        )
        self._assert_regression_is_selected(changed)

    def test_annotation_without_assignment_preserves_safe_name_resolution(self):
        definitions = {
            'external_decorator_alias': (
                'from functools import cache\ncache: object\n@cache\ndef added():\n    return 3\n'
            ),
            'builtin_name': 'len: object\nCOUNT = len([])\ndef added():\n    return COUNT + 3\n',
        }
        for name, source in definitions.items():
            with self.subTest(binding=name):
                self.fixture = self._new_fixture()
                self._prepare_state_base()
                changed = self._add_operator(source)
                result = self._run_tests(['tests/test_existing.py', 'tests/test_added.py'])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.fixture.assert_selection(changed, 'incremental', ['tests/test_added.py'], base_ref='HEAD')

    def test_decorator_arguments_use_the_previous_function_name_binding(self):
        self._prepare_state_base(
            'VALUE = 1\nclass Value:\n'
            '    def __len__(self):\n        global VALUE\n        VALUE = 2\n        return 1\n'
            'cached = Value()\n'
        )
        changed = self._add_operator(
            'import functools\nfrom .state import cached\n'
            '@functools.lru_cache(maxsize=len(cached))\n'
            'def cached():\n    return 3\n'
            'def added():\n    return cached()\n'
        )
        self._assert_regression_is_selected(changed)

    def test_generator_target_can_shadow_a_builtin_with_an_effectful_local_function(self):
        self._prepare_state_base()
        changed = self._add_operator(
            'from . import state\n'
            'def mutate(value):\n    state.VALUE = 2\n    return 1\n'
            'VALUES = sum(len([]) for len in (mutate,))\n'
            'def added():\n    return 3\n'
        )
        self._assert_regression_is_selected(changed)

    def test_generator_assignment_target_cannot_write_shared_state(self):
        self._prepare_state_base()
        changed = self._add_operator(
            'from . import state\nVALUES = tuple(1 for state.VALUE in [2])\ndef added():\n    return 3\n'
        )
        self._assert_regression_is_selected(changed)

    def test_class_creation_can_call_methods_without_explicit_calls(self):
        definitions = {
            'enum_member_initializer': (
                'from enum import Enum\n'
                'class Choice(Enum):\n    ONE = 1\n'
                '    def __init__(self, value):\n        state.VALUE = 2\n'
            ),
            'local_base_subclass_hook': (
                'class Base:\n    def __init_subclass__(cls):\n        state.VALUE = 2\nclass Child(Base):\n    pass\n'
            ),
            'dataclass_stacked_descriptors': (
                'from dataclasses import dataclass\n'
                '@dataclass\nclass Config:\n    value: int\n'
                '    @classmethod\n    @property\n'
                '    def value(cls):\n        state.VALUE = 2\n        return 1\n'
            ),
        }
        for name, definition in definitions.items():
            with self.subTest(hook=name):
                if name == 'dataclass_stacked_descriptors' and sys.version_info >= (3, 13):
                    # Python 3.13 removed classmethod wrapping of descriptors.
                    continue
                self.fixture = self._new_fixture()
                self._prepare_state_base()
                changed = self._add_operator('from . import state\n' + definition + 'def added():\n    return 3\n')
                self._assert_regression_is_selected(changed)

    def test_class_local_decorator_binding_can_shadow_builtin_property(self):
        self._prepare_state_base()
        changed = self._add_operator(
            'from . import state\n'
            'class Config:\n'
            '    def property(fn):\n        state.VALUE = 2\n        return fn\n'
            '    @property\n    def value(self):\n        return 3\n'
            'def added():\n    return 3\n'
        )
        self._assert_regression_is_selected(changed)

    def test_logging_factory_can_run_existing_application_code(self):
        self._write_files(
            {
                'src/cann_ops_tilelang/__init__.py': 'from .bootstrap import configured\nfrom .reader import read\n',
                'src/cann_ops_tilelang/state.py': 'VALUE = 1\n',
                'src/cann_ops_tilelang/reader.py': 'from . import state\ndef read():\n    return state.VALUE\n',
                'src/cann_ops_tilelang/bootstrap.py': (
                    'import logging\nfrom . import state\n'
                    'class StatefulLogger(logging.Logger):\n'
                    '    def __init__(self, name, level=0):\n'
                    '        super().__init__(name, level)\n        state.VALUE = 2\n'
                    'logging.setLoggerClass(StatefulLogger)\n'
                    'def configured():\n    return 3\n'
                ),
                'tests/test_existing.py': (
                    'from cann_ops_tilelang import read\ndef test_existing():\n    assert read() == 1\n'
                ),
            }
        )
        self._commit_and_check_baseline()
        changed = self._add_operator(
            'import logging\nLOGGER = logging.getLogger("cann_ops_tilelang.newop")\ndef added():\n    return 3\n'
        )
        self._assert_regression_is_selected(changed)

    def test_same_package_imports_do_not_make_different_children_interchangeable(self):
        imports = (
            'from . import configure\nfrom . import mutate\nfrom .reader import read\nfrom .anchor import anchor\n'
        )
        self._write_files(
            {
                'src/cann_ops_tilelang/__init__.py': imports,
                'src/cann_ops_tilelang/state.py': 'VALUE = 0\n',
                'src/cann_ops_tilelang/configure.py': (
                    'from . import state\nstate.VALUE = 1\ndef configure():\n    return None\n'
                ),
                'src/cann_ops_tilelang/mutate.py': (
                    'from . import state\nstate.VALUE = 2\ndef added():\n    return 3\n'
                ),
                'src/cann_ops_tilelang/reader.py': 'from .state import VALUE\ndef read():\n    return VALUE\n',
                'src/cann_ops_tilelang/anchor.py': (
                    'from .configure import configure\nfrom .mutate import added\ndef anchor():\n    return 3\n'
                ),
                'tests/test_existing.py': (
                    'from cann_ops_tilelang import read\ndef test_existing():\n    assert read() == 2\n'
                ),
                'tests/test_mutate.py': (
                    'from cann_ops_tilelang.mutate import added\ndef test_mutate():\n    assert added() == 3\n'
                ),
            }
        )
        self._commit_and_check_baseline()
        changed = self._write_files(
            {
                'src/cann_ops_tilelang/__init__.py': 'from . import mutate as alias\n' + imports,
                'tests/test_added.py': (
                    'from cann_ops_tilelang import alias\ndef test_added():\n    assert alias.added() == 3\n'
                ),
            }
        )
        self._assert_regression_is_selected(changed)

    def test_unloaded_package_children_preserve_their_original_execution_order(self):
        for namespace in (False, True):
            with self.subTest(namespace_package=namespace):
                self.fixture = self._new_fixture()
                imports = 'from .group import configure\nfrom .group import mutate\nfrom .reader import read\n'
                self._write_files(
                    {
                        'src/cann_ops_tilelang/__init__.py': imports,
                        'src/cann_ops_tilelang/state.py': 'VALUE = 0\n',
                        'src/cann_ops_tilelang/group/configure.py': 'from .. import state\nstate.VALUE = 1\n',
                        'src/cann_ops_tilelang/group/mutate.py': (
                            'from .. import state\nstate.VALUE = 2\ndef added():\n    return 3\n'
                        ),
                        'src/cann_ops_tilelang/reader.py': (
                            'from .state import VALUE\ndef read():\n    return VALUE\n'
                        ),
                        'tests/test_existing.py': (
                            'from cann_ops_tilelang import read\ndef test_existing():\n    assert read() == 2\n'
                        ),
                        'tests/test_mutate.py': (
                            'from cann_ops_tilelang.group.mutate import added\n'
                            'def test_mutate():\n    assert added() == 3\n'
                        ),
                    }
                )
                if not namespace:
                    self.fixture.write('src/cann_ops_tilelang/group/__init__.py', '')
                self._commit_and_check_baseline()
                changed = self._write_files(
                    {
                        'src/cann_ops_tilelang/__init__.py': 'from .group import mutate as alias\n' + imports,
                        'tests/test_added.py': (
                            'from cann_ops_tilelang import alias\ndef test_added():\n    assert alias.added() == 3\n'
                        ),
                    }
                )
                self._assert_regression_is_selected(changed)

    def test_environment_snapshots_cannot_be_initialized_before_configuration(self):
        snapshots = {
            'getenv': (
                'import os\nCACHED = int(os.getenv("OPS_TILELANG_TEST_INIT_ORDER", "1"))\n'
                'def value():\n    return CACHED\n'
            ),
            'environ_copy': (
                'from os import environ\nCACHED = environ.copy()\n'
                'def value():\n    return int(CACHED.get("OPS_TILELANG_TEST_INIT_ORDER", "1"))\n'
            ),
        }
        imports = (
            'from .configure import configure\nfrom .snapshot import added\n'
            'from .bootstrap import started\nfrom .reader import read\n'
        )
        for name, snapshot in snapshots.items():
            with self.subTest(snapshot=name):
                self.fixture = self._new_fixture()
                self._write_files(
                    {
                        'src/cann_ops_tilelang/__init__.py': imports,
                        'src/cann_ops_tilelang/state.py': 'VALUE = 0\n',
                        'src/cann_ops_tilelang/configure.py': (
                            'import os\nos.environ["OPS_TILELANG_TEST_INIT_ORDER"] = "2"\n'
                            'def configure():\n    return None\n'
                        ),
                        'src/cann_ops_tilelang/snapshot.py': snapshot + 'def added():\n    return 3\n',
                        'src/cann_ops_tilelang/bootstrap.py': (
                            'from .snapshot import value\nfrom . import state\nstate.VALUE = value()\n'
                            'def started():\n    return 3\n'
                        ),
                        'src/cann_ops_tilelang/reader.py': (
                            'from .state import VALUE\ndef read():\n    return VALUE\n'
                        ),
                        'tests/test_existing.py': (
                            'from cann_ops_tilelang import read\ndef test_existing():\n    assert read() == 2\n'
                        ),
                        'tests/test_bootstrap.py': (
                            'from cann_ops_tilelang.bootstrap import started\n'
                            'def test_bootstrap():\n    assert started() == 3\n'
                        ),
                        'tests/test_snapshot.py': (
                            'from cann_ops_tilelang.snapshot import added\n'
                            'def test_snapshot():\n    assert added() == 3\n'
                        ),
                    }
                )
                self._commit_and_check_baseline()
                changed = self._write_files(
                    {
                        'src/cann_ops_tilelang/__init__.py': 'from .snapshot import added as alias\n' + imports,
                        'tests/test_added.py': (
                            'from cann_ops_tilelang import alias\ndef test_added():\n    assert alias() == 3\n'
                        ),
                    }
                )
                self._assert_regression_is_selected(changed)

    def test_adjacent_string_literals_do_not_hide_existing_custom_op_ids(self):
        self._prepare_custom_op_base('@torch.library.custom_op("cann_ops_tilelang::" "existing", mutates_args=())\n')
        self._assert_regression_is_selected(self._add_operator(self._registered_operator_source('existing')))

    def test_dynamic_names_and_factory_aliases_do_not_hide_existing_custom_ops(self):
        registrations = {
            'dynamic_name': (
                'OP_NAME = "cann_ops_tilelang::existing"\n@torch.library.custom_op(OP_NAME, mutates_args=())\n'
            ),
            'factory_alias': (
                'register = torch.library.custom_op\n@register("cann_ops_tilelang::existing", mutates_args=())\n'
            ),
        }
        for name, registration in registrations.items():
            with self.subTest(registration=name):
                self.fixture = self._new_fixture()
                self._prepare_custom_op_base(registration)
                self._assert_regression_is_selected(self._add_operator(self._registered_operator_source('existing')))

    def test_indirect_custom_op_factories_do_not_hide_existing_ids(self):
        registrations = {
            'getattr_factory': (
                'register = getattr(torch.library, "custom_op")\n'
                '@register("cann_ops_tilelang::existing", mutates_args=())\n'
            ),
            'reexported_factory': (
                'from .factory import register\n@register("cann_ops_tilelang::existing", mutates_args=())\n'
            ),
            'direct_import_alias': (
                'from torch.library import custom_op as register\n'
                '@register("cann_ops_tilelang::existing", mutates_args=())\n'
            ),
        }
        for name, registration in registrations.items():
            with self.subTest(registration=name):
                self.fixture = self._new_fixture()
                if name == 'reexported_factory':
                    self.fixture.write(
                        'src/cann_ops_tilelang/factory.py', 'import torch\nregister = torch.library.custom_op\n'
                    )
                self._prepare_custom_op_base(registration)
                self._assert_regression_is_selected(self._add_operator(self._registered_operator_source('existing')))

    def test_direct_custom_op_import_alias_preserves_incremental_new_registration(self):
        self._prepare_custom_op_base(
            'from torch.library import custom_op as register\n'
            '@register("cann_ops_tilelang::existing", mutates_args=())\n'
        )
        changed = self._add_operator(
            'from torch.library import custom_op as register\n'
            '@register("cann_ops_tilelang::new_op", mutates_args=())\n'
            'def replacement() -> int:\n    return 2\n'
            'def added():\n    return 3\n'
        )
        result = self._run_tests(['tests/test_existing.py', 'tests/test_added.py'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.fixture.assert_selection(changed, 'incremental', ['tests/test_added.py'], base_ref='HEAD')

    def test_direct_imports_of_safe_factories_preserve_incremental_selection(self):
        self._prepare_state_base()
        changed = self._add_operator(
            'from threading import Lock\nfrom collections import namedtuple\n'
            'LOCK = Lock()\nPair = namedtuple("Pair", "x y")\n'
            'def added():\n    return 3\n'
        )
        result = self._run_tests(['tests/test_existing.py', 'tests/test_added.py'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.fixture.assert_selection(changed, 'incremental', ['tests/test_added.py'], base_ref='HEAD')

    def test_distinct_custom_op_name_remains_incremental(self):
        self._prepare_custom_op_base('@torch.library.custom_op("cann_ops_tilelang::" "existing", mutates_args=())\n')
        changed = self._add_operator(self._registered_operator_source('new_op'))
        result = self._run_tests(['tests/test_existing.py', 'tests/test_added.py'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.fixture.assert_selection(changed, 'incremental', ['tests/test_added.py'], base_ref='HEAD')

    def test_new_nested_package_reuses_completed_ancestor_initialization(self):
        self._write_files(
            {
                'src/cann_ops_tilelang/__init__.py': 'from .bootstrap import bootstrap\n',
                'src/cann_ops_tilelang/config.py': (
                    'import os\nSNAP = os.getenv("OPS_TILELANG_TEST_INIT_ORDER", "1")\n'
                    'def get_config():\n    return SNAP\n'
                ),
                'src/cann_ops_tilelang/bootstrap.py': (
                    'from .config import get_config\ndef bootstrap():\n    return get_config()\n'
                ),
                'tests/test_existing.py': (
                    'from cann_ops_tilelang import bootstrap\ndef test_existing():\n    assert bootstrap() == "1"\n'
                ),
            }
        )
        self._commit_and_check_baseline()
        # AAA sorts before __init__.py lexically; ancestor execution still
        # precedes its children and supplies the already loaded config module.
        changed = self._write_files(
            {
                'src/cann_ops_tilelang/__init__.py': 'from .bootstrap import bootstrap\nfrom .AAA import added\n',
                'src/cann_ops_tilelang/AAA/__init__.py': 'from .op import added\n',
                'src/cann_ops_tilelang/AAA/op.py': 'from ..config import get_config\ndef added():\n    return 3\n',
                'tests/test_added.py': (
                    'from cann_ops_tilelang import added\ndef test_added():\n    assert added() == 3\n'
                ),
            }
        )
        result = self._run_tests(['tests/test_existing.py', 'tests/test_added.py'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.fixture.assert_selection(changed, 'incremental', ['tests/test_added.py'], base_ref='HEAD')

    def _prepare_custom_op_base(self, registration):
        # Model the PyTorch 2.10 dispatcher replacement contract without a
        # torch/NPU dependency. The selector sees the real registration syntax.
        self.fixture.write(
            'runtime_stub.py',
            'import sys\nimport types\n'
            'kernels = {}\n'
            'def custom_op(name, *, mutates_args):\n'
            '    def register(function):\n'
            '        kernels[name] = function\n'
            '        return lambda: kernels[name]()\n'
            '    return register\n'
            'class Namespace:\n'
            '    def __getattr__(self, name):\n'
            '        return lambda: kernels["cann_ops_tilelang::" + name]()\n'
            'torch = types.ModuleType("torch")\n'
            'torch.library = types.ModuleType("torch.library")\n'
            'torch.library.custom_op = custom_op\n'
            'torch.ops = types.SimpleNamespace(cann_ops_tilelang=Namespace())\n'
            'sys.modules["torch"] = torch\n'
            'sys.modules["torch.library"] = torch.library\n',
        )
        self.runtime_setup = 'runpy.run_path("runtime_stub.py")\n'
        self._write_files(
            {
                'src/cann_ops_tilelang/__init__.py': 'from .registered import existing\nfrom .reader import read\n',
                'src/cann_ops_tilelang/registered.py': (
                    'import torch\n' + registration + 'def existing() -> int:\n    return 1\n'
                ),
                'src/cann_ops_tilelang/reader.py': (
                    'import torch\ndef read():\n    return torch.ops.cann_ops_tilelang.existing()\n'
                ),
                'tests/test_existing.py': (
                    'from cann_ops_tilelang import read\ndef test_existing():\n    assert read() == 1\n'
                ),
            }
        )
        self._commit_and_check_baseline()

    def _new_fixture(self):
        fixture = selector_tests.SelectTestsTests(methodName='runTest')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        return fixture

    def _write_files(self, files):
        for path, source in files.items():
            self.fixture.write(path, source)
        return list(files)

    def _prepare_state_base(self, state='VALUE = 1\n'):
        self._write_files(
            {
                'src/cann_ops_tilelang/__init__.py': 'from .reader import read\n',
                'src/cann_ops_tilelang/state.py': state,
                'src/cann_ops_tilelang/reader.py': 'from . import state\ndef read():\n    return state.VALUE\n',
                'tests/test_existing.py': (
                    'from cann_ops_tilelang import read\ndef test_existing():\n    assert read() == 1\n'
                ),
            }
        )
        self._commit_and_check_baseline()

    def _commit_and_check_baseline(self):
        self.fixture.init_git_base()
        result = self._run_tests(['tests/test_existing.py'])
        self.assertEqual(result.returncode, 0, result.stderr)

    def _add_operator(self, source):
        init_path = 'src/cann_ops_tilelang/__init__.py'
        previous = (self.fixture.root / init_path).read_text(encoding='utf-8')
        return self._write_files(
            {
                init_path: previous + 'from .newop import added\n',
                'src/cann_ops_tilelang/newop.py': source,
                'tests/test_added.py': (
                    'from cann_ops_tilelang import added\ndef test_added():\n    assert added() == 3\n'
                ),
            }
        )

    def _assert_regression_is_selected(self, changed):
        added = self._run_tests(['tests/test_added.py'])
        self.assertEqual(added.returncode, 0, added.stderr)
        existing = self._run_tests(['tests/test_existing.py'])
        self.assertNotEqual(existing.returncode, 0, 'Fixture must reproduce an existing behavior regression')
        self.assertIn('AssertionError', existing.stderr)

        result = self.fixture.invoke(changed, extra_args=('--base-ref=HEAD',))
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertTrue(lines, result.stderr)
        mode, targets = lines[0], lines[1:]
        self.assertIn(mode, ('full', 'incremental'), result.stdout)
        if mode == 'full':
            self.assertEqual(targets, ['tests'])
            targets = sorted(
                path.relative_to(self.fixture.root).as_posix() for path in self.fixture.root.glob('tests/**/test_*.py')
            )
        selected = self._run_tests(targets)
        diagnostic = f'Selected tests missed the regression:\n{result.stdout}\n{result.stderr}\n{selected.stderr}'
        self.assertNotEqual(selected.returncode, 0, diagnostic)
        self.assertIn('AssertionError', selected.stderr, diagnostic)

    def _run_tests(self, paths):
        environment = os.environ.copy()
        environment['PYTHONPATH'] = str(self.fixture.root / 'src')
        environment.pop('OPS_TILELANG_TEST_INIT_ORDER', None)
        script = 'import runpy\n' + self.runtime_setup
        script += (
            f'for path in {paths!r}:\n'
            '    namespace = runpy.run_path(path)\n'
            '    for name, function in namespace.items():\n'
            '        if name.startswith("test_") and callable(function):\n'
            '            function()\n'
        )
        return subprocess.run(
            [sys.executable, '-B', '-c', script],
            cwd=self.fixture.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )


if __name__ == '__main__':
    unittest.main()
