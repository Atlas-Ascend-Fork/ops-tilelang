# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT

"""Check registration annotation syntax without importing operator runtimes."""

from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path

import test_select_tests as selector_tests

HELPER = Path(__file__).resolve().parents[1] / 'initializer_annotations.py'
SPEC = importlib.util.spec_from_file_location('initializer_annotations_under_test', HELPER)
annotations = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(annotations)


class InitializerAnnotationsTests(unittest.TestCase):
    def test_standard_operator_types_and_quoted_generics(self):
        for annotation in (
            'torch.Tensor',
            'torch.Tensor | None',
            'typing.Optional[torch.Tensor]',
            'typing.Union[torch.Tensor, None]',
            'list[torch.Tensor]',
            'tuple[torch.Tensor, int, ...]',
            'typing.Callable[[int, torch.Tensor], bool]',
            '"list[\'torch.Tensor\']"',
            '"typing.Optional[torch.Tensor]"',
            '"int | None"',
            'None',
        ):
            with self.subTest(annotation=annotation):
                self.assertTrue(self._safe(f'def added(x: {annotation}) -> {annotation}: pass'))

    def test_import_aliases_are_resolved_before_builtin_shadowing(self):
        external = {'Tensor': 'torch.Tensor', 'Sequence': 'collections.abc.Sequence', 'tl': 'tilelang.ascend.language'}
        self.assertTrue(self._safe('def added(x: Sequence[Tensor]) -> tl.dtype: pass', external, frozenset(external)))
        self.assertFalse(self._safe('def added(x: int) -> int: pass', shadowed={'int'}))
        self.assertFalse(self._safe('def added(x: torch.Tensor) -> int: pass', {}, {'torch'}))

    def test_annotations_do_not_allow_expressions_or_unverified_types(self):
        for annotation in (
            '(mutate(), int)[1]',
            'mutate()',
            'internal.Type',
            'Unknown',
            'torch.ops.existing',
            'torch.Tensor.__class__',
            'torch.Tensor[int]',
            'int + int',
            'int if flag else str',
            '[int for value in values]',
            'typing.Literal[mutate()]',
        ):
            with self.subTest(annotation=annotation):
                self.assertFalse(self._safe(f'def added(x: {annotation}) -> int: pass'))

    def test_type_subscriptions_exclude_external_values_and_protocols(self):
        external = {'torch': 'torch', 'typing': 'typing', 'os': 'os', 'environ': 'os.environ'}
        for expression, expected in (
            ('tuple[torch.Tensor, int]', True),
            ('typing.Optional[list[int]]', True),
            ('os.environ["CONFIG"]', False),
            ('environ["CONFIG"]', False),
            ('torch.ops.registry["name"]', False),
            ('torch.Tensor[int]', False),
        ):
            with self.subTest(expression=expression):
                self.assertEqual(
                    annotations.safe_type_expression(ast.parse(expression, mode='eval').body, external, set()),
                    expected,
                )

    def test_explicit_and_postponed_strings_are_checked_recursively(self):
        unsafe = '(mutate(), int)[1]'
        for annotation in (repr(unsafe), f'list[{unsafe!r}]', repr(f'list[{unsafe!r}]')):
            for future in ('', 'from __future__ import annotations\n'):
                with self.subTest(annotation=annotation, future=bool(future)):
                    self.assertFalse(self._safe(f'{future}def added(x: {annotation}) -> int: pass'))
        self.assertFalse(self._safe('from __future__ import annotations\ndef added(x: mutate()) -> int: pass'))

    def test_return_and_every_parameter_kind_are_checked(self):
        for signature in (
            'x: "mutate()", /',
            '*args: "mutate()"',
            '*, x: "mutate()"',
            '**kwargs: "mutate()"',
        ):
            with self.subTest(signature=signature):
                self.assertFalse(self._safe(f'async def added({signature}) -> int: pass'))
        self.assertFalse(self._safe('def added(x: int) -> "mutate()": pass'))
        self.assertTrue(self._safe('def added(x, *args, **kwargs): pass'))

    def test_malformed_or_deeply_quoted_strings_fail_closed(self):
        self.assertFalse(self._safe('def added(x: "list[") -> int: pass'))
        annotation = 'int'
        for _ in range(7):
            annotation = repr(annotation)
        self.assertTrue(self._safe(f'def added(x: {annotation}) -> int: pass'))
        nested = 'list[' * 35 + 'int' + ']' * 35
        self.assertFalse(self._safe(f'def added(x: {nested!r}) -> int: pass'))

    def test_registration_checks_strings_even_when_function_creation_defers_them(self):
        fixture = selector_tests.SelectTestsTests(methodName='runTest')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        initial = 'from .ops import bar, foo\nfrom .reader import read\n'
        fixture.write('src/cann_ops_tilelang/__init__.py', initial)
        fixture.write(
            'src/cann_ops_tilelang/state.py',
            'VALUE = 1\n'
            'class DefaultInt(int):\n'
            '    def __str__(self):\n        global VALUE\n        VALUE = 2\n        return "0"\n'
            'default_value = DefaultInt(0)\n',
        )
        fixture.write('src/cann_ops_tilelang/reader.py', 'from . import state\ndef read():\n    return state.VALUE\n')
        fixture.write('tests/test_existing.py', 'from cann_ops_tilelang import read\n')
        fixture.init_git_base()
        fixture.write('src/cann_ops_tilelang/__init__.py', initial + 'from .newop import added\n')
        fixture.write('tests/test_added.py', 'from cann_ops_tilelang import added\n')
        cases = (
            ('', '"(mutate(), int)[1]"', '', 'full'),
            ('', 'list["(mutate(), int)[1]"]', '', 'full'),
            ('from __future__ import annotations\n', 'mutate()', '', 'full'),
            ('', 'int', '= default_value', 'full'),
            ('from __future__ import annotations\n', 'int', '= 0', 'incremental'),
        )
        for future, annotation, default, mode in cases:
            with self.subTest(future=bool(future), annotation=annotation, default=default):
                fixture.write(
                    'src/cann_ops_tilelang/newop.py',
                    future + 'import torch\nfrom . import state\nfrom .state import default_value\n'
                    'def mutate():\n    state.VALUE = 2\n    return int\n'
                    '@torch.library.custom_op("cann_ops_tilelang::added", mutates_args=())\n'
                    f'def added(x: {annotation} {default}) -> int:\n    return 3\n',
                )
                fixture.assert_selection(
                    ['src/cann_ops_tilelang/__init__.py', 'src/cann_ops_tilelang/newop.py', 'tests/test_added.py'],
                    mode,
                    ['tests'] if mode == 'full' else ['tests/test_added.py'],
                    base_ref='HEAD',
                )

    def test_external_subscription_cannot_capture_configuration_early(self):
        fixture = selector_tests.SelectTestsTests(methodName='runTest')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        initial = 'from .configure import configure\nfrom .reader import read\nfrom .ops import bar, foo\n'
        fixture.write('src/cann_ops_tilelang/__init__.py', initial)
        fixture.write(
            'src/cann_ops_tilelang/configure.py',
            'import os\nos.environ["OPS_TILELANG_REVIEW_CONFIG"] = "2"\ndef configure():\n    return None\n',
        )
        fixture.write(
            'src/cann_ops_tilelang/reader.py',
            'import os\nVALUE = int(os.environ["OPS_TILELANG_REVIEW_CONFIG"])\ndef read():\n    return VALUE\n',
        )
        fixture.write(
            'tests/test_existing.py',
            'from cann_ops_tilelang import read\ndef test_existing():\n    assert read() == 2\n',
        )
        fixture.init_git_base()
        self._assert_fixture_test(fixture, 'existing', passes=True)
        fixture.write('src/cann_ops_tilelang/__init__.py', 'from .newop import added\n' + initial)
        fixture.write('src/cann_ops_tilelang/newop.py', 'from .reader import read\ndef added():\n    return 3\n')
        fixture.write(
            'tests/test_added.py', 'from cann_ops_tilelang import added\ndef test_added():\n    assert added() == 3\n'
        )
        self._assert_fixture_test(fixture, 'added', passes=True)
        self._assert_fixture_test(fixture, 'existing', passes=False)
        fixture.assert_selection(
            ['src/cann_ops_tilelang/__init__.py', 'src/cann_ops_tilelang/newop.py', 'tests/test_added.py'],
            'full',
            ['tests'],
            base_ref='HEAD',
        )

    def _safe(self, source, external=None, shadowed=frozenset()):
        tree = ast.parse(source)
        node = next(node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))
        return annotations.safe_registration_annotations(
            node,
            {'torch': 'torch', 'typing': 'typing'} if external is None else external,
            shadowed,
        )

    def _assert_fixture_test(self, fixture, name, *, passes):
        result = subprocess.run(
            [
                sys.executable,
                '-B',
                '-c',
                f'import runpy; runpy.run_path("tests/test_{name}.py")["test_{name}"]()',
            ],
            cwd=fixture.root,
            env={**os.environ, 'PYTHONPATH': str(fixture.root / 'src'), 'OPS_TILELANG_REVIEW_CONFIG': '1'},
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(result.returncode == 0, passes, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
