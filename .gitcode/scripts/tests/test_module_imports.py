# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT

"""Check test instrumentation imports without loading torch or an NPU runtime."""

from __future__ import annotations

import ast
import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SRC_PACKAGE = ROOT / 'src/cann_ops_tilelang'
TESTS_DIR = ROOT / 'tests'
INSTRUMENTATION_HELPERS = {
    'record_jit_core_counts': 1,
    'track_kernel_cores': 1,
    'record_quant_config_factory': 0,
}


def _package(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__package__ = name
    module.__path__ = []
    return module


def _stub_implementations() -> tuple[
    dict[str, types.ModuleType],
    list[tuple[types.ModuleType, object]],
    set[tuple[str, str]],
]:
    """Keep real package exports while replacing hardware-dependent children."""
    root = _package('cann_ops_tilelang')
    modules: dict[str, types.ModuleType] = {root.__name__: root}
    initializers: list[tuple[types.ModuleType, object]] = []
    shadowed: set[tuple[str, str]] = set()
    for init_py in sorted(SRC_PACKAGE.rglob('__init__.py'), key=lambda p: (len(p.parts), p)):
        rel_parts = init_py.relative_to(ROOT / 'src').parent.parts
        pkg_name = '.'.join(rel_parts)
        package = modules.setdefault(pkg_name, _package(pkg_name))
        parent_name = '.'.join(rel_parts[:-1])
        if parent_name in modules:
            setattr(modules[parent_name], rel_parts[-1], package)
        for child_py in sorted(init_py.parent.glob('*.py')):
            if child_py.name == '__init__.py':
                continue
            mod_name = f'{pkg_name}.{child_py.stem}'
            child = modules.setdefault(mod_name, types.ModuleType(mod_name))
            child.__package__ = pkg_name
            setattr(package, child_py.stem, child)
        # Root-level modules need stubs too; the root initializer imports the
        # hardware-dependent public API and must remain unexecuted.
        if init_py.parent == SRC_PACKAGE:
            continue
        tree = ast.parse(init_py.read_text(encoding='utf-8-sig'), filename=str(init_py))
        for node in tree.body:
            if not isinstance(node, ast.ImportFrom) or node.level != 1 or not node.module:
                continue
            child_name = f'{pkg_name}.{node.module}'
            child = modules.setdefault(child_name, types.ModuleType(child_name))
            child.__package__ = pkg_name
            setattr(package, node.module, child)
            for alias in node.names:
                exported = alias.asname or alias.name
                if (init_py.parent / f'{exported}.py').is_file():
                    shadowed.add((pkg_name, exported))
                # Any callable distinguishes an exported operator from its implementation module.
                setattr(child, alias.name, lambda: None)
        initializers.append((package, compile(tree, str(init_py), 'exec')))
    return modules, initializers, shadowed


def _constant_internal_import_modules(tree: ast.AST) -> list[tuple[int, str]]:
    """Find constant-string import_module('cann_ops_tilelang....') calls in a test file."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or len(node.args) != 1 or node.keywords:
            continue
        is_import_module = (isinstance(node.func, ast.Name) and node.func.id == 'import_module') or (
            isinstance(node.func, ast.Attribute) and node.func.attr == 'import_module'
        )
        arg = node.args[0]
        if not is_import_module or not isinstance(arg, ast.Constant):
            continue
        if isinstance(arg.value, str) and arg.value.startswith('cann_ops_tilelang.'):
            found.append((node.lineno, arg.value))
    return found


class ModuleImportsTests(unittest.TestCase):
    def test_instrumentation_imports_resolve_to_implementation_modules(self):
        self._assert_instrumentation_imports_resolve_to_implementation_modules()

    def test_root_module_imports_do_not_execute_hardware_dependent_source(self):
        with tempfile.TemporaryDirectory(prefix='ops-tilelang-module-imports-') as temp:
            root = Path(temp)
            package = root / 'src/cann_ops_tilelang'
            package.mkdir(parents=True)
            for filename in ('__init__.py', 'config.py', 'utils.py'):
                (package / filename).write_text("raise AssertionError('source must not execute')\n", encoding='utf-8')
            tests = root / 'tests'
            tests.mkdir()
            (tests / 'test_root_imports.py').write_text(
                'from importlib import import_module\n'
                "config_module = import_module('cann_ops_tilelang.config')\n"
                "utils_module = import_module('cann_ops_tilelang.utils')\n",
                encoding='utf-8',
            )
            with patch.multiple(sys.modules[__name__], ROOT=root, SRC_PACKAGE=package, TESTS_DIR=tests):
                self._assert_instrumentation_imports_resolve_to_implementation_modules()

    def _assert_instrumentation_imports_resolve_to_implementation_modules(self):
        modules, initializers, shadowed = _stub_implementations()
        with patch.dict(sys.modules, modules):
            for package, code in initializers:
                exec(code, package.__dict__)
            checked_import_modules = 0
            for py_file in sorted(TESTS_DIR.rglob('*.py')):
                relative = py_file.relative_to(ROOT).as_posix()
                tree = ast.parse(py_file.read_text(encoding='utf-8-sig'), filename=relative)
                from_imports: dict[str, tuple[str, str, int]] = {}
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        for alias in node.names:
                            local = alias.asname or alias.name
                            from_imports[local] = (node.module, alias.name, node.lineno)
                            if local.endswith('_module'):
                                with self.subTest(file=relative, line=node.lineno, name=local):
                                    self.assertNotIn(
                                        (node.module, alias.name),
                                        shadowed,
                                        f'{local} imports shadowed operator export instead of submodule',
                                    )
                for lineno, target_module in _constant_internal_import_modules(tree):
                    checked_import_modules += 1
                    with self.subTest(file=relative, line=lineno, module=target_module):
                        value = importlib.import_module(target_module)
                        self.assertIsInstance(value, types.ModuleType, f'{target_module} is a public operator export')
                        self.assertIs(value, modules[target_module])
                for node in ast.walk(tree):
                    if not isinstance(node, ast.Call):
                        continue
                    target_arg = None
                    if isinstance(node.func, ast.Attribute) and node.func.attr == 'setattr' and node.args:
                        target_arg = node.args[0]
                    elif isinstance(node.func, ast.Name) and node.func.id in INSTRUMENTATION_HELPERS:
                        idx = INSTRUMENTATION_HELPERS[node.func.id]
                        if len(node.args) > idx:
                            target_arg = node.args[idx]
                    if isinstance(target_arg, ast.Name) and target_arg.id in from_imports:
                        pkg, orig, _ = from_imports[target_arg.id]
                        with self.subTest(file=relative, line=node.lineno, target=target_arg.id):
                            self.assertNotIn(
                                (pkg, orig),
                                shadowed,
                                f'{target_arg.id} ({pkg}.{orig}) is shadowed by a public operator export',
                            )
            self.assertGreater(checked_import_modules, 0)


if __name__ == '__main__':
    unittest.main()
