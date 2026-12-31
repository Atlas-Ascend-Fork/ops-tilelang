#!/usr/bin/env python3
# MIT License
#
# Copyright (c) 2026 ops-tilelang contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Select affected pytest files without importing the operator package."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import logging
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath


def _load_annotation_helpers():
    # Resolve the sibling file directly: callers loading this script by path
    # need not change sys.path, and unrelated same-name modules cannot shadow it.
    path = Path(__file__).resolve().with_name('initializer_annotations.py')
    spec = importlib.util.spec_from_file_location('_ops_tilelang_initializer_annotations', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load initializer annotation helpers: {path}')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


_annotation_helpers = _load_annotation_helpers()
safe_registration_annotations = _annotation_helpers.safe_registration_annotations
safe_type_expression = _annotation_helpers.safe_type_expression

LOGGER = logging.getLogger(__name__)
_LOGGER_REGISTRY_NAMES = frozenset({'setLoggerClass', '_loggerClass', 'loggerClass', 'loggerDict'})


@dataclass(frozen=True)
class Selection:
    mode: str
    targets: tuple[str, ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Reference:
    module: str
    names: tuple[str, ...] = ()


@dataclass(frozen=True)
class DeclarativeInit:
    exports: dict[str, Reference]
    exported_all: tuple[str, ...] | None
    execution_order: tuple[str | tuple[str, Reference], ...] = ()


def _internal(module: str) -> bool:
    return any(module == root or module.startswith(root + '.') for root in ('cann_ops_tilelang', 'tests'))


def _test_file(path: str) -> bool:
    name = PurePosixPath(path).name
    return path.startswith('tests/') and (fnmatchcase(name, 'test_*.py') or fnmatchcase(name, '*_test.py'))


def _document(path: str) -> bool:
    if path.startswith('docs/') and PurePosixPath(path).suffix.lower() in {
        '.html',
        '.png',
        '.jpg',
        '.jpeg',
        '.svg',
        '.webp',
        '.pdf',
    }:
        return True
    return PurePosixPath(path).suffix.lower() in {'.md', '.rst'} or PurePosixPath(path).name in {
        'LICENSE',
        'NOTICE',
        'COPYING',
    }


def _normalize(path: str) -> str:
    path = path.strip().replace('\\', '/')
    parsed = PurePosixPath(path)
    has_invalid_component = '..' in parsed.parts or ':' in path
    if not path or parsed.is_absolute() or has_invalid_component:
        raise ValueError(f'invalid repository-relative changed path: {path!r}')
    return str(parsed)


def _single_string_argument(call: ast.Call) -> str | None:
    if len(call.args) != 1 or call.keywords:
        return None
    argument = call.args[0]
    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
        return argument.value
    return None


def _file_spec_references(nodes: list[ast.AST], parents: dict[ast.AST, ast.AST]) -> list[ast.AST]:
    """Find file-spec APIs/aliases whose loaded imports cannot be resolved statically."""
    bindings: dict[str, set[str]] = defaultdict(set)
    found = []
    for node in nodes:
        if isinstance(node, ast.Import):
            for item in node.names:
                name = item.asname or item.name.split('.')[0]
                bindings[name].add(item.name if item.asname else name)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            for item in node.names:
                if item.name == '*' and node.module == 'importlib.util':
                    found.append(node)
                bindings[item.asname or item.name].add(f'{node.module}.{item.name}')
    for node in nodes:
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            continue
        root, attributes = node, []
        while isinstance(root, ast.Attribute):
            attributes.append(root.attr)
            root = root.value
        if not isinstance(root, ast.Name):
            continue
        suffix = ''.join('.' + name for name in reversed(attributes))
        qualified = {name + suffix for name in bindings.get(root.id, ())}
        parent = parents.get(node)
        nested_attribute = isinstance(parent, ast.Attribute) and parent.value is node
        if 'importlib.util.spec_from_file_location' in qualified or (
            qualified.intersection({'importlib', 'importlib.util'}) and not nested_attribute
        ):
            found.append(node)
    return found


def _import_time_imports(tree: ast.Module) -> list[ast.Import | ast.ImportFrom]:
    """Include imports in module control flow and class bodies, without resolving branches."""
    found = []
    pending: list[ast.AST] = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            found.append(node)
        pending.extend(ast.iter_child_nodes(node))
    return found


def _runtime_body(tree: ast.Module) -> list[ast.stmt]:
    """Omit type-only imports when a preceding import proves the guard false."""
    bindings = {}
    body = []
    for node in tree.body:
        if isinstance(node, ast.If) and _resolve_dotted_external(node.test, bindings) == 'typing.TYPE_CHECKING':
            body.extend(node.orelse)
        else:
            body.append(node)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == '*':
                    bindings.clear()
                    break
                name = alias.asname or alias.name.split('.')[0]
                if isinstance(node, ast.ImportFrom):
                    bindings[name] = '.' * node.level + (node.module or '') + '.' + alias.name
                else:
                    bindings[name] = alias.name if alias.asname else name
        else:
            # Arbitrary executable statements may rebind an imported name.
            bindings.clear()
    return body


def _uses_logger_registry(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute):
        if node.attr == 'getLogger':
            return not isinstance(node.ctx, ast.Load)
        return node.attr in _LOGGER_REGISTRY_NAMES
    if isinstance(node, ast.alias):
        return node.name in _LOGGER_REGISTRY_NAMES
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value == 'getLogger' or node.value in _LOGGER_REGISTRY_NAMES
    return False


def _shadows_builtin(nodes: list[ast.AST], name: str) -> bool:
    for node in nodes:
        match node:
            case ast.Name(id=bound, ctx=ast.Store()) | ast.arg(arg=bound) | ast.MatchMapping(rest=bound):
                if bound == name:
                    return True
            case ast.alias():
                if (node.asname or node.name.split('.')[0]) in {name, '*'}:
                    return True
            case (
                ast.FunctionDef()
                | ast.AsyncFunctionDef()
                | ast.ClassDef()
                | ast.ExceptHandler()
                | ast.MatchAs()
                | ast.MatchStar()
            ):
                if node.name == name:
                    return True
    return False


def _forwards_parameters(call: ast.Call, parents: dict[ast.AST, ast.AST]) -> bool:
    # Only **locals() in a simple function return forwards its own arguments.
    # Module/class scopes, stored dictionaries and computed lookups stay dynamic.
    parent = parents.get(call)
    if call.args or call.keywords:
        return False
    if not isinstance(parent, ast.keyword) or parent.arg is not None:
        return False
    current = parents.get(parent)
    while isinstance(current, ast.Call):
        current = parents.get(current)
    if not isinstance(current, ast.Return):
        return False
    function = parents.get(current)
    return (
        isinstance(function, ast.FunctionDef)
        and isinstance(parents.get(function), ast.Module)
        and function.body[-1] is current
        and all(_is_docstring_node(n) or isinstance(n, ast.Assert) for n in function.body[:-1])
    )


class DependencyGraph:
    """Track file dependencies, resolving package exports to their definitions.

    Package initializers are not expanded for every import: importing ops.foo
    depends on foo's definition, not every symbol re-exported by ops. Changes
    to initializers themselves require the full suite unless verified against
    a git base revision as purely additive declarative exports.
    """

    def __init__(self, root: Path):
        self.modules: dict[str, str] = {}
        self.packages: set[str] = set()
        self.trees: dict[str, ast.Module] = {}
        self.exports: dict[str, dict[str, Reference]] = defaultdict(dict)
        self.reexports_package: set[str] = set()
        self.edges: dict[str, set[str]] = defaultdict(set)
        self.export_list_readers: dict[str, set[str]] = defaultdict(set)
        self.custom_logging = False
        self.global_problems: list[str] = []
        self.uncertain_files: dict[str, list[str]] = defaultdict(list)
        for directory in ('src/cann_ops_tilelang', 'tests'):
            for file in sorted((root / directory).rglob('*.py')):
                path = file.relative_to(root).as_posix()
                parts = list(PurePosixPath(path).with_suffix('').parts)
                if parts[0] == 'src':
                    parts.pop(0)
                is_package = parts[-1] == '__init__'
                if is_package:
                    parts.pop()
                module = '.'.join(parts)
                if module in self.modules:
                    self.global_problems.append(f'ambiguous module {module}')
                self.modules[module] = path
                for length in range(1, len(parts) + int(is_package)):
                    self.packages.add('.'.join(parts[:length]))
                try:
                    tree = ast.parse(file.read_text(encoding='utf-8-sig'), filename=path)
                    if not is_package:
                        tree.body = _runtime_body(tree)
                    self.trees[module] = tree
                except (OSError, UnicodeError, SyntaxError) as error:
                    self.global_problems.append(f'cannot parse {path}: {error}')
        # Build all export tables before resolving any import chain.
        for module, tree in self.trees.items():
            for node in tree.body:
                for name, reference in self.import_bindings(module, node):
                    self.exports[module][name] = reference
            # A conditional or class-scope binding cannot be represented by the
            # single-reference export table. Do not silently omit or overwrite it.
            # Test modules also execute imports during collection, potentially
            # initializing state read by otherwise unrelated tests.
            direct_nodes = set(tree.body)
            for node in _import_time_imports(tree):
                if node not in direct_nodes and self.import_bindings(module, node):
                    self.global_problems.append(
                        f'{self.modules[module]}:{node.lineno}: internal import in control flow or class scope'
                    )
        changed = True
        while changed:
            changed = False
            for module, exports in list(self.exports.items()):
                if module in self.packages or module in self.reexports_package:
                    continue
                for reference in exports.values():
                    try:
                        _, target_module, is_namespace = self._resolve_targets(reference)
                        if is_namespace or target_module in self.reexports_package:
                            self.reexports_package.add(module)
                            changed = True
                            break
                    except ValueError:
                        pass
        for module, tree in self.trees.items():
            self._scan(module, tree)

    @property
    def problems(self) -> list[str]:
        file_problems = [msg for path in sorted(self.uncertain_files) for msg in self.uncertain_files[path]]
        return [*self.global_problems, *file_problems]

    def affected_files(self, changed: str) -> set[str]:
        reverse: dict[str, set[str]] = defaultdict(set)
        for consumer, dependencies in self.edges.items():
            for dependency in dependencies:
                reverse[dependency].add(consumer)
        visited, pending = set(), [changed]
        while pending:
            path = pending.pop()
            if path not in visited:
                visited.add(path)
                pending.extend(reverse[path] - visited)
        return visited

    def import_bindings(self, module: str, node: ast.AST) -> list[tuple[str, Reference]]:
        if isinstance(node, ast.Import):
            return [
                (
                    item.asname or item.name.split('.')[0],
                    Reference(item.name if item.asname else item.name.split('.')[0]),
                )
                for item in node.names
                if _internal(item.name)
            ]
        if isinstance(node, ast.ImportFrom):
            base = self._base(module, node)
            if _internal(base):
                return [(item.asname or item.name, Reference(base, (item.name,))) for item in node.names]
        return []

    def resolve_reference(self, reference: Reference) -> tuple[set[str], str | None, bool]:
        """Resolve an internal reference without exposing recursive traversal state."""
        return self._resolve_targets(reference)

    def _record_uncertain(self, path: str, message: str) -> None:
        # Source functions can run during import or mutate state consumed by
        # other modules. Without a call/side-effect graph, their scope is global.
        if path.startswith('src/') or PurePosixPath(path).name == '__init__.py':
            self.global_problems.append(message)
        else:
            self.uncertain_files[path].append(message)

    def _base(self, module: str, node: ast.ImportFrom) -> str:
        if not node.level:
            return node.module or ''
        package = module if module in self.packages else module.rpartition('.')[0]
        parts = package.split('.')
        if node.level > len(parts):
            self.global_problems.append(f'invalid relative import in {self.modules[module]}:{node.lineno}')
            return ''
        prefix = parts[: len(parts) - node.level + 1]
        return '.'.join(prefix + ([node.module] if node.module else []))

    def _resolve_targets(
        self, reference: Reference, seen: frozenset[Reference] = frozenset()
    ) -> tuple[set[str], str | None, bool]:
        module, names = reference.module, reference.names
        if reference in seen:
            raise ValueError(f'cyclic package export: {module}.{".".join(names)}')
        if module not in self.packages:
            if module not in self.modules:
                raise ValueError(f'unresolved internal module: {module}')
            dependencies = {self.modules[module]}
            if names:
                exported = self.exports.get(module, {}).get(names[0])
                if exported and exported != Reference(module, (names[0],)):
                    nested, target_module, is_namespace = self._resolve_targets(
                        Reference(exported.module, exported.names + names[1:]), seen | {reference}
                    )
                    return dependencies | nested, target_module, is_namespace
                return dependencies, None, False
            return dependencies, module, False
        if not names:
            return set(), None, True  # A namespace, not a dependency on every exported symbol.
        if names[0] == '*':
            raise ValueError(f'star import from internal package: {module}')
        if names[0] == '__all__' and module in self.trees:
            init = _parse_declarative_init(module, self.trees[module])
            if init is not None and init.exported_all is not None:
                return {self.modules[module]}, None, False
        exported = self.exports.get(module, {}).get(names[0])
        child = module + '.' + names[0]
        if exported and exported != Reference(module, (names[0],)):
            return self._resolve_targets(Reference(exported.module, exported.names + names[1:]), seen | {reference})
        if child in self.modules or child in self.packages:
            return self._resolve_targets(Reference(child, names[1:]), seen | {reference})
        raise ValueError(f'unresolved internal export: {child}')

    def _scan(self, module: str, tree: ast.Module) -> None:
        path = self.modules[module]
        bindings: dict[str, set[Reference]] = defaultdict(set)
        loader_names = {'__import__'}
        importlib_names = {'importlib'}
        nodes = list(ast.walk(tree))
        # Creating a named logger can execute a custom factory or change an observed registry.
        self.custom_logging = self.custom_logging or any(_uses_logger_registry(node) for node in nodes)
        parents = {child: parent for parent in nodes for child in ast.iter_child_nodes(parent)}
        for node in _file_spec_references(nodes, parents):
            self._record_uncertain(path, f'{path}:{getattr(node, "lineno", 0)}: dynamic Python file-spec import')

        def depend_targets(reference: Reference, node: ast.AST) -> tuple[set[str], str | None, bool]:
            try:
                dependencies, target_module, is_namespace = self._resolve_targets(reference)
                for dependency in dependencies:
                    if dependency.endswith('/__init__.py'):
                        # A literal __all__ depends on the export list, not the bodies of all exported operators.
                        self.export_list_readers[dependency].add(path)
                    else:
                        self.edges[path].add(dependency)
                return dependencies, target_module, is_namespace
            except ValueError as error:
                self.global_problems.append(f'{path}:{getattr(node, "lineno", 0)}: {error}')
                return set(), None, True

        def depend(reference: Reference, node: ast.AST) -> bool:
            dependencies, _, _ = depend_targets(reference, node)
            return bool(dependencies)

        for node in nodes:
            for name, reference in self.import_bindings(module, node):
                bindings[name].add(reference)
                depend(reference, node)
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(isinstance(target, ast.Name) and target.id == 'pytest_plugins' for target in targets):
                    try:
                        plugins = ast.literal_eval(node.value)
                        plugins = [plugins] if isinstance(plugins, str) else plugins
                        if not isinstance(plugins, (list, tuple)) or not all(isinstance(item, str) for item in plugins):
                            raise ValueError('expected constant plugin names')
                        for plugin in plugins:
                            if _internal(plugin) and not depend(Reference(plugin), node):
                                if plugin in self.modules:
                                    self.edges[path].add(self.modules[plugin])
                                else:
                                    self.global_problems.append(
                                        f'{path}:{node.lineno}: unresolved pytest plugin {plugin}'
                                    )
                    except (ValueError, TypeError):
                        self.global_problems.append(f'{path}:{node.lineno}: dynamic pytest_plugins declaration')
            if isinstance(node, ast.Import):
                for item in node.names:
                    if _internal(item.name):
                        depend(Reference(item.name), node)
                    if item.name == 'importlib':
                        importlib_names.add(item.asname or item.name)
            elif isinstance(node, ast.ImportFrom) and node.module == 'importlib':
                loader_names.update(item.asname or item.name for item in node.names if item.name == 'import_module')

        def _constant_leaf_import_name(call: ast.Call) -> str | None:
            function = call.func
            is_import_module_call = (
                isinstance(function, ast.Name) and function.id in loader_names and function.id != '__import__'
            ) or (
                isinstance(function, ast.Attribute)
                and function.attr == 'import_module'
                and isinstance(function.value, ast.Name)
                and function.value.id in importlib_names
            )
            if not is_import_module_call:
                return None
            imported = _single_string_argument(call)
            if not imported or imported.startswith('.'):
                return None
            if _internal(imported) and imported not in self.packages:
                return imported
            return None

        for node in nodes:
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Call):
                imported = _constant_leaf_import_name(node.value)
                if imported is not None:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        if isinstance(target, ast.Name):
                            bindings[target.id].add(Reference(imported))

        def references(node: ast.AST) -> list[Reference]:
            attributes = []
            while isinstance(node, ast.Attribute):
                attributes.append(node.attr)
                node = node.value
            if isinstance(node, ast.Call):
                imported = _constant_leaf_import_name(node)
                if imported is not None:
                    return [Reference(imported, tuple(reversed(attributes)))]
                return []
            if not isinstance(node, ast.Name):
                return []
            return [Reference(ref.module, ref.names + tuple(reversed(attributes))) for ref in bindings.get(node.id, ())]

        for node in nodes:
            parent = parents.get(node)
            is_direct_call = isinstance(parent, ast.Call) and parent.func is node
            is_loader_name = isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in loader_names
            if is_loader_name and not is_direct_call:
                self._record_uncertain(path, f'{path}:{node.lineno}: dynamic import function used as a value')
            if isinstance(node, ast.Attribute):
                is_import_module = (
                    node.attr == 'import_module'
                    and isinstance(node.value, ast.Name)
                    and node.value.id in importlib_names
                )
                if is_import_module and not is_direct_call:
                    self._record_uncertain(path, f'{path}:{node.lineno}: dynamic import function used as a value')
                if not isinstance(parent, ast.Attribute) or parent.value is not node:
                    for reference in references(node):
                        _, target_module, is_namespace = depend_targets(reference, node)
                        if is_namespace or target_module in self.reexports_package:
                            self._record_uncertain(path, f'{path}:{node.lineno}: internal package used dynamically')
            elif isinstance(node, ast.Call):
                function = node.func
                is_dunder_import = isinstance(function, ast.Name) and function.id == '__import__'
                is_import_module_call = (
                    isinstance(function, ast.Name) and function.id in loader_names and not is_dunder_import
                ) or (
                    isinstance(function, ast.Attribute)
                    and function.attr == 'import_module'
                    and isinstance(function.value, ast.Name)
                    and function.value.id in importlib_names
                )
                if is_dunder_import or is_import_module_call:
                    name = _single_string_argument(node)
                    is_internal_builtin_import = is_dunder_import and name is not None and _internal(name)
                    if name is None or name.startswith('.') or is_internal_builtin_import:
                        self._record_uncertain(path, f'{path}:{node.lineno}: dynamic internal import')
                    elif _internal(name):
                        if name in self.packages:
                            self._record_uncertain(path, f'{path}:{node.lineno}: internal package loaded dynamically')
                        else:
                            depend(Reference(name), node)
                            if name in self.reexports_package:
                                assigned_to_name = (
                                    isinstance(parent, ast.Assign)
                                    and parent.value is node
                                    and all(isinstance(target, ast.Name) for target in parent.targets)
                                ) or (
                                    isinstance(parent, ast.AnnAssign)
                                    and parent.value is node
                                    and isinstance(parent.target, ast.Name)
                                )
                                direct_attr = isinstance(parent, ast.Attribute) and parent.value is node
                                direct_attr_call = (
                                    isinstance(parent, ast.Call)
                                    and isinstance(parent.func, ast.Name)
                                    and parent.func.id in {'getattr', 'hasattr', 'setattr', 'delattr'}
                                    and bool(parent.args)
                                    and parent.args[0] is node
                                )
                                if not assigned_to_name and not direct_attr and not direct_attr_call:
                                    self._record_uncertain(
                                        path,
                                        f'{path}:{node.lineno}: internal package re-export loaded dynamically',
                                    )
                if (
                    isinstance(function, ast.Name)
                    and function.id in {'getattr', 'hasattr', 'setattr', 'delattr'}
                    and node.args
                ):
                    refs = references(node.args[0])
                    attribute = (
                        node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else None
                    )
                    for reference in refs:
                        if function.id in {'setattr', 'delattr'}:
                            self.global_problems.append(f'{path}:{node.lineno}: dynamic internal attribute mutation')
                        elif isinstance(attribute, str):
                            _, target_module, is_namespace = depend_targets(
                                Reference(reference.module, reference.names + (attribute,)), node
                            )
                            if is_namespace or target_module in self.reexports_package:
                                self._record_uncertain(path, f'{path}:{node.lineno}: internal package used dynamically')
                        else:
                            self._record_uncertain(path, f'{path}:{node.lineno}: dynamic internal attribute access')
                if isinstance(function, ast.Name) and function.id in {'eval', 'exec', 'globals', 'locals'}:
                    if (
                        function.id == 'locals'
                        and _forwards_parameters(node, parents)
                        and not _shadows_builtin(nodes, 'locals')
                    ):
                        continue
                    self._record_uncertain(path, f'{path}:{node.lineno}: dynamic namespace access')
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in bindings:
                parent = parents.get(node)
                if isinstance(parent, ast.Attribute) and parent.value is node:
                    continue
                is_attribute_access = (
                    isinstance(parent, ast.Call)
                    and isinstance(parent.func, ast.Name)
                    and parent.func.id in {'getattr', 'hasattr', 'setattr', 'delattr'}
                )
                if is_attribute_access and parent.args and parent.args[0] is node:
                    continue
                for reference in bindings[node.id]:
                    _, target_module, is_namespace = depend_targets(reference, node)
                    if is_namespace or target_module in self.reexports_package:
                        self._record_uncertain(path, f'{path}:{node.lineno}: internal package used dynamically')


def _affected_tests_or_full_reason(graph: DependencyGraph, path: str, full_reason: str | None = None) -> set[str] | str:
    affected_files = graph.affected_files(path)
    if any(PurePosixPath(consumer).name == 'conftest.py' for consumer in affected_files):
        return full_reason or f'{path}: affects implicitly loaded pytest fixtures'
    affected = {consumer for consumer in affected_files if _test_file(consumer)}
    if not affected:
        return full_reason or f'{path}: no affected tests could be established'
    return affected


def _module_name(path: str) -> str:
    parts = list(PurePosixPath(path).with_suffix('').parts)
    if parts and parts[0] == 'src':
        parts.pop(0)
    if parts and parts[-1] == '__init__':
        parts.pop()
    return '.'.join(parts)


def _resolve_package_import_base(package: str, node: ast.ImportFrom) -> str | None:
    if not node.level:
        return node.module or ''
    parts = package.split('.')
    if node.level > len(parts):
        return None
    prefix = parts[: len(parts) - node.level + 1]
    return '.'.join(prefix + ([node.module] if node.module else []))


def _parse_all_assignment(node: ast.Assign) -> tuple[str, ...] | None:
    if len(node.targets) != 1:
        return None
    target = node.targets[0]
    if not isinstance(target, ast.Name) or target.id != '__all__':
        return None
    if not isinstance(node.value, (ast.List, ast.Tuple)):
        return None
    names = []
    for element in node.value.elts:
        if not isinstance(element, ast.Constant) or not isinstance(element.value, str):
            return None
        names.append(element.value)
    return tuple(names)


def _parse_declarative_import_stmt(node: ast.Import) -> list[tuple[str, Reference]] | None:
    items = []
    for alias in node.names:
        if not _internal(alias.name):
            return None
        local = alias.asname or alias.name.split('.')[0]
        target = alias.name if alias.asname else alias.name.split('.')[0]
        items.append((local, Reference(target)))
    return items


def _parse_declarative_import_from(package: str, node: ast.ImportFrom) -> list[tuple[str, Reference]] | None:
    if node.level == 0 and node.module == '__future__':
        if all(alias.name == 'annotations' and alias.asname is None for alias in node.names):
            return []
        return None
    base = _resolve_package_import_base(package, node)
    if not base or not _internal(base):
        return None
    items = []
    for alias in node.names:
        if alias.name == '*':
            return None
        items.append((alias.asname or alias.name, Reference(base, (alias.name,))))
    return items


def _parse_declarative_import(package: str, node: ast.Import | ast.ImportFrom) -> list[tuple[str, Reference]] | None:
    if isinstance(node, ast.Import):
        return _parse_declarative_import_stmt(node)
    return _parse_declarative_import_from(package, node)


def _is_docstring_node(node: ast.AST) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def _parse_declarative_init(package: str, tree: ast.Module) -> DeclarativeInit | None:
    exports: dict[str, Reference] = {}
    exported_all: tuple[str, ...] | None = None
    execution_order: list[str | tuple[str, Reference]] = []
    for index, node in enumerate(tree.body):
        if index == 0 and _is_docstring_node(node):
            continue
        if isinstance(node, ast.Assign):
            parsed_all = _parse_all_assignment(node)
            if parsed_all is None or exported_all is not None:
                return None
            exported_all = parsed_all
            execution_order.append('__all__')
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            parsed_imports = _parse_declarative_import(package, node)
            if parsed_imports is None:
                return None
            for name, reference in parsed_imports:
                if name.startswith('__') and name.endswith('__'):
                    return None
                if name in exports and exports[name] != reference:
                    return None
                exports[name] = reference
                execution_order.append((name, reference))
            continue
        return None
    return DeclarativeInit(exports, exported_all, tuple(execution_order))


def _git_run(root: Path, *args: str) -> subprocess.CompletedProcess[str] | None:
    try:
        executable = shutil.which('git')
        if executable is None:
            return None
        return subprocess.run(
            [str(Path(executable).resolve()), '-C', str(root), *args],
            capture_output=True,
            text=True,
            encoding='utf-8-sig',
            errors='strict',
            check=False,
        )
    except (OSError, UnicodeError):
        return None


def _git_commit_exists(root: Path, base_ref: str) -> bool:
    if not base_ref or base_ref.startswith('-'):
        return False
    result = _git_run(root, 'rev-parse', '--verify', '--quiet', f'{base_ref}^{{commit}}')
    return result is not None and result.returncode == 0


def _git_object_exists(root: Path, base_ref: str, path: str) -> bool | None:
    result = _git_run(root, 'ls-tree', '--full-tree', base_ref, '--', path)
    if result is None or result.returncode != 0:
        return None
    return bool(result.stdout.strip())


def _read_base_declarative_init(root: Path, base_ref: str, path: str, module: str) -> DeclarativeInit | str:
    exists = _git_object_exists(root, base_ref, path)
    if exists is None:
        return f'{path}: cannot inspect base package initializer'
    if not exists:
        parent_dir = PurePosixPath(path).parent.as_posix()
        old_module = _git_object_exists(root, base_ref, f'{parent_dir}.py')
        if old_module is None:
            return f'{path}: cannot inspect base package module'
        if old_module:
            return f'{path}: new package replaces existing module'
        return DeclarativeInit({}, None)
    result = _git_run(root, 'show', f'{base_ref}:{path}')
    if result is None or result.returncode != 0:
        return f'{path}: cannot inspect base package initializer'
    try:
        old_tree = ast.parse(result.stdout, filename=path)
    except SyntaxError:
        return f'{path}: cannot parse base package initializer'
    old_init = _parse_declarative_init(module, old_tree)
    if old_init is None:
        return f'{path}: base package initializer is non-declarative'
    return old_init


_SAFE_EXTERNAL_ROOTS = frozenset(
    {
        '__future__',
        'collections',
        'contextlib',
        'dataclasses',
        'enum',
        'functools',
        'itertools',
        'logging',
        'math',
        'numbers',
        'os',
        'struct',
        'threading',
        'tilelang',
        'torch',
        'tvm',
        'typing',
    }
)
_SAFE_FUNCTION_DECORATORS = frozenset(
    {
        'functools.cache',
        'functools.lru_cache',
        'tilelang.ascend.language.macro',
        'tilelang.jit',
        'tilelang.language.macro',
        'torch.inference_mode',
        'torch.no_grad',
    }
)
_SAFE_METHOD_DECORATORS = frozenset({'classmethod', 'property', 'staticmethod'})
_SAFE_CLASS_DECORATORS = frozenset({'dataclasses.dataclass'})
_SAFE_CLASS_BASES = frozenset({'enum.Enum', 'enum.IntEnum', 'enum.StrEnum', 'object', 'typing.NamedTuple'})
_SAFE_PURE_CALLS = frozenset(
    {
        'collections.namedtuple',
        'threading.Lock',
        'threading.RLock',
    }
)
_SAFE_BUILTIN_CALLS = frozenset(
    {'bool', 'dict', 'float', 'frozenset', 'int', 'len', 'list', 'max', 'min', 'range', 'set', 'str', 'sum', 'tuple'}
)
_SAFE_DTYPE_NAMES = frozenset(
    {
        'bfloat16',
        'bool',
        'complex32',
        'complex64',
        'complex128',
        'double',
        'float',
        'float16',
        'float32',
        'float64',
        'float4_e2m1fn',
        'float8_e4m3fn',
        'float8_e4m3fnuz',
        'float8_e5m2',
        'float8_e5m2fnuz',
        'float8_e8m0fnu',
        'half',
        'int',
        'int8',
        'int16',
        'int32',
        'int64',
        'long',
        'short',
        'uint8',
        'uint16',
        'uint32',
        'uint64',
    }
)


def _validate_all_changes(path: str, old_init: DeclarativeInit, new_init: DeclarativeInit) -> frozenset[str] | str:
    if old_init.exported_all is not None:
        if new_init.exported_all is None or not set(old_init.exported_all).issubset(new_init.exported_all):
            return f'{path}: package __all__ entries changed or removed'
    elif new_init.exported_all is not None and not set(old_init.exports).issubset(new_init.exported_all):
        return f'{path}: package __all__ omits existing exports'
    added_all = frozenset(new_init.exported_all or ()) - frozenset(old_init.exported_all or ())
    if not added_all.issubset(new_init.exports):
        return f'{path}: package __all__ references unknown export'
    return added_all


def _validate_additive_init(path: str, old_init: DeclarativeInit, new_init: DeclarativeInit) -> list[str] | str:
    for name, reference in old_init.exports.items():
        if new_init.exports.get(name) != reference:
            return f'{path}: existing package export {name} changed or removed'
    previous_order = tuple(item for item in new_init.execution_order if item in old_init.execution_order)
    if previous_order != old_init.execution_order:
        return f'{path}: existing initializer execution order changed'
    added_all = _validate_all_changes(path, old_init, new_init)
    if isinstance(added_all, str):
        return added_all
    added_exports = {name for name in new_init.exports if name not in old_init.exports}
    return sorted(added_exports | added_all)


def _resolve_dotted_external(node: ast.AST, ext_bindings: dict[str, str]) -> str | None:
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name) or current.id not in ext_bindings:
        return None
    base = ext_bindings[current.id]
    return '.'.join([base, *reversed(parts)]) if parts else base


def _safe_external_value(node: ast.AST, ext: dict[str, str], shadowed: set[str]) -> bool:
    if safe_type_expression(node, ext, shadowed):
        return True
    resolved = _resolve_dotted_external(node, ext)
    if resolved is None:
        return False
    module, _, name = resolved.rpartition('.')
    if module in {'torch', 'tilelang.language', 'tilelang.ascend.language'}:
        return name in _SAFE_DTYPE_NAMES
    if module == 'math':
        return name in {'e', 'pi', 'tau', 'inf', 'nan'}
    return module == 'tilelang.PassConfigKey' and bool(re.fullmatch(r'[A-Z][A-Z0-9_]*', name))


def _torch_dtype_lookup(call: ast.Call) -> bool:
    """Only a literal dtype lookup can never return a registration namespace."""
    return (
        isinstance(call.func, ast.Name)
        and call.func.id == 'getattr'
        and not call.keywords
        and len(call.args) in (2, 3)
        and isinstance(call.args[1], ast.Constant)
        and call.args[1].value in _SAFE_DTYPE_NAMES
        and (len(call.args) == 2 or isinstance(call.args[2], ast.Constant) and call.args[2].value is None)
    )


def _inert_call(
    node: ast.Call,
    ext_bindings: dict[str, str],
    internal_names: set[str],
    shadowed: set[str],
) -> bool:
    if _torch_dtype_lookup(node):
        return 'getattr' not in shadowed and _resolve_dotted_external(node.args[0], ext_bindings) == 'torch'
    resolved = _resolve_dotted_external(node.func, ext_bindings)
    allowed = resolved in _SAFE_PURE_CALLS or (
        isinstance(node.func, ast.Name) and node.func.id in _SAFE_BUILTIN_CALLS and node.func.id not in shadowed
    )
    if not allowed:
        return False
    args = [*node.args, *(kw.value for kw in node.keywords)]
    return all(
        _inert_value(
            arg,
            ext_bindings,
            internal_names,
            shadowed,
            allow_internal_ref=False,
        )
        for arg in args
    )


def _inert_container(
    node: ast.AST,
    ext: dict[str, str],
    internal: set[str],
    shadowed: set[str],
    *,
    allow_internal_ref: bool = True,
) -> bool:
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        # Constructing a set invokes __hash__/__eq__; it does not merely
        # retain references like a tuple/list literal does.
        refs_ok = allow_internal_ref and not isinstance(node, ast.Set)
        return all(_inert_value(item, ext, internal, shadowed, allow_internal_ref=refs_ok) for item in node.elts)
    if isinstance(node, ast.Dict):
        keys_ok = all(_inert_value(key, ext, internal, shadowed, allow_internal_ref=False) for key in node.keys)
        vals_ok = all(
            _inert_value(
                val,
                ext,
                internal,
                shadowed,
                allow_internal_ref=allow_internal_ref and key is not None,
            )
            for key, val in zip(node.keys, node.values, strict=True)
        )
        return keys_ok and vals_ok
    if isinstance(node, ast.Subscript):
        return _inert_subscript(node, ext, internal, shadowed)
    if isinstance(node, ast.GeneratorExp):
        return _inert_genexp(node, ext, internal, shadowed)
    if isinstance(node, ast.Call):
        return _inert_call(node, ext, internal, shadowed)
    return False


def _inert_value(
    node: ast.AST | None,
    ext_bindings: dict[str, str] | None = None,
    internal_names: set[str] | None = None,
    shadowed_builtins: set[str] | None = None,
    *,
    allow_internal_ref: bool = True,
) -> bool:
    ext = ext_bindings or {}
    internal = internal_names or set()
    shadowed = shadowed_builtins or set()
    if node is None or isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Name):
        if node.id in ext:
            return _safe_external_value(node, ext, shadowed)
        return allow_internal_ref or node.id not in internal
    if isinstance(node, ast.Attribute):
        # Importing a trusted module does not make all of its objects immutable.
        # E.g. os.environ can read changing state through []/dict()/len().
        return _safe_external_value(node, ext, shadowed)
    if isinstance(node, ast.UnaryOp):
        return _inert_value(node.operand, ext, internal, shadowed, allow_internal_ref=False)
    if isinstance(node, ast.BinOp):
        return _inert_value(node.left, ext, internal, shadowed, allow_internal_ref=False) and _inert_value(
            node.right, ext, internal, shadowed, allow_internal_ref=False
        )
    return _inert_container(node, ext, internal, shadowed, allow_internal_ref=allow_internal_ref)


def _inert_subscript(node: ast.Subscript, ext: dict[str, str], internal: set[str], shadowed: set[str]) -> bool:
    # Rounding a numeric literal to a fixed precision is a common way to
    # define a kernel constant. Exclude arbitrary buffers and user protocols.
    match node:
        case ast.Subscript(
            value=ast.Call(func=unpack, args=[ast.Constant(fmt), data], keywords=[]), slice=ast.Constant(0)
        ):
            match data:
                case ast.Call(func=pack, args=[ast.Constant(other), ast.Constant(value)], keywords=[]):
                    return (
                        fmt == other
                        and fmt in {'e', 'f', 'd'}
                        and isinstance(value, (int, float))
                        and _resolve_dotted_external(unpack, ext) == 'struct.unpack'
                        and _resolve_dotted_external(pack, ext) == 'struct.pack'
                    )
    # Only verified type syntax may use subscription; an arbitrary external
    # object can implement __getitem__ or snapshot mutable configuration.
    return safe_type_expression(node, ext, shadowed | internal)


def _numeric_expression(expr: ast.AST, names: set[str]) -> bool:
    return all(
        isinstance(n, (ast.BinOp, ast.operator, ast.UnaryOp, ast.unaryop, ast.Load))
        or isinstance(n, ast.Constant)
        and type(n.value) in (int, float)
        or isinstance(n, ast.Name)
        and n.id in names
        for n in ast.walk(expr)
    )


def _integer_reduction(value: ast.AST, names: set[str], shadowed: set[str]) -> bool:
    """A closed sum over literal integers cannot call an operator or change its configuration."""
    match value:
        case ast.Call(func=ast.Name('sum'), args=[ast.GeneratorExp(elt, [gen])], keywords=[]):
            pass
        case _:
            return False
    if gen.ifs or gen.is_async:
        return False
    if not isinstance(gen.iter, ast.Call) or gen.iter.keywords:
        return False
    func = gen.iter.func
    if not isinstance(func, ast.Name) or func.id not in {'range', 'enumerate'} or {'sum', func.id} & shadowed:
        return False
    if any(not isinstance(n, (ast.Name, ast.Tuple, ast.Store)) for n in ast.walk(gen.target)):
        return False
    bound = {n.id for n in ast.walk(gen.target) if isinstance(n, ast.Name)}

    return all(_numeric_expression(arg, names) for arg in gen.iter.args) and _numeric_expression(elt, names | bound)


def _integer_reducer_call(value: ast.AST, reducers: set[str], shadowed: set[str]) -> bool:
    if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Name):
        return False
    if value.func.id not in reducers or value.keywords:
        return False
    if {'sum', 'enumerate', 'range'} & shadowed:
        return False
    return all(isinstance(arg, ast.Constant) and type(arg.value) is int for arg in value.args)


def _single_bindings(tree: ast.Module) -> bool:
    """Do not reuse facts about a constant or helper after any rebinding."""
    bound = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            names = [a.asname or a.name.split('.')[0] for a in stmt.names]
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [stmt.name]
        else:
            names = [n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
        if bound.intersection(names):
            return False
        bound.update(names)
    return True


def _inert_genexp(
    node: ast.GeneratorExp,
    ext: dict[str, str],
    internal: set[str],
    shadowed: set[str],
) -> bool:
    ext, internal, shadowed = ext.copy(), internal.copy(), shadowed.copy()
    for gen in node.generators:
        if gen.is_async or not _inert_value(gen.iter, ext, internal, shadowed, allow_internal_ref=False):
            return False
        # Comprehension targets have their own bindings and can shadow an
        # apparent builtin/external callable. Attribute targets also write
        # through existing objects when the generator is consumed.
        if any(not isinstance(part, (ast.Name, ast.Tuple, ast.List, ast.Store)) for part in ast.walk(gen.target)):
            return False
        for part in ast.walk(gen.target):
            if isinstance(part, ast.Name):
                ext.pop(part.id, None)
                internal.add(part.id)
                shadowed.add(part.id)
        if not all(_inert_value(cond, ext, internal, shadowed, allow_internal_ref=False) for cond in gen.ifs):
            return False
    return _inert_value(node.elt, ext, internal, shadowed, allow_internal_ref=False)


def _ordinary_binding(name: str) -> bool:
    return not (name.startswith('__') and name.endswith('__'))


def _safe_decorator_args(node: ast.Call, ext: dict[str, str], internal: set[str], shadowed: set[str]) -> bool:
    return all(_inert_value(arg, ext, internal, shadowed, allow_internal_ref=False) for arg in node.args) and all(
        _inert_value(kw.value, ext, internal, shadowed, allow_internal_ref=False) for kw in node.keywords
    )


def _inert_definition(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    postponed: bool,
    ext: dict[str, str],
    internal: set[str],
    shadowed: set[str],
    *,
    allow_dunder: bool = False,
) -> bool:
    if getattr(node, 'type_params', ()) or (not allow_dunder and not _ordinary_binding(node.name)):
        return False
    defaults = [*node.args.defaults, *node.args.kw_defaults]
    if not all(_inert_value(value, ext, internal, shadowed) for value in defaults):
        return False
    annotations = [arg.annotation for arg in ast.walk(node.args) if isinstance(arg, ast.arg)]
    return postponed or all(_inert_value(value, ext, internal, shadowed) for value in [*annotations, node.returns])


def _extract_custom_op_name(node: ast.Call) -> str | None:
    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
        return node.args[0].value
    for kw in node.keywords:
        if kw.arg == 'name' and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            return kw.value.value
    return None


def _is_custom_op_factory(node: ast.AST, aliases: set[str]) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr in aliases) or (
        isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in aliases
    )


def _custom_op_aliases(nodes: list[ast.AST]) -> set[str]:
    aliases = {'custom_op'}
    # Imports can re-export factories across files. Compute one conservative
    # name closure over the complete base tree, retaining every possible alias.
    while True:
        previous = aliases.copy()
        for node in nodes:
            if isinstance(node, ast.ImportFrom):
                aliases.update(item.asname or item.name for item in node.names if item.name in aliases)
        if aliases == previous:
            return aliases


def _record_custom_op_namespace_import(node: ast.AST, torch_names: set[str], library_names: set[str]) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == 'torch':
                torch_names.add(alias.asname or 'torch')
            elif alias.name == 'torch.library' and alias.asname:
                library_names.add(alias.asname)
    elif isinstance(node, ast.ImportFrom) and node.module == 'torch':
        library_names.update(alias.asname or alias.name for alias in node.names if alias.name == 'library')


def _custom_op_namespace_aliases(nodes: list[ast.AST]) -> tuple[set[str], set[str]]:
    torch_names, library_names = {'torch'}, set()
    for node in nodes:
        _record_custom_op_namespace_import(node, torch_names, library_names)
    while True:
        previous = torch_names.copy(), library_names.copy()
        for node in nodes:
            if isinstance(node, ast.ImportFrom):
                for aliases in (torch_names, library_names):
                    aliases.update(item.asname or item.name for item in node.names if item.name in aliases)
        if (torch_names, library_names) == previous:
            return torch_names, library_names


def _is_namespace_presence_check(node: ast.AST, parent: ast.AST | None) -> bool:
    return (
        isinstance(parent, ast.Call)
        and isinstance(parent.func, ast.Name)
        and parent.func.id == 'hasattr'
        and len(parent.args) == 2
        and parent.args[0] is node
        and isinstance(parent.args[1], ast.Constant)
        and isinstance(parent.args[1].value, str)
        and not parent.keywords
    )


def _check_custom_op_namespace_import(node: ast.AST) -> None:
    if (
        isinstance(node, ast.ImportFrom)
        and node.module == 'torch.library'
        and any(alias.name not in {'custom_op', 'register_fake'} for alias in node.names)
    ):
        raise ValueError('cannot inspect base torch.library registration API')
    imported_names = []
    if isinstance(node, ast.Import):
        imported_names = [alias.name for alias in node.names]
    elif isinstance(node, ast.ImportFrom):
        imported_names = [f'{node.module}.{alias.name}' for alias in node.names]
    if any(name == 'torch._library' or name.startswith('torch._library.') for name in imported_names):
        raise ValueError('cannot inspect base private torch registration API')


def _check_custom_op_namespace_use(
    node: ast.AST, parent: ast.AST | None, torch_names: set[str], library_names: set[str], builtin_getattr: bool
) -> None:
    # Module attributes can re-export these namespaces too (factory.torch).
    # Use the same conservative alias matching as for exported factories.
    is_torch = _is_custom_op_factory(node, torch_names)
    is_library = _is_custom_op_factory(node, library_names) or (
        isinstance(node, ast.Attribute) and node.attr == 'library' and _is_custom_op_factory(node.value, torch_names)
    )
    # Capability checks return a bool, so they cannot pass a factory to an
    # untracked caller. The existing hardware configuration uses this form.
    is_presence_check = _is_namespace_presence_check(node, parent)
    is_dtype_lookup = (
        builtin_getattr and isinstance(parent, ast.Call) and _torch_dtype_lookup(parent) and parent.args[0] is node
    )
    is_direct_attribute = (
        isinstance(parent, ast.Attribute)
        and parent.value is node
        and parent.attr not in {'__dict__', '__getattr__', '__getattribute__', '_library'}
    )
    if is_torch and not any((is_presence_check, is_dtype_lookup, is_direct_attribute)):
        raise ValueError('base torch namespace escapes static registration analysis')
    if is_library and not (
        isinstance(parent, ast.Attribute) and parent.value is node and parent.attr in {'custom_op', 'register_fake'}
    ):
        raise ValueError('base torch.library namespace escapes static registration analysis')
    _check_custom_op_namespace_import(node)


def _negative_fallthrough_id(stmt: ast.stmt) -> str | None:
    """Recognize only the literal, standalone torch.library registration."""
    if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
        return None
    call = stmt.value
    if call.keywords or len(call.args) != 3:
        return None
    direct = {'torch': 'torch'}
    if _resolve_dotted_external(call.func, direct) != 'torch.library.impl':
        return None
    op_id = _extract_custom_op_name(call)
    if op_id is None or not re.fullmatch(r'cann_ops_tilelang::[A-Za-z_][A-Za-z0-9_]*', op_id):
        return None
    _, key, kernel = call.args
    if not isinstance(key, ast.Constant) or key.value != 'Negative':
        return None
    if _resolve_dotted_external(kernel, direct) != 'torch.library.fallthrough_kernel':
        return None
    return op_id


def _local_negative_fallthroughs(tree: ast.Module) -> dict[ast.Expr, str]:
    """Match one registration per local op, after its direct declaration."""
    declared: set[str] = set()
    registrations = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            declared.update(_function_custom_op_ids(stmt, {'torch': 'torch'}))
        elif isinstance(stmt, ast.Expr):
            name = _negative_fallthrough_id(stmt)
            if name is not None and name in declared:
                declared.remove(name)
                registrations[stmt] = name
    return registrations


def _registered_op_names(
    tree: ast.Module,
    aliases: set[str] | None = None,
    namespace_aliases: tuple[set[str], set[str]] | None = None,
) -> set[str]:
    nodes = list(ast.walk(tree))
    parents = {child: node for node in nodes for child in ast.iter_child_nodes(node)}
    aliases = aliases if aliases is not None else _custom_op_aliases(nodes)
    torch_names, library_names = namespace_aliases or _custom_op_namespace_aliases(nodes)
    builtin_getattr = not _shadows_builtin(nodes, 'getattr')
    # After merge, exempt only the two exact library reads from escape
    # detection. Still scan every factory and reserve its ID in the base.
    fallthrough_reads = set()
    for stmt in _local_negative_fallthroughs(tree):
        fallthrough_reads.update((stmt.value.func.value, stmt.value.args[2].value))
    names = set()
    for node in nodes:
        parent = parents.get(node)
        if node not in fallthrough_reads:
            _check_custom_op_namespace_use(node, parent, torch_names, library_names, builtin_getattr)
        if not _is_custom_op_factory(node, aliases):
            continue
        if isinstance(parent, ast.Call) and parent.func is node:
            op_id = _extract_custom_op_name(parent)
            if op_id is None:
                raise ValueError('cannot resolve base custom_op registration name')
            names.add(op_id)
        else:
            raise ValueError('base custom_op factory escapes static registration analysis')
    return names


def _has_import_hook(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == '__getattr__':
                return True
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == '__getattr__' for target in targets):
                return True
        elif isinstance(node, (ast.Import, ast.ImportFrom)) and any(
            (alias.asname or alias.name) == '__getattr__' for alias in node.names
        ):
            return True
    return False


def _top_level_def_names(tree: ast.Module) -> set[str]:
    return {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


@dataclass
class _BodyContext:
    postponed: bool
    ext: dict[str, str]
    internal: set[str]
    shadowed: set[str]
    local_custom_ops: set[str]
    local_op_ids: set[str]
    local_classes: set[str]
    record_types: set[str] = field(default_factory=set)

    def fork(self) -> _BodyContext:
        return _BodyContext(
            self.postponed,
            self.ext.copy(),
            self.internal.copy(),
            self.shadowed.copy(),
            self.local_custom_ops.copy(),
            self.local_op_ids.copy(),
            self.local_classes.copy(),
            self.record_types.copy(),
        )

    def bind_local(self, name: str, *, tainted: bool = False) -> None:
        self.ext.pop(name, None)
        self.shadowed.add(name)
        self.local_custom_ops.discard(name)
        self.local_classes.discard(name)
        self.record_types.discard(name)
        if tainted:
            self.internal.add(name)
        else:
            self.internal.discard(name)


def _node_references_internal(node: ast.AST | None, internal: set[str]) -> bool:
    if node is None or not internal:
        return False
    return any(isinstance(sub, ast.Name) and sub.id in internal for sub in ast.walk(node))


def _assignment_targets(node: ast.AST) -> list[ast.Name] | None:
    if not isinstance(node, (ast.Assign, ast.AnnAssign)):
        return None
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    for target in targets:
        if not isinstance(target, ast.Name):
            return None
        if not _ordinary_binding(target.id) and target.id != '__all__':
            return None
    return targets


def _inert_assignment_annotation(node: ast.Assign | ast.AnnAssign, ctx: _BodyContext) -> bool:
    if not isinstance(node, ast.AnnAssign) or ctx.postponed:
        return True
    return _inert_value(node.annotation, ctx.ext, ctx.internal, ctx.shadowed)


def _requires_registration_metadata(node: ast.FunctionDef | ast.AsyncFunctionDef, ctx: _BodyContext) -> bool:
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        resolved = _resolve_dotted_external(target, ctx.ext)
        if resolved and resolved.startswith(('torch.', 'tilelang.')):
            return True
        if isinstance(target, ast.Attribute) and target.attr == 'register_fake':
            return True
    return False


def _inert_registration_metadata(node: ast.FunctionDef | ast.AsyncFunctionDef, ctx: _BodyContext) -> bool:
    if not safe_registration_annotations(node, ctx.ext, ctx.shadowed, ctx.record_types):
        return False
    # Schema inference may stringify defaults and invoke object protocols.
    defaults = [*node.args.defaults, *node.args.kw_defaults]
    return all(_inert_value(value, ctx.ext, ctx.internal, ctx.shadowed, allow_internal_ref=False) for value in defaults)


def _function_custom_op_ids(node: ast.FunctionDef | ast.AsyncFunctionDef, ext: dict[str, str]) -> list[str]:
    op_ids = []
    for decorator in node.decorator_list:
        if not isinstance(decorator, ast.Call):
            continue
        resolved = _resolve_dotted_external(decorator.func, ext)
        if resolved == 'torch.library.custom_op' and (name := _extract_custom_op_name(decorator)) is not None:
            op_ids.append(name)
    return op_ids


def _has_postponed_annotations(tree: ast.Module) -> bool:
    return any(
        isinstance(node, ast.ImportFrom)
        and node.module == '__future__'
        and any(alias.name == 'annotations' for alias in node.names)
        for node in tree.body
    )


def _is_future_annotations_import(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.ImportFrom)
        and node.module == '__future__'
        and all(alias.name == 'annotations' for alias in node.names)
    )


class _InitializerSafety:
    """Prove new import-time execution inert; unknown code requires full tests."""

    def __init__(self, root: Path, graph: DependencyGraph, base_ref: str):
        self.root, self.graph, self.base_ref = root, graph, base_ref
        self.base_sources: dict[str, str | None] = {}
        self.base_loaded: set[str] = set()
        self.base_imports: dict[str, set[str]] = {}
        self.base_roots: set[str] = set()
        self.base_paths: set[str] | None = None
        self.base_custom_ops: frozenset[str] | None = None
        self.new_op_declarations: dict[str, ast.Call] = {}
        self.order_independent_cache: dict[str, bool] = {}
        self.active: set[str] = set()
        self.executed: set[str] = set()
        self.allowed_loaded: set[str] = set()
        self.next_import: str | None = None
        self.numeric_constants: dict[str, set[str]] = {}
        self.verified_packages: set[str] = set()
        self.pending_verified_packages: set[str] = set()
        self.path_modules = {path: module for module, path in graph.modules.items()}

    @staticmethod
    def _record_external_import(node: ast.Import | ast.ImportFrom, ctx: _BodyContext) -> bool:
        if isinstance(node, ast.Import):
            # sys is already loaded. Do not allow arbitrary from-sys bindings or submodules.
            if any(a.name != 'sys' and a.name.split('.')[0] not in _SAFE_EXTERNAL_ROOTS for a in node.names):
                return False
            for alias in node.names:
                local = alias.asname or alias.name.split('.')[0]
                ctx.bind_local(local)
                ctx.ext[local] = alias.name if alias.asname else alias.name.split('.')[0]
            return True
        fraction = node.module == 'fractions' and all(alias.name == 'Fraction' for alias in node.names)
        if node.level or not node.module or not (fraction or node.module.split('.')[0] in _SAFE_EXTERNAL_ROOTS):
            return False
        if any(alias.name == '*' for alias in node.names):
            return False
        for alias in node.names:
            local = alias.asname or alias.name
            ctx.bind_local(local)
            ctx.ext[local] = f'{node.module}.{alias.name}'
        return True

    @staticmethod
    def _is_safe_class_decorator(decorator: ast.AST, ctx: _BodyContext) -> bool:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(decorator, ast.Call) and not _safe_decorator_args(decorator, ctx.ext, ctx.internal, ctx.shadowed):
            return False
        return _resolve_dotted_external(target, ctx.ext) in _SAFE_CLASS_DECORATORS

    @staticmethod
    def _is_safe_class_base(base: ast.AST, ctx: _BodyContext) -> bool:
        is_builtin_object = isinstance(base, ast.Name) and base.id == 'object' and base.id not in ctx.shadowed
        if is_builtin_object or (isinstance(base, ast.Name) and base.id in ctx.local_classes):
            return True
        return _resolve_dotted_external(base, ctx.ext) in _SAFE_CLASS_BASES

    def check(self, package: str, old: DeclarativeInit, new: DeclarativeInit) -> str | None:
        if package in self.verified_packages:
            return None
        self.pending_verified_packages.clear()
        try:
            self._load_baseline(package.split('.')[0])
            self.executed.clear()
            # The containing packages are already executing when this initializer
            # is reached. Re-importing them does not execute their bodies again.
            ancestors = {'.'.join(package.split('.')[:length]) for length in range(1, len(package.split('.')) + 1)}
            self.active.update(ancestors)
            try:
                self._check_package(package, old, new, True)
            finally:
                self.active.difference_update(ancestors)
        except ValueError as error:
            return str(error)
        # A nested package may rely on imports completed by its parent. Retain
        # that proof only after the entire containing initialization succeeds.
        self.verified_packages.update(self.pending_verified_packages)
        return None

    def _check_assign_stmt(self, node: ast.AST, ctx: _BodyContext) -> bool:
        targets = _assignment_targets(node)
        if targets is None:
            return False
        if not _inert_assignment_annotation(node, ctx):
            return False
        value = node.value
        module_logger = (
            not self.graph.custom_logging
            and isinstance(value, ast.Call)
            and _resolve_dotted_external(value.func, ctx.ext) == 'logging.getLogger'
            and len(value.args) == 1
            and isinstance(value.args[0], ast.Name)
            and value.args[0].id == '__name__'
            and '__name__' not in ctx.shadowed
            and not value.keywords
        )
        if not module_logger and not _inert_value(value, ctx.ext, ctx.internal, ctx.shadowed):
            return False
        # A bare annotation updates __annotations__, not the value binding.
        # Keep any previous imported object and its protocol restrictions.
        if isinstance(node, ast.AnnAssign) and node.value is None:
            return True
        tainted = _node_references_internal(node.value, ctx.internal)
        for target in targets:
            ctx.bind_local(target.id, tainted=tainted)
        return True

    def _base_source(self, module: str) -> str | None:
        if module in self.base_sources:
            return self.base_sources[module]
        if self.base_paths is None:
            result = _git_run(self.root, 'ls-tree', '-r', '--name-only', self.base_ref)
            if result is None or result.returncode != 0:
                raise ValueError('cannot inspect base source tree for initializer safety')
            self.base_paths = set(result.stdout.splitlines())
        path = self.graph.modules.get(module)
        if path is None or path not in self.base_paths:
            self.base_sources[module] = None
        else:
            result = _git_run(self.root, 'show', f'{self.base_ref}:{path}')
            if result is None or result.returncode != 0:
                raise ValueError(f'{path}: cannot read base source for initializer safety')
            self.base_sources[module] = result.stdout
        return self.base_sources[module]

    def _explicit_modules(self, module: str, node: ast.Import | ast.ImportFrom) -> list[str]:
        if isinstance(node, ast.Import):
            return [alias.name for alias in node.names if _internal(alias.name)]
        package = module if module in self.graph.packages else module.rpartition('.')[0]
        base = _resolve_package_import_base(package, node)
        return [base] if base and _internal(base) else []

    def _load_baseline(self, root_module: str) -> None:
        if root_module in self.base_roots:
            return
        self.base_roots.add(root_module)
        pending = [root_module]
        while pending:
            module = pending.pop()
            if module in self.base_loaded:
                continue
            source = self._base_source(module)
            if source is None:
                continue
            self.base_loaded.add(module)
            self.base_imports[module] = set()
            try:
                tree = ast.parse(source)
            except SyntaxError as error:
                raise ValueError(f'{module}: cannot parse base source for initializer safety') from error
            for node in tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for imported in self._baseline_import_targets(module, node):
                        parts = imported.split('.')
                        targets = {'.'.join(parts[:length]) for length in range(1, len(parts) + 1)}
                        self.base_imports[module].update(targets)
                        pending.extend(sorted(targets))

    def _baseline_import_targets(self, module: str, node: ast.Import | ast.ImportFrom) -> list[str]:
        targets = self._explicit_modules(module, node)
        if not isinstance(node, ast.ImportFrom) or not targets:
            return targets
        base = targets[0]
        if base not in self.graph.packages:
            return targets
        source = self._base_source(base)
        old = _parse_declarative_init(base, ast.parse(source)) if source is not None else DeclarativeInit({}, None)
        if old is None:
            return targets
        for alias in node.names:
            # A package's existing function export takes precedence over a
            # same-name file. Only otherwise can from-package import load it.
            child = f'{base}.{alias.name}'
            # In a package initializer, "from . import child" refers to the
            # child module itself, not a separately defined same-name export.
            exported = old.exports.get(alias.name)
            if exported in (None, Reference(base, (alias.name,))) and self._base_source(child) is not None:
                targets.append(child)
        return targets

    def _check_shadow(self, module: str) -> None:
        parent, _, child = module.rpartition('.')
        if not parent:
            return
        source = self._base_source(parent)
        if source is None:
            return
        try:
            old = _parse_declarative_init(parent, ast.parse(source))
        except SyntaxError as error:
            raise ValueError(f'{parent}: cannot parse base package bindings') from error
        if old is None:
            raise ValueError(f'{parent}: cannot prove existing package bindings unchanged')
        if child in old.exports:
            raise ValueError(f'{module}: importing submodule may overwrite existing package export {parent}.{child}')

    def _check_reference(self, reference: Reference, trust_loaded: bool) -> None:
        self._check_module(reference.module, trust_loaded)
        dependencies, _, namespace = self.graph.resolve_reference(reference)
        if namespace:
            raise ValueError(f'{reference.module}: cannot prove package namespace import inert')
        for path in sorted(dependencies):
            self._check_module(self.path_modules[path], trust_loaded)

    def _check_package(self, module: str, old: DeclarativeInit, new: DeclarativeInit, trust_loaded: bool) -> None:
        result = _validate_additive_init(self.graph.modules[module], old, new)
        if isinstance(result, str):
            raise ValueError(result)
        previous = self.allowed_loaded
        self.allowed_loaded = self._baseline_scope(module)
        try:
            self._check_package_imports(old, new, trust_loaded)
        finally:
            self.allowed_loaded = previous
        self.pending_verified_packages.add(module)

    def _baseline_scope(self, module: str) -> set[str]:
        loaded: set[str] = set()
        pending = [module]
        while pending:
            target = pending.pop()
            if target in loaded or target not in self.base_loaded:
                continue
            if target in self.active and target != module:
                continue
            loaded.add(target)
            pending.extend(self.base_imports.get(target, ()))
        return loaded

    def _check_package_imports(self, old: DeclarativeInit, new: DeclarativeInit, trust_loaded: bool) -> None:
        position = 0
        for entry in new.execution_order:
            is_old = position < len(old.execution_order) and entry == old.execution_order[position]
            if is_old:
                position += 1
            if isinstance(entry, str):
                continue
            next_old = old.execution_order[position] if position < len(old.execution_order) else None
            same_next_module = isinstance(next_old, tuple) and self._same_initialization_target(entry[1], next_old[1])
            # An inserted import can initialize a future old dependency early.
            # Trust cached execution for old entries, entries after all old
            # imports, or a new alias in the very next old import's own module.
            can_trust = trust_loaded and (is_old or position == len(old.execution_order) or same_next_module)
            previous = self.next_import
            self.next_import = (
                next_old[1].module if trust_loaded and not can_trust and isinstance(next_old, tuple) else None
            )
            try:
                self._check_reference(entry[1], can_trust)
            finally:
                self.next_import = previous

    def _same_initialization_target(self, added: Reference, existing: Reference) -> bool:
        if added.module != existing.module:
            return False
        if added == existing:
            return True
        if added.module in self.active:
            return False
        if added.module not in self.graph.packages:
            return True
        # Importing a package runs its explicit re-exports, but a from-import
        # can separately load an implicit child that its initializer never used.
        exports = self.graph.exports.get(added.module, {})
        return all(reference.names and reference.names[0] in exports for reference in (added, existing))

    def _unchanged_dependencies(self, module: str) -> bool:
        pending = [self.graph.modules[module]]
        visited: set[str] = set()
        while pending:
            path = pending.pop()
            dependency = self.path_modules[path]
            if path in visited or dependency in self.active:
                continue
            visited.add(path)
            if self._base_source(dependency) != (self.root / path).read_text(encoding='utf-8-sig'):
                return False
            # Function-local imports may execute through an unchanged caller's
            # top-level initialization. Use the full static dependency graph
            # here, rather than the lower bound of definitely eager imports.
            pending.extend(self.graph.edges.get(path, ()))
        return True

    def _base_custom_ops(self) -> frozenset[str]:
        if self.base_custom_ops is not None:
            return self.base_custom_ops
        result = _git_run(self.root, 'ls-tree', '-r', '--name-only', self.base_ref, '--', 'src/cann_ops_tilelang')
        if result is None or result.returncode != 0:
            raise ValueError('cannot inspect base custom_op registrations')
        trees = []
        for path in result.stdout.splitlines():
            if not path.endswith('.py'):
                continue
            if path in self.path_modules:
                source = self._base_source(self.path_modules[path])
            else:
                previous = _git_run(self.root, 'show', f'{self.base_ref}:{path}')
                source = previous.stdout if previous and previous.returncode == 0 else None
            if source is None:
                raise ValueError(f'{path}: cannot read base custom_op registrations')
            try:
                tree = ast.parse(source, filename=path)
            except SyntaxError as error:
                raise ValueError(f'{path}: cannot parse base custom_op registrations') from error
            trees.append(tree)
        nodes = [node for tree in trees for node in ast.walk(tree)]
        aliases = _custom_op_aliases(nodes)
        namespace_aliases = _custom_op_namespace_aliases(nodes)
        names = set()
        for tree in trees:
            names.update(_registered_op_names(tree, aliases, namespace_aliases))
        self.base_custom_ops = frozenset(names)
        return self.base_custom_ops

    def _check_order_independent_imports(self, module: str, tree: ast.Module) -> bool:
        for node in tree.body:
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for _, reference in self.graph.import_bindings(module, node):
                if not reference.names:
                    continue
                try:
                    deps, _, is_ns = self.graph.resolve_reference(reference)
                except ValueError:
                    return False
                if is_ns or len(deps) != 1:
                    return False
                target_mod = self.path_modules[next(iter(deps))]
                if reference.names[-1] not in _top_level_def_names(self.graph.trees[target_mod]):
                    return False
        return True

    def _is_order_independent_leaf(self, module: str) -> bool:
        if module in self.order_independent_cache:
            return self.order_independent_cache[module]
        tree = self.graph.trees[module]
        if not self._check_order_independent_imports(module, tree):
            self.order_independent_cache[module] = False
            return False
        # Reading mutable configuration may be side-effect free but still depend
        # on initialization order. Only already executed imports may reuse it.
        ctx = _BodyContext(_has_postponed_annotations(tree), {}, set(), set(), set(), set(), set())
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if not self._record_leaf_import(module, node, ctx):
                    self.order_independent_cache[module] = False
                    return False
            elif not self._check_statement(node, ctx) or (
                not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and _node_references_internal(node, ctx.internal)
            ):
                self.order_independent_cache[module] = False
                return False
        self.order_independent_cache[module] = True
        return True

    def _record_leaf_import(self, module: str, node: ast.Import | ast.ImportFrom, ctx: _BodyContext) -> bool:
        if _is_future_annotations_import(node):
            return True
        if any(not _ordinary_binding(alias.asname or alias.name) for alias in node.names):
            return False
        imported = self._explicit_modules(module, node)
        if not imported:
            return self._record_external_import(node, ctx)
        if isinstance(node, ast.Import) and any(not _internal(alias.name) for alias in node.names):
            return False
        for local, _ in self.graph.import_bindings(module, node):
            ctx.bind_local(local, tainted=True)
        return True

    def _is_order_independent(self, module: str) -> bool:
        pending = [module]
        visited: set[str] = set()
        while pending:
            current = pending.pop()
            if current in visited or current in self.graph.packages:
                continue
            visited.add(current)
            if current not in self.allowed_loaded or not self._unchanged_dependencies(current):
                return False
            if not self._is_order_independent_leaf(current):
                return False
            pending.extend(self.base_imports.get(current, ()))
        return True

    def _passive_prefix(self, module: str, target: str | None, seen: set[str]) -> bool:
        """Walk unchanged eager imports up to target. Check crossed siblings in full."""
        if module in seen or module in self.graph.packages or module not in self.allowed_loaded:
            return False
        if module.rpartition('.')[0] not in self.active or not self._unchanged_dependencies(module):
            return False
        tree = self.graph.trees[module]
        if _has_import_hook(tree) or not _single_bindings(tree):
            return False
        ctx = _BodyContext(_has_postponed_annotations(tree), {}, set(), set(), set(), set(), set())
        integers, reducers = set(), set()
        for node in tree.body:
            if _is_docstring_node(node):
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if not self._record_leaf_import(module, node, ctx):
                    return False
                for dep in self._explicit_modules(module, node):
                    if dep in self.graph.packages:
                        return False
                    if dep == target:
                        return True
                    if dep not in self.executed and not self._passive_prefix(dep, None, seen | {module}):
                        return False
                continue
            if target is not None:
                return False
            match node:
                case ast.Assign(targets=[ast.Name(name)], value=value) if _ordinary_binding(name):
                    if isinstance(value, ast.Constant) and type(value.value) is int:
                        integers.add(name)
                    if _integer_reduction(value, integers, ctx.shadowed) or _integer_reducer_call(
                        value, reducers, ctx.shadowed
                    ):
                        ctx.bind_local(name)
                        continue
                case ast.FunctionDef(args=args, body=[ast.Return(expr)], decorator_list=[]) if args.vararg:
                    only_varargs = not any((args.args, args.posonlyargs, args.kwonlyargs, args.kwarg))
                    if only_varargs and _integer_reduction(expr, {args.vararg.arg}, ctx.shadowed | {args.vararg.arg}):
                        reducers.add(node.name)
            if not self._check_statement(node, ctx):
                return False
        return target is None

    def _can_advance_snapshot(self, module: str) -> bool:
        # Only an unchanged leaf that the very next old module imports before
        # any stateful code. Never mark getenv as generally order independent.
        if not self.next_import or module.rpartition('.')[0] not in self.active or module in self.graph.packages:
            return False
        tree = self.graph.trees[module]
        if not _single_bindings(tree):
            return False
        ctx = _BodyContext(_has_postponed_annotations(tree), {}, set(), set(), set(), set(), set())
        strings, dictionaries = set(), set()
        has_snapshot = False

        def environment_read(value: ast.AST) -> bool:
            match value:
                case ast.Call(func=func, args=[ast.Name(key)], keywords=[]):
                    return key in strings and _resolve_dotted_external(func, ctx.ext) == 'os.getenv'
            return False

        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if self._explicit_modules(module, node) or not self._record_leaf_import(module, node, ctx):
                    return False
                continue
            match node:
                case ast.Assign(targets=[ast.Name(name)], value=value) if _ordinary_binding(name):
                    match value:
                        case ast.Constant(str()):
                            strings.add(name)
                        case ast.Dict():
                            dictionaries.add(name)
                        case ast.Call(func=ast.Attribute(ast.Name(src), 'copy'), args=[], keywords=[]) if (
                            src in dictionaries
                        ):
                            dictionaries.add(name)
                            ctx.bind_local(name)
                            continue
                    parts = value.elts if isinstance(value, ast.Tuple) else [value]
                    if any(environment_read(p) for p in parts) and all(
                        isinstance(p, ast.Name) or environment_read(p) for p in parts
                    ):
                        has_snapshot = True
                        ctx.bind_local(name)
                        continue
            if not self._check_statement(node, ctx):
                return False
        return has_snapshot and self._passive_prefix(self.next_import, module, set())

    def _check_namespace_package(self, module: str, trust_loaded: bool) -> None:
        if module not in self.graph.packages:
            raise ValueError(f'{module}: cannot inspect imported module initialization')
        parent = module.rpartition('.')[0]
        if parent:
            self._check_module(parent, trust_loaded)
        # Namespace packages have no body, but loading one still binds
        # parent.child and can overwrite a public operator of that name.
        self._check_shadow(module)
        self.executed.add(module)

    def _check_module_body(self, module: str, path: str, source: str | None, trust_loaded: bool) -> None:
        tree = self.graph.trees[module]
        if module in self.graph.packages:
            new = _parse_declarative_init(module, tree)
            old = (
                _parse_declarative_init(module, ast.parse(source)) if source is not None else DeclarativeInit({}, None)
            )
            if old is None or new is None:
                raise ValueError(f'{path}: cannot prove package initialization inert')
            self._check_package(module, old, new, trust_loaded)
        else:
            self._check_body(module, tree, trust_loaded)

    def _can_reuse_initialization(self, module: str, trust_loaded: bool) -> bool:
        return trust_loaded or self._is_order_independent(module) or self._can_advance_snapshot(module)

    def _check_module(self, module: str, trust_loaded: bool) -> None:
        if module in self.active or module in self.executed:
            return
        path = self.graph.modules.get(module)
        if path is None:
            self._check_namespace_package(module, trust_loaded)
            return
        source = self._base_source(module)
        current = (self.root / path).read_text(encoding='utf-8-sig')
        if _has_import_hook(self.graph.trees[module]):
            raise ValueError(f'{path}: module attribute hooks may execute during from-import')
        unchanged_in_scope = (
            module in self.allowed_loaded and source == current and self._unchanged_dependencies(module)
        )
        if unchanged_in_scope and self._can_reuse_initialization(module, trust_loaded):
            self.executed.add(module)
            for imported in sorted(self.base_imports.get(module, ())):
                self._check_module(imported, True)
            return
        if source is not None and (not trust_loaded or module not in self.allowed_loaded):
            raise ValueError(f'{path}: import may initialize an existing module before its previous execution point')
        parent = module.rpartition('.')[0]
        if parent:
            self._check_module(parent, trust_loaded)
        self._check_shadow(module)
        self.active.add(module)
        try:
            self._check_module_body(module, path, source, trust_loaded)
        finally:
            self.active.remove(module)
        self.executed.add(module)

    def _check_body(self, module: str, tree: ast.Module, trust_loaded: bool) -> None:
        ctx = _BodyContext(_has_postponed_annotations(tree), {}, set(), set(), set(), set(), set())
        fallthroughs = _local_negative_fallthroughs(tree)
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self._check_import(module, node, trust_loaded, ctx)
            elif node in fallthroughs:
                # local_op_ids contains only earlier custom_ops checked against the base.
                if ctx.ext.get('torch') != 'torch' or fallthroughs[node] not in ctx.local_op_ids:
                    raise ValueError(f'{self.graph.modules[module]}:{node.lineno}: unverified Negative registration')
            elif not self._check_statement(node, ctx):
                raise ValueError(
                    f'{self.graph.modules[module]}:{node.lineno}: cannot prove import-time execution inert'
                )
        # Only propagate numbers from a fully checked new module. A name
        # imported from the existing tree may have been rebound at runtime.
        if self._base_source(module) is None and _single_bindings(tree):
            constants: set[str] = set()
            for stmt in tree.body:
                if isinstance(stmt, ast.Assign) and _numeric_expression(stmt.value, constants):
                    constants.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
            self.numeric_constants[module] = constants

    def _check_import(
        self, module: str, node: ast.Import | ast.ImportFrom, trust_loaded: bool, ctx: _BodyContext
    ) -> None:
        if _is_future_annotations_import(node):
            return
        if any(not _ordinary_binding(alias.asname or alias.name) for alias in node.names):
            raise ValueError(f'{module}:{node.lineno}: import changes module metadata')
        imported = self._explicit_modules(module, node)
        if not imported:
            if not self._record_external_import(node, ctx):
                raise ValueError(f'{module}:{node.lineno}: cannot prove external import initialization inert')
            return
        if isinstance(node, ast.Import) and any(not _internal(alias.name) for alias in node.names):
            raise ValueError(f'{module}:{node.lineno}: cannot prove external import initialization inert')
        for target in imported:
            self._check_module(target, trust_loaded)
        for local, reference in self.graph.import_bindings(module, node):
            numeric = False
            if isinstance(node, ast.ImportFrom):
                self._check_reference(reference, trust_loaded)
                numeric = len(reference.names) == 1 and reference.names[0] in self.numeric_constants.get(
                    reference.module, ()
                )
            ctx.bind_local(local, tainted=not numeric)

    def _check_custom_op_decorator(self, decorator: ast.AST, resolved: str | None, ctx: _BodyContext) -> bool:
        if resolved == 'torch.library.custom_op' and isinstance(decorator, ast.Call):
            op_id = _extract_custom_op_name(decorator)
            if op_id is None or not re.fullmatch(r'cann_ops_tilelang::[A-Za-z_][A-Za-z0-9_]*', op_id):
                return False
            if op_id in self._base_custom_ops():
                return False
            # Multiple exports may revisit one declaration, but two distinct
            # declarations must never claim the same dispatcher entry.
            return self.new_op_declarations.setdefault(op_id, decorator) is decorator
        if resolved == 'torch.library.register_fake' and isinstance(decorator, ast.Call):
            op_id = _extract_custom_op_name(decorator)
            return op_id is not None and op_id in ctx.local_op_ids
        return False

    def _check_function_decorator(self, decorator: ast.AST, ctx: _BodyContext) -> bool:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(decorator, ast.Call) and not _safe_decorator_args(decorator, ctx.ext, ctx.internal, ctx.shadowed):
            return False
        resolved = _resolve_dotted_external(target, ctx.ext)
        if resolved in _SAFE_FUNCTION_DECORATORS:
            return True
        if self._check_custom_op_decorator(decorator, resolved, ctx):
            return True
        if isinstance(target, ast.Attribute) and target.attr == 'register_fake' and isinstance(target.value, ast.Name):
            return target.value.id in ctx.local_custom_ops
        return False

    def _check_class_body_stmt(self, stmt: ast.AST, ctx: _BodyContext, *, plain_class: bool) -> bool:
        if _is_docstring_node(stmt) or isinstance(stmt, ast.Pass):
            return True
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Stacking classmethod/property creates a descriptor whose getter
            # can run while dataclass/Enum inspect class attributes.
            decs_ok = len(stmt.decorator_list) <= 1 and all(
                isinstance(dec, ast.Name) and dec.id in _SAFE_METHOD_DECORATORS and dec.id not in ctx.shadowed
                for dec in stmt.decorator_list
            )
            # An ordinary class does not instantiate itself at definition
            # time. Enum members and metaclasses can invoke constructors.
            constructor = plain_class and stmt.name == '__init__' and not stmt.decorator_list
            if not decs_ok or not _inert_definition(
                stmt, ctx.postponed, ctx.ext, ctx.internal, ctx.shadowed, allow_dunder=constructor
            ):
                return False
            ctx.bind_local(stmt.name)
            return True
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and not _inert_value(
            stmt.value, ctx.ext, ctx.internal, ctx.shadowed, allow_internal_ref=False
        ):
            return False
        return self._check_assign_stmt(stmt, ctx)

    def _check_class_def(self, node: ast.ClassDef, ctx: _BodyContext) -> bool:
        if not _ordinary_binding(node.name) or node.keywords or getattr(node, 'type_params', ()):
            return False
        if not all(self._is_safe_class_decorator(dec, ctx) for dec in node.decorator_list):
            return False
        if not all(self._is_safe_class_base(base, ctx) for base in node.bases):
            return False
        class_ctx = ctx.fork()
        plain = not node.bases and not node.decorator_list
        if not all(self._check_class_body_stmt(stmt, class_ctx, plain_class=plain) for stmt in node.body):
            return False
        named_tuple = (
            len(node.bases) == 1
            and _resolve_dotted_external(node.bases[0], ctx.ext) == 'typing.NamedTuple'
            and not node.decorator_list
        )
        dataclass_record = (
            not node.bases
            and len(node.decorator_list) == 1
            and isinstance(node.decorator_list[0], ast.Call)
            and _resolve_dotted_external(node.decorator_list[0].func, ctx.ext) == 'dataclasses.dataclass'
        )
        plain_record = (named_tuple or dataclass_record) and all(
            _is_docstring_node(s)
            or isinstance(s, ast.AnnAssign)
            and safe_type_expression(s.annotation, ctx.ext, ctx.shadowed)
            for s in node.body
        )
        ctx.bind_local(node.name)
        ctx.local_classes.add(node.name)
        if plain_record:
            ctx.record_types.add(node.name)
        return True

    def _check_statement(self, node: ast.AST, ctx: _BodyContext) -> bool:
        if _is_docstring_node(node) or isinstance(node, ast.Pass):
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return self._check_function_def(node, ctx)
        if isinstance(node, ast.ClassDef):
            return self._check_class_def(node, ctx)
        return self._check_assign_stmt(node, ctx)

    def _check_function_def(self, node: ast.FunctionDef | ast.AsyncFunctionDef, ctx: _BodyContext) -> bool:
        if not _inert_definition(node, ctx.postponed, ctx.ext, ctx.internal, ctx.shadowed):
            return False
        # Defaults and decorator expressions use the previous binding;
        # Python binds the decorated function only after evaluating them.
        if not all(self._check_function_decorator(dec, ctx) for dec in node.decorator_list):
            return False
        if _requires_registration_metadata(node, ctx) and not _inert_registration_metadata(node, ctx):
            return False
        new_ops = _function_custom_op_ids(node, ctx.ext)
        ctx.bind_local(node.name)
        if new_ops:
            ctx.local_custom_ops.add(node.name)
            ctx.local_op_ids.update(new_ops)
        return True


def _init_export_tests_or_full_reason(
    root: Path,
    graph: DependencyGraph,
    path: str,
    base_ref: str,
    name: str,
    reference: Reference,
    is_new_export: bool,
) -> tuple[set[str], list[str]] | str:
    if is_new_export:
        child_base = (PurePosixPath(path).parent / name).as_posix()
        existing = (
            _git_object_exists(root, base_ref, f'{child_base}.py'),
            _git_object_exists(root, base_ref, child_base),
        )
        if None in existing:
            return f'{path}: cannot inspect base submodule {name}'
        if any(existing):
            return f'{path}: new export {name} shadows existing submodule'
    try:
        dependencies, _, is_namespace = graph.resolve_reference(reference)
    except ValueError as error:
        return f'{path}: {error}'
    if is_namespace or not dependencies:
        return f'{path}: new export {name} re-exports a package namespace'
    affected: set[str] = set()
    reasons: list[str] = []
    for dependency in sorted(dependencies):
        result = _affected_tests_or_full_reason(graph, dependency)
        if isinstance(result, str):
            return result
        affected.update(result)
        reasons.append(f'{path} ({name}) -> {", ".join(sorted(result))}')
    return affected, reasons


def _init_affected_tests_or_full_reason(
    root: Path, graph: DependencyGraph, path: str, base_ref: str | None, safety: _InitializerSafety | None = None
) -> tuple[set[str], list[str]] | str:
    if not base_ref or not _git_commit_exists(root, base_ref):
        return f'{path}: package initializer changed'
    module = _module_name(path)
    new_init = _parse_declarative_init(module, graph.trees[module])
    if new_init is None:
        return f'{path}: non-declarative package initializer change'
    old_init = _read_base_declarative_init(root, base_ref, path, module)
    if isinstance(old_init, str):
        return old_init
    names_to_check = _validate_additive_init(path, old_init, new_init)
    if isinstance(names_to_check, str):
        return names_to_check
    safety = safety or _InitializerSafety(root, graph, base_ref)
    unsafe = safety.check(module, old_init, new_init)
    if unsafe:
        return f'{path}: {unsafe}'
    affected: set[str] = set()
    reasons: list[str] = []
    if old_init.exported_all != new_init.exported_all:
        for reader in sorted(graph.export_list_readers[path]):
            result = _affected_tests_or_full_reason(graph, reader)
            if isinstance(result, str):
                return result
            affected.update(result)
            reasons.append(f'{path} (__all__) -> {", ".join(sorted(result))}')
    for name in names_to_check:
        result = _init_export_tests_or_full_reason(
            root, graph, path, base_ref, name, new_init.exports[name], name not in old_init.exports
        )
        if isinstance(result, str):
            return result
        affected.update(result[0])
        reasons.extend(result[1])
    return affected, reasons


def _valid_mem_shard(root: Path, path: str, owner: str, base_ref: str | None) -> bool:
    # The plugin merges records by node ID across all shards. Check removed
    # records too before attributing a change to the file named by the shard.
    contents = []
    if base_ref:
        existed = _git_object_exists(root, base_ref, path)
        if existed is None:
            return False
        if existed:
            old = _git_run(root, 'show', f'{base_ref}:{path}')
            if old is None or old.returncode:
                return False
            contents.append(old.stdout)
    try:
        if (root / path).is_file():
            contents.append((root / path).read_text(encoding='utf-8-sig'))
        for source in contents:
            data = json.loads(source)
            if not isinstance(data, dict) or any(
                key.removeprefix('tests/').partition('::')[0] != owner.removeprefix('tests/') for key in data
            ):
                return False
    except (OSError, ValueError):
        return False
    return bool(contents)


def _classify_changed_paths(
    root: Path, paths: list[str], full_patterns: list[str], base_ref: str | None
) -> tuple[list[str], list[str]] | str:
    code, init_files = [], []
    for path in paths:
        for pattern in full_patterns:
            if fnmatchcase(path, pattern):
                return f'{path}: full-test rule {pattern}'
    for path in paths:
        # Keep CI-only adjustments available without forcing operator tests.
        # Explicit full-test rules above still take precedence.
        if _document(path) or path == 'OAT.xml' or path.startswith('.gitcode/'):
            continue
        shard = PurePosixPath(path)
        if path.startswith('tests/') and (shard.parent.name, shard.suffix) in {
            ('npu_mem_profiles', '.json'),
            ('benchmark', '.jsonl'),
        }:
            owner = (shard.parent.parent / shard.with_suffix('.py').name).as_posix()
            if _test_file(owner) and (root / owner).is_file():
                if shard.parent.name == 'npu_mem_profiles' and not _valid_mem_shard(root, path, owner, base_ref):
                    return f'{path}: cannot verify NPU memory profile ownership'
                code.append(owner)
                continue
        if not path.endswith('.py') or not path.startswith(('src/cann_ops_tilelang/', 'tests/')):
            return f'{path}: unclassified non-document change'
        if not (root / path).is_file():
            return f'{path}: deleted or unavailable Python file'
        if PurePosixPath(path).name == '__init__.py':
            init_files.append(path)
        else:
            code.append(path)
    return sorted(set(code)), init_files


def _collect_incremental_targets(
    root: Path,
    graph: DependencyGraph,
    code: list[str],
    init_files: list[str],
    base_ref: str | None,
) -> tuple[set[str], list[str]] | str:
    targets, reasons = set(), []
    for path in code:
        result = _affected_tests_or_full_reason(graph, path)
        if isinstance(result, str):
            return result
        targets.update(result)
        reasons.append(f'{path} -> {", ".join(sorted(result))}')
    safety = _InitializerSafety(root, graph, base_ref) if base_ref else None
    for path in sorted(init_files, key=lambda value: (len(PurePosixPath(value).parts), value)):
        result = _init_affected_tests_or_full_reason(root, graph, path, base_ref, safety)
        if isinstance(result, str):
            return result
        targets.update(result[0])
        reasons.extend(result[1])
    for uncertain_path, messages in sorted(graph.uncertain_files.items()):
        result = _affected_tests_or_full_reason(
            graph,
            uncertain_path,
            full_reason='dependency analysis is uncertain: ' + messages[0],
        )
        if isinstance(result, str):
            return result
        targets.update(result)
        reasons.append(f'uncertain consumer ({messages[0]}) -> {", ".join(sorted(result))}')
    return targets, reasons


def select_tests(
    root: Path, changed_paths: list[str], full_patterns: list[str], base_ref: str | None = None
) -> Selection:
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f'repository root does not exist: {root}')
    if not changed_paths:
        raise ValueError('changed-file list is empty')
    paths = sorted({_normalize(path) for path in changed_paths})

    def full(reason: str) -> Selection:
        return Selection('full', ('tests',), (reason,))

    classified = _classify_changed_paths(root, paths, full_patterns, base_ref)
    if isinstance(classified, str):
        return full(classified)
    code, init_files = classified
    if not code and not init_files:
        return Selection('skip', (), ('only documentation or CI files changed',))

    graph = DependencyGraph(root)
    if graph.global_problems:
        return full('dependency analysis is uncertain: ' + graph.global_problems[0])
    collected = _collect_incremental_targets(root, graph, code, init_files, base_ref)
    if isinstance(collected, str):
        return full(collected)
    targets, reasons = collected
    if not targets:
        return full(f'{init_files[0]}: no affected tests could be established')
    return Selection('incremental', tuple(sorted(targets)), tuple(reasons))


def _select_git_diff(root: Path, patterns: list[str], base_ref: str | None) -> Selection:
    diff = None
    if base_ref and _git_commit_exists(root, base_ref):
        diff = _git_run(root, 'diff', '--name-only', '--no-renames', '-z', base_ref, 'HEAD', '--')
    if diff is None or diff.returncode:
        return Selection('full', ('tests',), ('cannot verify PR changed paths against a Git base',))
    if not diff.stdout:
        return Selection('skip', (), ('empty Git diff against PR base',))
    paths = diff.stdout.removesuffix('\0').split('\0')
    if any(p != p.strip() or any(c in p for c in '\r\n\\:') for p in paths):
        return Selection('full', ('tests',), ('PR contains a non-standard file name',))
    return select_tests(root, paths, patterns, base_ref)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stderr)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--changed-files', type=Path, help='Local manifest. CI compares the checked-out merge.')
    parser.add_argument('--full-test-triggers', type=Path, required=True)
    parser.add_argument('--base-ref', default=None)
    arguments = parser.parse_args()
    try:
        patterns = [
            line.strip()
            for line in arguments.full_test_triggers.read_text(encoding='utf-8-sig').splitlines()
            if line.strip() and not line.lstrip().startswith('#')
        ]
        if not patterns or any(len(pattern.split()) != 1 for pattern in patterns):
            raise ValueError('full-test trigger config must contain one nonempty pattern per rule')
        if arguments.changed_files is not None:
            changed = arguments.changed_files.read_text(encoding='utf-8-sig').splitlines()
            result = select_tests(arguments.root, [p for p in changed if p.strip()], patterns, arguments.base_ref)
        else:
            result = _select_git_diff(arguments.root, patterns, arguments.base_ref)
    except (OSError, ValueError) as error:
        LOGGER.error('test selection failed: %s', error)
        return 2
    for reason in result.reasons:
        LOGGER.info('%s', reason)
    # stdout is the machine-readable protocol consumed by ut.sh.
    sys.stdout.write('\n'.join((result.mode, *result.targets)) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
