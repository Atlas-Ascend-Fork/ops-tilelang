# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT

"""Validate annotations that registration decorators may evaluate at import time."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Set

_BUILTIN_TYPES = frozenset({'bool', 'bytes', 'complex', 'float', 'int', 'object', 'str'})
_BUILTIN_GENERICS = frozenset({'dict', 'frozenset', 'list', 'set', 'tuple', 'type'})
_TYPING_GENERICS = frozenset(
    {
        'AbstractSet',
        'Callable',
        'Collection',
        'Container',
        'Dict',
        'FrozenSet',
        'Iterable',
        'Iterator',
        'List',
        'Mapping',
        'MutableMapping',
        'MutableSequence',
        'MutableSet',
        'Optional',
        'Sequence',
        'Set',
        'Tuple',
        'Type',
        'Union',
    }
)
_ABC_GENERICS = frozenset(
    {
        'Callable',
        'Collection',
        'Container',
        'Iterable',
        'Iterator',
        'Mapping',
        'MutableMapping',
        'MutableSequence',
        'MutableSet',
        'Sequence',
        'Set',
    }
)
_EXTERNAL_GENERICS = frozenset(
    {f'typing.{name}' for name in _TYPING_GENERICS} | {f'collections.abc.{name}' for name in _ABC_GENERICS}
)
_EXTERNAL_TYPES = _EXTERNAL_GENERICS | frozenset(
    {
        'typing.Any',
        'typing.NoReturn',
        'typing.Never',
        'torch.Tensor',
        'torch.SymBool',
        'torch.SymFloat',
        'torch.SymInt',
        'torch.device',
        'torch.dtype',
        'torch.types.Number',
        'tilelang.ascend.language.dtype',
        'tilelang.ascend.language.Tensor',
        'tilelang.ascend.language.int32',
        'tilelang.ascend.language.PrimFunc',
        'tilelang.language.dtype',
        'tilelang.language.Tensor',
        'tilelang.language.int32',
        'tilelang.language.PrimFunc',
        'tvm.tir.PrimFunc',
    }
)


def _resolve_type(node: ast.AST, external: Mapping[str, str], shadowed: Set[str]) -> str | None:
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    if current.id in external:
        return '.'.join([external[current.id], *reversed(parts)])
    if not parts and current.id not in shadowed and current.id in _BUILTIN_TYPES | _BUILTIN_GENERICS:
        return current.id
    return None


def _safe_type(node: ast.AST, external: Mapping[str, str], shadowed: Set[str], depth: int = 0) -> bool:
    # Annotations can contain quoted forward references inside quoted generics.
    # Bound recursion independently of the source module's AST nesting depth.
    if depth > 32:
        return False
    if isinstance(node, ast.Constant):
        if node.value is None or node.value is Ellipsis:
            return True
        if not isinstance(node.value, str):
            return False
        try:
            parsed = ast.parse(node.value, mode='eval').body
        except (SyntaxError, ValueError, RecursionError):
            return False
        return _safe_type(parsed, external, shadowed, depth + 1)
    if isinstance(node, (ast.Name, ast.Attribute)):
        resolved = _resolve_type(node, external, shadowed)
        return resolved in _BUILTIN_TYPES | _BUILTIN_GENERICS | _EXTERNAL_TYPES
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _safe_type(node.left, external, shadowed, depth + 1) and _safe_type(
            node.right, external, shadowed, depth + 1
        )
    if isinstance(node, ast.Subscript):
        generic = _resolve_type(node.value, external, shadowed)
        if generic not in _BUILTIN_GENERICS | _EXTERNAL_GENERICS:
            return False
        arguments = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        return all(_safe_type_argument(arg, external, shadowed, depth + 1) for arg in arguments)
    return False


def _safe_type_argument(node: ast.AST, external: Mapping[str, str], shadowed: Set[str], depth: int) -> bool:
    if isinstance(node, ast.List):
        # Callable[[Argument, ...], Return] uses a literal list of types.
        return all(_safe_type(item, external, shadowed, depth + 1) for item in node.elts)
    return _safe_type(node, external, shadowed, depth)


def safe_type_expression(node: ast.AST, external_bindings: Mapping[str, str], shadowed_names: Set[str]) -> bool:
    """Recognize standard type expressions, excluding arbitrary subscriptions.

    A subscription on an external object can invoke a protocol or capture
    mutable state, as with ``os.environ[key]``. Only known type constructors
    and recursively checked type arguments are accepted here.
    """
    return _safe_type(node, external_bindings, shadowed_names)


def safe_registration_annotations(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    external_bindings: Mapping[str, str],
    shadowed_names: Set[str],
    record_types: Set[str] = frozenset(),
) -> bool:
    """Accept standard type syntax, including recursively quoted annotations.

    Unlike Python function creation, custom_op schema inference evaluates string
    annotations even with ``from __future__ import annotations``. Inspect that
    syntax without importing dependencies or evaluating the target annotations.
    Bindings must describe the scope before the decorated function is assigned.
    Unknown types and expression-bearing annotations require full test scope.
    """
    if getattr(node, 'type_params', ()):
        return False
    annotations = [arg.annotation for arg in ast.walk(node.args) if isinstance(arg, ast.arg)]
    return all(
        annotation is None
        or (isinstance(annotation, ast.Name) and annotation.id in record_types)
        or safe_type_expression(annotation, external_bindings, shadowed_names)
        for annotation in [*annotations, node.returns]
    )
