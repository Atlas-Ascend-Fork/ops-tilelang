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

"""CPU-only black-box regression tests for incremental test selection.

Each case builds a tiny source checkout and invokes the selector CLI. No
operator module, pytest plugin, accelerator runtime, or kernel is imported.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SELECTOR = Path(__file__).resolve().parents[1] / 'select_tests.py'


class SelectTestsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='ops-tilelang-selector-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.changed_file = self.root / 'changed.txt'
        self.trigger_file = self.root / 'full_test_triggers.conf'
        self.trigger_file.write_text('pyproject.toml\ntests/conftest.py\n', encoding='utf-8')
        self.write('src/cann_ops_tilelang/__init__.py', 'from .ops import bar, foo\n')
        self.write('src/cann_ops_tilelang/ops/__init__.py', 'from .bar import bar\nfrom .foo import foo\n')
        self.write(
            'src/cann_ops_tilelang/ops/foo.py',
            'from .foo_kernel import kernel\n\ndef foo():\n    return kernel()\n',
        )
        self.write('src/cann_ops_tilelang/ops/foo_kernel.py', 'def kernel():\n    return 1\n')
        self.write('src/cann_ops_tilelang/ops/bar.py', 'def bar():\n    return 2\n')
        self.write('tests/__init__.py', '')
        self.write(
            'tests/test_foo.py',
            'from cann_ops_tilelang.ops.foo import foo\n\ndef test_foo():\n    assert foo() == 1\n',
        )
        self.write(
            'tests/test_bar.py',
            'from cann_ops_tilelang.ops.bar import bar\n\ndef test_bar():\n    assert bar() == 2\n',
        )

    def write(self, relative, content):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
        return path

    def invoke(self, changed, *, extra_args=(), from_git=False):
        if changed is not None:
            self.changed_file.write_text('\n'.join(changed) + '\n', encoding='utf-8')
        return subprocess.run(
            [
                sys.executable,
                str(SELECTOR),
                '--root',
                str(self.root),
                *([] if from_git else ['--changed-files', str(self.changed_file)]),
                '--full-test-triggers',
                str(self.trigger_file),
                *extra_args,
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    def assert_selection(self, changed, mode, targets=(), *, base_ref=None):
        extra_args = (f'--base-ref={base_ref}',) if base_ref is not None else ()
        result = self.invoke(changed, extra_args=extra_args)
        diagnostic = f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
        self.assertEqual(result.returncode, 0, diagnostic)
        lines = result.stdout.splitlines()
        self.assertTrue(lines, diagnostic)
        self.assertEqual(lines[0], mode, diagnostic)
        self.assertEqual(set(lines[1:]), set(targets), diagnostic)
        self.assertEqual(len(lines[1:]), len(targets), 'Targets must be deduplicated.\n' + diagnostic)
        return result

    def init_git_base(self):
        found = shutil.which('git')
        if found is None:
            self.skipTest('Git executable is required for repository history tests')
        git_executable = str(Path(found).resolve())
        for args in (
            ('init',),
            ('config', 'user.email', 'test@example.com'),
            ('config', 'user.name', 'Test'),
            ('add', '.'),
            ('commit', '-m', 'base'),
        ):
            result = subprocess.run(
                [git_executable, '-C', str(self.root), *args],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_absolute_import_selects_only_affected_test(self):
        self.assert_selection(['src/cann_ops_tilelang/ops/foo.py'], 'incremental', ['tests/test_foo.py'])

    def test_relative_kernel_import_is_transitive(self):
        self.assert_selection(['src/cann_ops_tilelang/ops/foo_kernel.py'], 'incremental', ['tests/test_foo.py'])

    def test_import_alias_and_module_attribute(self):
        self.write(
            'tests/test_alias.py',
            'import cann_ops_tilelang.ops.foo as foo_module\n'
            'from cann_ops_tilelang.ops.foo import foo as aliased\n'
            '\ndef test_alias():\n    assert foo_module.foo() == aliased()\n',
        )
        self.assert_selection(
            ['src/cann_ops_tilelang/ops/foo_kernel.py'],
            'incremental',
            ['tests/test_foo.py', 'tests/test_alias.py'],
        )

    def test_root_reexport_resolves_symbol_without_expanding_whole_package(self):
        self.write('tests/test_root_foo.py', 'from cann_ops_tilelang import foo\n')
        self.write('tests/test_root_bar.py', 'from cann_ops_tilelang import bar\n')
        self.assert_selection(
            ['src/cann_ops_tilelang/ops/foo_kernel.py'],
            'incremental',
            ['tests/test_foo.py', 'tests/test_root_foo.py'],
        )

    def test_root_package_alias_attribute_resolves_specific_export(self):
        self.write('tests/test_ops_foo.py', 'import cann_ops_tilelang as ops\n\ndef test_foo():\n    ops.foo()\n')
        self.write('tests/test_ops_bar.py', 'import cann_ops_tilelang as ops\n\ndef test_bar():\n    ops.bar()\n')
        self.assert_selection(
            ['src/cann_ops_tilelang/ops/foo_kernel.py'],
            'incremental',
            ['tests/test_foo.py', 'tests/test_ops_foo.py'],
        )

    def test_multiple_operators_and_tests_follow_transitive_dependency(self):
        self.write('src/cann_ops_tilelang/shared.py', 'def helper():\n    return 1\n')
        self.write(
            'src/cann_ops_tilelang/ops/foo_kernel.py',
            'from ..shared import helper\n\ndef kernel():\n    return helper()\n',
        )
        self.write(
            'src/cann_ops_tilelang/ops/bar.py',
            'from ..shared import helper\n\ndef bar():\n    return helper()\n',
        )
        self.write(
            'tests/test_both.py',
            'from cann_ops_tilelang.ops.foo import foo\nfrom cann_ops_tilelang.ops.bar import bar\n',
        )
        self.assert_selection(
            ['src/cann_ops_tilelang/shared.py'],
            'incremental',
            ['tests/test_foo.py', 'tests/test_bar.py', 'tests/test_both.py'],
        )

    def test_cross_domain_quant_dependency_reaches_attention_and_normalization(self):
        self.write('src/cann_ops_tilelang/quant/__init__.py', 'from .per_token_cast import per_token_cast\n')
        self.write(
            'src/cann_ops_tilelang/quant/per_token_cast.py',
            'from .per_token_cast_kernel import kernel\n\ndef per_token_cast():\n    return kernel()\n',
        )
        self.write('src/cann_ops_tilelang/quant/per_token_cast_kernel.py', 'def kernel():\n    return 1\n')
        self.write(
            'tests/quant/test_per_token_cast.py',
            'from cann_ops_tilelang.quant.per_token_cast import per_token_cast\n',
        )
        self.write('tests/attention/test_cache.py', 'from cann_ops_tilelang.quant import per_token_cast as cast\n')
        self.write(
            'tests/normalization/test_norm.py',
            'from cann_ops_tilelang.quant.per_token_cast import per_token_cast\n',
        )
        self.assert_selection(
            ['src/cann_ops_tilelang/quant/per_token_cast_kernel.py'],
            'incremental',
            ['tests/quant/test_per_token_cast.py', 'tests/attention/test_cache.py', 'tests/normalization/test_norm.py'],
        )

    def test_relative_test_helper_import_is_followed(self):
        self.write('tests/reference.py', 'from cann_ops_tilelang.ops.foo import foo\n')
        self.write('tests/test_reference.py', 'from .reference import foo\n')
        self.assert_selection(['tests/reference.py'], 'incremental', ['tests/test_reference.py'])
        self.assert_selection(
            ['src/cann_ops_tilelang/ops/foo_kernel.py'],
            'incremental',
            ['tests/test_foo.py', 'tests/test_reference.py'],
        )

    def test_new_operator_and_nonmatching_test_name_need_no_mapping(self):
        self.write('src/cann_ops_tilelang/new_family/__init__.py', '')
        self.write('src/cann_ops_tilelang/new_family/brand_new.py', 'def operation():\n    return 3\n')
        self.write(
            'tests/new_family/test_unrelated_name.py',
            'from cann_ops_tilelang.new_family.brand_new import operation\n',
        )
        self.assert_selection(
            ['src/cann_ops_tilelang/new_family/brand_new.py'],
            'incremental',
            ['tests/new_family/test_unrelated_name.py'],
        )

    def test_direct_test_change_runs_itself(self):
        self.assert_selection(['tests/test_foo.py'], 'incremental', ['tests/test_foo.py'])

    def test_operator_shards_select_the_owner_and_full_rules_take_priority(self):
        test = 'tests/group/test_operator.py'
        mem = 'tests/group/npu_mem_profiles/test_operator.json'
        perf = 'tests/group/benchmark/test_operator.jsonl'
        self.write(test, 'def test_op(): pass\n')
        self.write(mem, '{"group/test_operator.py::test_op": {"peak_npu_mb": 2}}')
        self.write(perf, '{}\n')
        self.assert_selection([mem, perf, 'OAT.xml', test], 'incremental', [test])
        self.assert_selection(['tests/group/benchmark/test_unknown.jsonl'], 'full', ['tests'])
        self.assert_selection([mem, 'tests/conftest.py'], 'full', ['tests'])
        self.write(mem, '{"group/test_other.py::test_op": {}}')
        self.assert_selection([mem], 'full', ['tests'])
        self.init_git_base()
        self.write(mem, '{}')
        self.assert_selection([mem], 'full', ['tests'], base_ref='HEAD')

    def test_static_kernel_parameters_track_dependencies_and_dynamic_names_remain_conservative(self):
        reader = 'tests/test_dynamic_attr.py'
        self.write(reader, 'import cann_ops_tilelang.ops.foo as mod\nCASES = [mod.foo]\n')
        self.assert_selection(['src/cann_ops_tilelang/ops/foo_kernel.py'], 'incremental', ['tests/test_foo.py', reader])
        self.assert_selection(['tests/test_bar.py'], 'incremental', ['tests/test_bar.py'])
        self.write(reader, 'import cann_ops_tilelang.ops.foo as mod\ndef lookup(key): return getattr(mod, key)\n')
        self.assert_selection(['tests/test_bar.py'], 'incremental', ['tests/test_bar.py', reader])

    def test_type_checking_imports_are_not_runtime_dependencies(self):
        test = 'tests/test_guard.py'
        self.write(
            'src/cann_ops_tilelang/ops/bar.py',
            'from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import cann_ops_tilelang.missing\n'
            'def bar(): return 2\n',
        )
        self.write(
            test,
            'import typing as t\nif t.TYPE_CHECKING:\n    import cann_ops_tilelang.missing\n'
            'else:\n    from cann_ops_tilelang.ops.bar import bar\n',
        )
        self.assert_selection([test], 'incremental', [test])
        self.assert_selection(['src/cann_ops_tilelang/ops/bar.py'], 'incremental', ['tests/test_bar.py', test])
        self.write(
            test,
            'from typing import TYPE_CHECKING\nTYPE_CHECKING = True\n'
            'if TYPE_CHECKING:\n    from cann_ops_tilelang.ops.foo import foo\n',
        )
        self.assert_selection([test], 'full', ['tests'])

    def test_new_logged_operator_with_record_signature_and_package_export_reader(self):
        init = 'src/cann_ops_tilelang/__init__.py'
        self.write(init, "__all__ = ['bar', 'foo']\nfrom .ops import bar, foo\n")
        reader = 'tests/test_public_api.py'
        self.write(reader, 'from cann_ops_tilelang import __all__\ndef test_exports(): assert __all__\n')
        self.init_git_base()
        src = 'src/cann_ops_tilelang/extra.py'
        self.write(
            src,
            'import logging\nimport tilelang\nfrom typing import NamedTuple\n'
            'log = logging.getLogger(__name__)\nclass Shape(NamedTuple):\n    length: int\n'
            '@tilelang.jit\ndef extra(s: Shape) -> int: return s.length\n',
        )
        self.write(init, "__all__ = ['bar', 'foo', 'extra']\nfrom .ops import bar, foo\nfrom .extra import extra\n")
        self.write('tests/test_extra.py', 'from cann_ops_tilelang import extra\n')
        self.assert_selection([init, src], 'incremental', [reader, 'tests/test_extra.py'], base_ref='HEAD')
        self.assert_selection(['tests/test_bar.py'], 'incremental', ['tests/test_bar.py'])
        self.assert_selection(['src/cann_ops_tilelang/ops/bar.py'], 'incremental', ['tests/test_bar.py'])
        self.write(
            'tests/test_loggers.py', 'import logging\ndef test_loggers(): assert logging.root.manager.loggerDict\n'
        )
        self.assert_selection([init, src], 'full', ['tests'], base_ref='HEAD')

    def test_checkout_diff_accounts_for_removed_files_and_ignores_an_unrelated_manifest(self):
        self.write('pyproject.toml', '')
        self.init_git_base()
        self.write('tests/test_bar.py', 'def test_bar(): pass\n')
        cmd = [shutil.which('git'), '-C', str(self.root)]
        subprocess.run([*cmd, 'commit', '-qam', 'test change'], check=True)

        def selected(base):
            result = self.invoke(['tests/test_foo.py'], extra_args=[f'--base-ref={base}'], from_git=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout.splitlines()

        self.assertEqual(selected('HEAD^'), ['incremental', 'tests/test_bar.py'])
        self.assertEqual(selected('HEAD'), ['skip'])
        self.assertEqual(selected('missing-base'), ['full', 'tests'])
        (self.root / 'pyproject.toml').unlink()
        subprocess.run([*cmd, 'commit', '-qam', 'remove framework config'], check=True)
        self.assertEqual(selected('HEAD^'), ['full', 'tests'])

    def test_duplicate_paths_and_dependency_routes_are_deduplicated(self):
        self.assert_selection(
            [
                'tests/test_foo.py',
                'src/cann_ops_tilelang/ops/foo.py',
                'src/cann_ops_tilelang/ops/foo_kernel.py',
                'tests/test_foo.py',
            ],
            'incremental',
            ['tests/test_foo.py'],
        )

    def test_unknown_source_runs_full_scope(self):
        self.write('src/cann_ops_tilelang/ops/unreferenced.py', 'VALUE = 1\n')
        self.assert_selection(['src/cann_ops_tilelang/ops/unreferenced.py'], 'full', ['tests'])

    def test_dynamic_local_import_includes_uncertain_consumer_without_full_scope(self):
        self.write(
            'tests/test_dynamic.py',
            'import importlib\n\ndef test_dynamic():\n'
            '    module_name = "cann_ops_tilelang.ops.foo"\n'
            '    module = importlib.import_module(module_name)\n'
            '    module.foo()\n',
        )
        self.assert_selection(
            ['src/cann_ops_tilelang/ops/foo_kernel.py'],
            'incremental',
            ['tests/test_foo.py', 'tests/test_dynamic.py'],
        )

    def test_dynamic_import_loader_aliases_cannot_hide_affected_tests(self):
        loaders = (
            'import importlib\nload = importlib.import_module\n',
            'load = __import__\n',
            'from importlib import import_module as module_loader\nload = module_loader\n',
        )
        for loader in loaders:
            with self.subTest(loader=loader):
                self.write(
                    'tests/test_dynamic_alias.py',
                    loader + '\ndef test_dynamic():\n    load("cann_ops_tilelang.ops.foo")\n',
                )
                # The existing direct consumer must not mask this dynamic one.
                self.assert_selection(
                    ['src/cann_ops_tilelang/ops/foo.py'],
                    'incremental',
                    ['tests/test_foo.py', 'tests/test_dynamic_alias.py'],
                )

    def test_file_spec_imports_cannot_hide_affected_tests(self):
        self.write('src/cann_ops_tilelang/ops/foo.py', 'def foo():\n    return 1\n')
        aliases = (
            (
                'qualified',
                'import importlib.util',
                'importlib.util.spec_from_file_location',
                'importlib.util.module_from_spec',
            ),
            ('module_alias', 'import importlib.util as util', 'util.spec_from_file_location', 'util.module_from_spec'),
            (
                'assigned_root_alias',
                'import importlib.util\nil = importlib',
                'il.util.spec_from_file_location',
                'il.util.module_from_spec',
            ),
            (
                'assigned_root_import_alias',
                'import importlib.util\nimport importlib as root\nil = root',
                'il.util.spec_from_file_location',
                'il.util.module_from_spec',
            ),
            (
                'from_function_alias',
                'from importlib.util import spec_from_file_location as make_spec, module_from_spec',
                'make_spec',
                'module_from_spec',
            ),
            (
                'from_namespace_alias',
                'from importlib import util as loader_util',
                'loader_util.spec_from_file_location',
                'loader_util.module_from_spec',
            ),
            (
                'assigned_function_alias',
                'import importlib.util\nmake_spec = importlib.util.spec_from_file_location',
                'make_spec',
                'importlib.util.module_from_spec',
            ),
        )
        for name, imports, factory, construct in aliases:
            with self.subTest(alias=name):
                consumer = (
                    imports + '\nfrom pathlib import Path\n\ndef test_file_loader():\n'
                    '    path = Path(__file__).resolve().parents[1] / "src/cann_ops_tilelang/ops/foo.py"\n'
                    f'    spec = {factory}("cann_ops_tilelang.ops.foo", path)\n'
                    f'    module = {construct}(spec)\n'
                    '    spec.loader.exec_module(module)\n'
                    '    assert module.foo() == 1\n'
                )
                self.write('tests/test_file_loader.py', consumer)
                self.assert_selection(
                    ['src/cann_ops_tilelang/ops/foo.py'],
                    'incremental',
                    ['tests/test_foo.py', 'tests/test_file_loader.py'],
                )

    def test_external_spec_lookup_and_imports_remain_incremental(self):
        consumers = (
            'import json\njson.loads("{}")\n',
            'import importlib\nimportlib.import_module("json")\n',
            'import importlib.util\nimportlib.util.find_spec("json")\n',
        )
        for consumer in consumers:
            with self.subTest(consumer=consumer):
                self.write('tests/test_metadata.py', consumer)
                self.assert_selection(['src/cann_ops_tilelang/ops/foo.py'], 'incremental', ['tests/test_foo.py'])

    def test_constant_internal_import_module_is_tracked_statically(self):
        self.write(
            'tests/test_const_loader.py',
            'from importlib import import_module\n\n'
            'def test_const_loader():\n'
            '    mod = import_module("cann_ops_tilelang.ops.foo")\n'
            '    assert mod.foo() == 1\n',
        )
        self.assert_selection(
            ['src/cann_ops_tilelang/ops/foo_kernel.py'],
            'incremental',
            ['tests/test_foo.py', 'tests/test_const_loader.py'],
        )
        self.assert_selection(['src/cann_ops_tilelang/ops/bar.py'], 'incremental', ['tests/test_bar.py'])

    def test_constant_import_module_tracks_package_reexport_on_leaf_module(self):
        self.write('src/cann_ops_tilelang/bridge.py', 'from cann_ops_tilelang import ops\n')
        self.write(
            'tests/test_bridge.py',
            'from importlib import import_module\n\n'
            'bridge = import_module("cann_ops_tilelang.bridge")\n\n'
            'def test_bridge():\n'
            '    assert bridge.ops.foo() == 1\n',
        )
        self.assert_selection(
            ['src/cann_ops_tilelang/ops/foo.py'],
            'incremental',
            ['tests/test_foo.py', 'tests/test_bridge.py'],
        )
        self.assert_selection(['src/cann_ops_tilelang/bridge.py'], 'incremental', ['tests/test_bridge.py'])
        self.assert_selection(['src/cann_ops_tilelang/ops/bar.py'], 'incremental', ['tests/test_bar.py'])

    def test_constant_import_module_with_dynamic_package_reexport_is_conservative(self):
        self.write('src/cann_ops_tilelang/bridge.py', 'from cann_ops_tilelang import ops\n')
        self.write(
            'tests/test_bridge_dyn.py',
            'from importlib import import_module\n\n'
            'def run(mod):\n'
            '    return mod.ops.foo()\n\n'
            'def test_bridge_dyn():\n'
            '    bridge = import_module("cann_ops_tilelang.bridge")\n'
            '    assert run(bridge) == 1\n',
        )
        self.assert_selection(
            ['src/cann_ops_tilelang/ops/foo.py'],
            'incremental',
            ['tests/test_foo.py', 'tests/test_bridge_dyn.py'],
        )

    def test_conditional_package_reexports_run_full_scope(self):
        self.write('src/cann_ops_tilelang/other_ops/__init__.py', 'from ..ops.bar import bar as foo\n')
        self.write(
            'tests/test_bridge.py',
            'from importlib import import_module\n\n'
            'def test_bridge():\n'
            '    bridge = import_module("cann_ops_tilelang.bridge")\n'
            '    assert bridge.ops.foo() == 1\n',
        )
        cases = (
            ('if', 'if True:\n    from cann_ops_tilelang import ops\n'),
            (
                'try',
                'try:\n    from cann_ops_tilelang import ops\nexcept ImportError:\n    ops = None\n',
            ),
            (
                'competing_aliases',
                'if True:\n    from cann_ops_tilelang import ops\n'
                'else:\n    from cann_ops_tilelang import other_ops as ops\n',
            ),
            (
                'class_namespace',
                'class Backend:\n    from cann_ops_tilelang import ops\nops = Backend.ops\n',
            ),
        )
        for label, source in cases:
            with self.subTest(case=label):
                self.write('src/cann_ops_tilelang/bridge.py', source)
                self.assert_selection(['src/cann_ops_tilelang/ops/foo.py'], 'full', ['tests'])

    def test_function_local_static_imports_keep_incremental_selection(self):
        self.write('tests/test_bridge.py', 'from cann_ops_tilelang.bridge import helper\n')
        self.write(
            'src/cann_ops_tilelang/bridge.py',
            'def helper():\n    if True:\n        from cann_ops_tilelang.ops.foo import foo\n    return foo()\n',
        )
        self.assert_selection(
            ['src/cann_ops_tilelang/ops/foo.py'],
            'incremental',
            ['tests/test_foo.py', 'tests/test_bridge.py'],
        )
        self.assert_selection(['src/cann_ops_tilelang/ops/bar.py'], 'incremental', ['tests/test_bar.py'])

    def test_conditional_import_in_ordinary_test_runs_full_scope(self):
        self.write(
            'tests/test_cond.py',
            'try:\n'
            '    from cann_ops_tilelang.ops.bar import bar\n'
            'except ImportError:\n'
            '    bar = None\n\n'
            'def test_cond():\n'
            '    assert bar is not None\n',
        )
        self.assert_selection(['src/cann_ops_tilelang/ops/foo.py'], 'full', ['tests'])

    def test_import_time_side_effects_include_independent_state_readers(self):
        self.write('src/cann_ops_tilelang/__init__.py', 'from .ops import bar, foo\nfrom . import initializer\n')
        self.write('src/cann_ops_tilelang/state.py', 'VALUE = 0\n')
        self.write(
            'src/cann_ops_tilelang/initializer.py',
            'from . import state\nfrom .ops.foo import foo\nstate.VALUE = foo()\n',
        )
        self.write(
            'tests/test_foo.py',
            'from cann_ops_tilelang.ops.foo import foo\ndef test_foo():\n    assert isinstance(foo(), int)\n',
        )
        self.write(
            'tests/test_reader.py',
            'from cann_ops_tilelang import state\ndef test_reader():\n    assert state.VALUE == 1\n',
        )
        imports = (
            ('if', 'if True:\n    import cann_ops_tilelang.initializer\n'),
            (
                'try',
                'try:\n    from cann_ops_tilelang import initializer\nexcept ImportError:\n    initializer = None\n',
            ),
            ('class', 'class Bootstrap:\n    import cann_ops_tilelang.initializer\n'),
        )
        for label, source in imports:
            with self.subTest(case=label):
                self.write('tests/test_bootstrap.py', source + '\ndef test_bootstrap():\n    assert True\n')
                # A change to foo can alter state through package initialization.
                # Running only foo's direct consumers and the bootstrap test can
                # pass while omitting the independent reader's failing assertion.
                result = self.assert_selection(['src/cann_ops_tilelang/ops/foo.py'], 'full', ['tests'])
                self.assertIn('tests/test_bootstrap.py', result.stderr)
                self.assertIn('internal import in control flow or class scope', result.stderr)

    def test_internal_module_setattr_and_delattr_run_full_scope(self):
        self.write('src/cann_ops_tilelang/ops/state.py', 'VALUE = 0\n')
        self.write(
            'tests/test_reader.py',
            'from cann_ops_tilelang.ops import state\n\ndef test_r():\n    return state.VALUE\n',
        )
        cases = (
            (
                'setattr_from_import',
                'from cann_ops_tilelang.ops import state\nfrom cann_ops_tilelang.ops.foo import foo\n'
                'def test_writer():\n    setattr(state, "VALUE", foo())\n',
            ),
            (
                'setattr_import_module',
                'from importlib import import_module\nfrom cann_ops_tilelang.ops.foo import foo\n'
                'def test_writer():\n    state = import_module("cann_ops_tilelang.ops.state")\n'
                '    setattr(state, "VALUE", foo())\n',
            ),
            (
                'delattr_from_import',
                'from cann_ops_tilelang.ops import state\ndef test_writer():\n    delattr(state, "VALUE")\n',
            ),
        )
        for label, content in cases:
            with self.subTest(case=label):
                self.write('tests/test_writer.py', content)
                self.assert_selection(['src/cann_ops_tilelang/ops/foo.py'], 'full', ['tests'])

    def test_constant_internal_package_import_module_remains_uncertain(self):
        self.write(
            'tests/test_pkg_loader.py',
            'from importlib import import_module\n\n'
            'def test_pkg_loader():\n'
            '    pkg = import_module("cann_ops_tilelang.ops")\n'
            '    assert pkg.foo() == 1\n',
        )
        self.assert_selection(
            ['src/cann_ops_tilelang/ops/foo.py'],
            'incremental',
            ['tests/test_foo.py', 'tests/test_pkg_loader.py'],
        )

    def test_package_namespace_assignment_includes_uncertain_consumer(self):
        self.write(
            'tests/test_namespace.py',
            'import cann_ops_tilelang as ops\nnamespace = ops.ops\n\ndef test_namespace():\n    namespace.foo()\n',
        )
        self.assert_selection(
            ['src/cann_ops_tilelang/ops/foo.py'],
            'incremental',
            ['tests/test_foo.py', 'tests/test_namespace.py'],
        )

    def test_eval_import_includes_uncertain_consumer(self):
        self.write(
            'tests/test_eval.py',
            'def test_eval():\n    eval("__import__(\'cann_ops_tilelang.ops.foo\')")\n',
        )
        self.assert_selection(
            ['src/cann_ops_tilelang/ops/foo.py'],
            'incremental',
            ['tests/test_foo.py', 'tests/test_eval.py'],
        )

    def test_uncertain_source_module_runs_full_scope_even_with_known_consumers(self):
        self.write('src/cann_ops_tilelang/ops/baz.py', 'def baz():\n    return 3\n')
        self.write('tests/test_baz.py', 'from cann_ops_tilelang.ops.baz import baz\n')
        self.write('src/cann_ops_tilelang/ops/bar.py', 'def bar():\n    return locals()\n')
        self.assert_selection(['src/cann_ops_tilelang/ops/foo.py'], 'full', ['tests'])

    def test_dynamic_source_initializers_run_full_scope(self):
        self.write('src/cann_ops_tilelang/__init__.py', 'from .ops import bar, foo\nfrom . import patcher\n')
        self.write('src/cann_ops_tilelang/state.py', 'VALUE = 0\n')
        self.write(
            'tests/test_patcher.py',
            'from cann_ops_tilelang.patcher import install\ndef test_patcher():\n    assert callable(install)\n',
        )
        self.write(
            'tests/test_state.py',
            'from cann_ops_tilelang.state import VALUE\ndef test_state():\n    assert VALUE == 1\n',
        )
        imports = 'import importlib\nfrom . import state\n'
        install = (
            'def install():\n'
            '    module_name = "cann_ops_tilelang.ops.foo"\n'
            '    state.VALUE = importlib.import_module(module_name).foo()\n'
        )
        cases = (
            ('direct_call', install + 'install()\n'),
            ('aliased_call', install + 'initialize = install\ninitialize()\n'),
            ('transitive_call', install + 'def initialize():\n    install()\ninitialize()\n'),
            (
                'lambda',
                'install = lambda name: importlib.import_module(name).foo()\n'
                'state.VALUE = install("cann_ops_tilelang.ops.foo")\n',
            ),
        )
        for label, source in cases:
            with self.subTest(case=label):
                self.write('src/cann_ops_tilelang/patcher.py', imports + source)
                # Importing the package initializes state through a dynamic
                # dependency. Direct consumers of patcher do not cover readers
                # of state, even though they give it a nonempty test scope.
                self.assert_selection(['src/cann_ops_tilelang/ops/foo.py'], 'full', ['tests'])

    def test_uncertain_conftest_init_or_untested_source_runs_full_scope(self):
        cases = (
            ('conftest', 'tests/group/conftest.py', 'def fixture():\n    return eval("1")\n'),
            (
                'init',
                'src/cann_ops_tilelang/ops/__init__.py',
                'from .bar import bar\nfrom .foo import foo\neval("1")\n',
            ),
            ('untested_source', 'src/cann_ops_tilelang/ops/orphan.py', 'def orphan():\n    return eval("1")\n'),
            (
                'src_import_time',
                'src/cann_ops_tilelang/ops/bar.py',
                'VALUE = eval("1")\ndef bar():\n    return VALUE\n',
            ),
            ('src_default_arg', 'src/cann_ops_tilelang/ops/bar.py', 'def bar(x=eval("1")):\n    return x\n'),
        )
        for label, path, content in cases:
            with self.subTest(case=label):
                self.setUp()
                self.write(path, content)
                self.assert_selection(['src/cann_ops_tilelang/ops/foo.py'], 'full', ['tests'])

    def test_unresolved_constant_import_module_reports_single_global_problem(self):
        self.write(
            'tests/test_missing_const.py',
            'from importlib import import_module\n\ndef test_missing():\n'
            '    import_module("cann_ops_tilelang.ops.does_not_exist")\n',
        )
        result = self.assert_selection(['src/cann_ops_tilelang/ops/foo.py'], 'full', ['tests'])
        self.assertIn('unresolved internal module', result.stderr)
        self.assertNotIn('internal package loaded dynamically', result.stderr)

    def test_nested_conftest_change_runs_full_scope(self):
        self.write('tests/group/conftest.py', 'VALUE = 1\n')
        self.write('tests/group/test_implicit.py', 'def test_using_fixture(shared_fixture):\n    pass\n')
        self.assert_selection(['tests/group/conftest.py'], 'full', ['tests'])

    def test_helper_used_by_conftest_cannot_select_only_direct_consumers(self):
        self.write('tests/reference.py', 'VALUE = 1\n')
        self.write('tests/test_direct_helper.py', 'from tests.reference import VALUE\n')
        self.write('tests/group/conftest.py', 'from tests.reference import VALUE\n')
        self.write('tests/group/test_implicit.py', 'def test_using_fixture(shared_fixture):\n    pass\n')
        self.assert_selection(['tests/reference.py'], 'full', ['tests'])

    def test_plugin_helper_reaches_conftest_through_pytest_plugins(self):
        self.write('tests/reference.py', 'VALUE = 1\n')
        self.write('tests/test_direct_helper.py', 'from tests.reference import VALUE\n')
        self.write('tests/fixture_plugin.py', 'from tests.reference import VALUE\n')
        self.write('tests/group/conftest.py', 'pytest_plugins = ["tests.fixture_plugin"]\n')
        self.write('tests/group/test_implicit.py', 'def test_using_fixture(shared_fixture):\n    pass\n')
        self.assert_selection(['tests/reference.py'], 'full', ['tests'])

    def test_dynamic_pytest_plugins_runs_full_scope(self):
        self.write('tests/group/conftest.py', 'pytest_plugins = discover_plugins()\n')
        self.assert_selection(['src/cann_ops_tilelang/ops/foo.py'], 'full', ['tests'])

    def test_package_star_import_runs_full_scope(self):
        self.write('tests/test_star.py', 'from cann_ops_tilelang import *\n')
        self.assert_selection(['src/cann_ops_tilelang/ops/foo_kernel.py'], 'full', ['tests'])

    def test_syntax_error_runs_full_scope(self):
        self.write('src/cann_ops_tilelang/ops/foo.py', 'def foo(:\n')
        self.assert_selection(['src/cann_ops_tilelang/ops/foo.py'], 'full', ['tests'])

    def test_deleted_source_runs_full_scope(self):
        (self.root / 'src/cann_ops_tilelang/ops/foo.py').unlink()
        self.assert_selection(['src/cann_ops_tilelang/ops/foo.py'], 'full', ['tests'])

    def test_deleted_test_runs_full_scope(self):
        (self.root / 'tests/test_foo.py').unlink()
        self.assert_selection(['tests/test_foo.py'], 'full', ['tests'])

    def test_package_initializers_run_full_scope(self):
        for changed in ('src/cann_ops_tilelang/__init__.py', 'src/cann_ops_tilelang/ops/__init__.py'):
            with self.subTest(changed=changed):
                self.assert_selection([changed], 'full', ['tests'])

    def test_additive_new_operator_exports_in_initializers_stay_incremental(self):
        self.write(
            'src/cann_ops_tilelang/__init__.py',
            "__all__ = ['bar', 'foo']\nfrom .ops import bar, foo\n",
        )
        self.write(
            'src/cann_ops_tilelang/ops/__init__.py',
            "__all__ = ['bar', 'foo']\nfrom .bar import bar\nfrom .foo import foo\n",
        )
        self.init_git_base()
        self.write('src/cann_ops_tilelang/ops/baz.py', 'def baz():\n    return 3\n')
        self.write(
            'src/cann_ops_tilelang/ops/__init__.py',
            "__all__ = ['bar', 'baz', 'foo']\nfrom .bar import bar\nfrom .baz import baz\nfrom .foo import foo\n",
        )
        self.write(
            'src/cann_ops_tilelang/__init__.py',
            "__all__ = ['bar', 'baz', 'foo']\nfrom .ops import bar, baz, foo\n",
        )
        self.write(
            'tests/test_baz.py',
            'from cann_ops_tilelang import baz\n\ndef test_baz():\n    assert baz() == 3\n',
        )
        changed = [
            'src/cann_ops_tilelang/__init__.py',
            'src/cann_ops_tilelang/ops/__init__.py',
            'src/cann_ops_tilelang/ops/baz.py',
            'tests/test_baz.py',
        ]
        self.assert_selection(changed, 'incremental', ['tests/test_baz.py'], base_ref='HEAD')
        self.assert_selection(changed, 'full', ['tests'])

    def test_additive_new_family_package_stays_incremental(self):
        self.write(
            'src/cann_ops_tilelang/__init__.py',
            "__all__ = ['bar', 'foo']\nfrom .ops import bar, foo\n",
        )
        self.init_git_base()
        self.write('src/cann_ops_tilelang/new_family/__init__.py', "__all__ = ['qux']\nfrom .qux import qux\n")
        self.write('src/cann_ops_tilelang/new_family/qux.py', 'def qux():\n    return 4\n')
        self.write(
            'src/cann_ops_tilelang/__init__.py',
            "__all__ = ['bar', 'foo', 'qux']\nfrom .new_family import qux\nfrom .ops import bar, foo\n",
        )
        self.write('tests/new_family/__init__.py', '')
        self.write(
            'tests/new_family/test_qux.py',
            'from cann_ops_tilelang.new_family import qux\n\ndef test_qux():\n    assert qux() == 4\n',
        )
        changed = [
            'src/cann_ops_tilelang/__init__.py',
            'src/cann_ops_tilelang/new_family/__init__.py',
            'src/cann_ops_tilelang/new_family/qux.py',
            'tests/new_family/__init__.py',
            'tests/new_family/test_qux.py',
        ]
        self.assert_selection(changed, 'incremental', ['tests/new_family/test_qux.py'], base_ref='HEAD')

    def test_non_additive_or_unsafe_initializer_changes_run_full_scope(self):
        cases = (
            (
                'remove_export',
                'src/cann_ops_tilelang/ops/__init__.py',
                "__all__ = ['foo']\nfrom .foo import foo\n",
                [],
                'HEAD',
            ),
            (
                'repoint_export',
                'src/cann_ops_tilelang/ops/__init__.py',
                "__all__ = ['bar', 'foo']\nfrom .foo import foo\nfrom .foo import foo as bar\n",
                [],
                'HEAD',
            ),
            (
                'remove_all_entry',
                'src/cann_ops_tilelang/ops/__init__.py',
                "__all__ = ['foo']\nfrom .bar import bar\nfrom .foo import foo\n",
                [],
                'HEAD',
            ),
            (
                'unknown_all_entry',
                'src/cann_ops_tilelang/ops/__init__.py',
                "__all__ = ['bar', 'foo', 'missing']\nfrom .bar import bar\nfrom .foo import foo\n",
                [],
                'HEAD',
            ),
            (
                'non_declarative_stmt',
                'src/cann_ops_tilelang/ops/__init__.py',
                "__all__ = ['bar', 'foo']\nVALUE = 1\nfrom .bar import bar\nfrom .foo import foo\n",
                [],
                'HEAD',
            ),
            (
                'external_import',
                'src/cann_ops_tilelang/ops/__init__.py',
                "import os\n__all__ = ['bar', 'foo']\nfrom .bar import bar\nfrom .foo import foo\n",
                [],
                'HEAD',
            ),
            (
                'shadow_existing_submodule',
                'src/cann_ops_tilelang/ops/__init__.py',
                "__all__ = ['bar', 'foo', 'helper']\n"
                'from .bar import bar\nfrom .foo import foo\nfrom .foo import foo as helper\n',
                [('tests/test_helper_export.py', 'from cann_ops_tilelang.ops import helper\n')],
                'HEAD',
            ),
            (
                'package_reexport',
                'src/cann_ops_tilelang/__init__.py',
                "__all__ = ['bar', 'foo']\nfrom . import ops\nfrom .ops import bar, foo\n",
                [],
                'HEAD',
            ),
            (
                'untested_new_export',
                'src/cann_ops_tilelang/ops/__init__.py',
                "__all__ = ['bar', 'foo', 'orphan']\n"
                'from .bar import bar\nfrom .foo import foo\nfrom .orphan import orphan\n',
                [('src/cann_ops_tilelang/ops/orphan.py', 'def orphan():\n    return 9\n')],
                'HEAD',
            ),
            (
                'invalid_base_ref',
                'src/cann_ops_tilelang/ops/__init__.py',
                "__all__ = ['bar', 'baz', 'foo']\nfrom .bar import bar\nfrom .baz import baz\nfrom .foo import foo\n",
                [
                    ('src/cann_ops_tilelang/ops/baz.py', 'def baz():\n    return 3\n'),
                    ('tests/test_baz.py', 'from cann_ops_tilelang.ops import baz\n'),
                ],
                'nonexistent-ref',
            ),
            (
                'option_like_base_ref',
                'src/cann_ops_tilelang/ops/__init__.py',
                "__all__ = ['bar', 'baz', 'foo']\nfrom .bar import bar\nfrom .baz import baz\nfrom .foo import foo\n",
                [
                    ('src/cann_ops_tilelang/ops/baz.py', 'def baz():\n    return 3\n'),
                    ('tests/test_baz.py', 'from cann_ops_tilelang.ops import baz\n'),
                ],
                '--all',
            ),
            (
                'noop_init_only',
                'src/cann_ops_tilelang/ops/__init__.py',
                "# comment\n__all__ = ['bar', 'foo']\nfrom .bar import bar\nfrom .foo import foo\n",
                [],
                'HEAD',
            ),
        )
        for label, init_path, init_content, extras, base_ref in cases:
            with self.subTest(case=label):
                self.setUp()
                self.write(
                    'src/cann_ops_tilelang/__init__.py',
                    "__all__ = ['bar', 'foo']\nfrom .ops import bar, foo\n",
                )
                self.write(
                    'src/cann_ops_tilelang/ops/__init__.py',
                    "__all__ = ['bar', 'foo']\nfrom .bar import bar\nfrom .foo import foo\n",
                )
                self.write('src/cann_ops_tilelang/ops/helper.py', 'def helper_fn():\n    return 5\n')
                self.init_git_base()
                changed = [init_path]
                self.write(init_path, init_content)
                for extra_path, extra_content in extras:
                    self.write(extra_path, extra_content)
                    changed.append(extra_path)
                self.assert_selection(changed, 'full', ['tests'], base_ref=base_ref)

    def test_global_trigger_configuration_is_read(self):
        self.trigger_file.write_text('# policy comment\n\nrequirements*.txt\n', encoding='utf-8')
        self.write('requirements-dev.txt', 'pytest\n')
        self.assert_selection(['requirements-dev.txt'], 'full', ['tests'])

    def test_global_trigger_dominates_incremental_selection(self):
        self.write('pyproject.toml', '[project]\nname = "test"\n')
        self.assert_selection(['tests/test_foo.py', 'pyproject.toml'], 'full', ['tests'])

    def test_docs_only_skip(self):
        self.write('README.md', 'Documentation only.\n')
        self.write('docs/new_operator.md', 'Documentation only.\n')
        self.assert_selection(['README.md', 'docs/new_operator.md'], 'skip')

    def test_ci_only_changes_skip_operator_tests(self):
        paths = (
            '.gitcode/config/full_test_triggers.conf',
            '.gitcode/pipeline.yml',
            '.gitcode/scripts/ut.sh',
            '.gitcode/scripts/select_tests.py',
            '.gitcode/scripts/tests/test_select_tests.py',
        )
        for path in paths:
            with self.subTest(path=path):
                self.write(path, '# CI adjustment\n')
                self.assert_selection([path], 'skip')
                (self.root / path).unlink()
                self.assert_selection([path], 'skip')
        self.assert_selection([*paths, 'README.md'], 'skip')

    def test_ci_changes_preserve_source_selection(self):
        self.assert_selection(
            ['.gitcode/scripts/ut.sh', 'src/cann_ops_tilelang/ops/foo_kernel.py'],
            'incremental',
            ['tests/test_foo.py'],
        )
        self.assert_selection(['.gitcode/scripts/ut.sh', 'pyproject.toml'], 'full', ['tests'])

    def test_explicit_ci_full_test_rule_takes_precedence(self):
        self.trigger_file.write_text('pyproject.toml\n.gitcode/*\n', encoding='utf-8')
        self.assert_selection(['.gitcode/scripts/ut.sh'], 'full', ['tests'])

    def test_unknown_changes_outside_ci_still_run_full_scope(self):
        self.assert_selection(['.gitcode-other/pipeline.yml'], 'full', ['tests'])

    def test_missing_changed_file_is_error(self):
        result = self.invoke(None)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertTrue(result.stderr)

    def test_empty_changed_file_is_error(self):
        result = self.invoke([])
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertTrue(result.stderr)

    def test_missing_trigger_config_is_error(self):
        self.trigger_file.unlink()
        result = self.invoke(['tests/test_foo.py'])
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertTrue(result.stderr)

    def test_invalid_changed_path_is_error(self):
        result = self.invoke(['../outside.py'])
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertTrue(result.stderr)

    def test_invalid_trigger_row_is_error(self):
        self.trigger_file.write_text('pyproject.toml unexpected-second-field\n', encoding='utf-8')
        result = self.invoke(['tests/test_foo.py'])
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertTrue(result.stderr)


if __name__ == '__main__':
    unittest.main()
