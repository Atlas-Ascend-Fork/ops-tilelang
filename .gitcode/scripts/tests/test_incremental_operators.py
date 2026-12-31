# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT

"""Check selection for new operators without importing torch or TileLang."""

import unittest

import test_select_tests as selector_tests


class IncrementalOperatorTests(unittest.TestCase):
    def fixture(self):
        case = selector_tests.SelectTestsTests(methodName='runTest')
        case.setUp()
        self.addCleanup(case.doCleanups)
        return case

    def check_new_op(self, case, source, *, full=False, extra=()):
        init = 'src/cann_ops_tilelang/__init__.py'
        module = 'src/cann_ops_tilelang/added.py'
        test = 'tests/test_added.py'
        existing = 'from .ops import bar, foo\n'
        added = 'from .added import added\n'
        case.write(init, existing + added)
        case.write(module, source + '\ndef added(): return 3\n')
        case.write(test, 'from cann_ops_tilelang import added\n')
        return case.assert_selection(
            [init, module, test, *extra],
            'full' if full else 'incremental',
            ['tests' if full else test],
            base_ref='HEAD',
        )

    def test_report_assets_and_explicit_full_rule_priority(self):
        case = self.fixture()
        case.init_git_base()
        docs = ['docs/reports/measure.html', 'docs/images/result.PNG', 'docs/operator/chart.svg']
        case.assert_selection(docs, 'skip')
        self.check_new_op(case, '', extra=docs)
        case.assert_selection(['docs/tool.py'], 'full', ['tests'])
        case.assert_selection(['tests/data.html'], 'full', ['tests'])
        result = case.assert_selection(['a.unknown', 'pyproject.toml'], 'full', ['tests'])
        self.assertIn('full-test rule pyproject.toml', result.stderr)

    def test_literal_torch_dtype_cannot_hide_an_indirect_factory(self):
        declaration = (
            'import torch\n@torch.library.custom_op("cann_ops_tilelang::new", mutates_args=())\n'
            'def kernel(x: torch.Tensor) -> torch.Tensor: return x.clone()\n'
        )
        for key, full in (('"float8_e8m0fnu"', False), ('"library"', True), ('"__dict__"', True), ('name', True)):
            with self.subTest(key=key):
                case = self.fixture()
                case.write(
                    'src/cann_ops_tilelang/existing.py',
                    f'import torch\ndef dtype(name): return getattr(torch, {key}, None)\n',
                )
                case.init_git_base()
                self.check_new_op(case, declaration, full=full)

        case = self.fixture()
        case.write(
            'src/cann_ops_tilelang/existing.py',
            'import torch\ndef find(getattr): return getattr(torch, "float16", None)\n',
        )
        case.init_git_base()
        self.check_new_op(case, declaration, full=True)

    def test_numeric_kernel_constants_require_a_unique_verified_definition(self):
        case = self.fixture()
        case.init_git_base()
        kernel = 'src/cann_ops_tilelang/new_kernel.py'
        source = 'from .new_kernel import WIDTH\nSCALE = (1.0 / WIDTH) ** 0.5\n'
        literal = 'A = 512\nB = 64\nWIDTH = A + B\n'
        case.write(kernel, literal)
        self.check_new_op(case, source, extra=[kernel])
        for body in (literal + 'WIDTH = 1\n', 'WIDTH = make_width()\n', 'WIDTH = "unknown"\n'):
            with self.subTest(body=body):
                case.write(kernel, body)
                self.check_new_op(case, source, extra=[kernel], full=True)

    def test_forwarding_arguments_does_not_allow_arbitrary_namespace_access(self):
        case = self.fixture()
        case.init_git_base()
        forward = 'def dispatch(x):\n    assert x\n    return run(Params(**locals()))\n'
        self.check_new_op(case, forward)
        for source in (
            'def dispatch(x): return locals()\n',
            'def dispatch(x): return run(**globals())\n',
            'def dispatch(locals): return run(**locals())\n',
            'def dispatch(x):\n    saved = locals()\n    return run(**saved)\n',
            'def dispatch(x): return run(**locals()["data"])\n',
            'def dispatch(x): return run(**locals())\nfrom custom import locals\n',
        ):
            with self.subTest(source=source):
                self.check_new_op(case, source, full=True)

    def test_safe_operator_definitions_and_unsafe_alternatives(self):
        case = self.fixture()
        case.init_git_base()
        lookup = 'OUT = getattr(torch, "float8_e8m0fnu", None)\n'
        constants = 'import struct\nMAX = struct.unpack("f", struct.pack("f", 3.4e38))[0]\n'
        macro = (
            'from dataclasses import dataclass\nfrom tilelang.ascend import language as T\n'
            '@dataclass(frozen=True)\nclass Plan:\n    size: int\n'
            '@T.macro\ndef fill(x: T.Tensor, offset: T.int32, plan: Plan): pass\n'
        )
        self.check_new_op(case, 'import torch\nfrom fractions import Fraction\n' + lookup + constants + macro)
        for name, source in {
            'dynamic dtype': 'import torch\nOUT = getattr(torch, key, None)\n',
            'shadowed getattr': 'import torch\ndef getattr(*args): pass\n' + lookup,
            'effectful default': 'import torch\n' + lookup.replace('None', 'run()'),
            'struct input': constants.replace('3.4e38', 'get_value()'),
            'untrusted annotation': macro.replace('T.int32', 'T.unknown'),
            'constructor default': 'class Plan:\n    def __init__(self, x=load_config()): pass\n',
            'class hook': 'class Plan:\n    def __init_subclass__(cls): pass\n',
        }.items():
            with self.subTest(name=name):
                self.check_new_op(case, source, full=True)

    def test_explicit_relative_child_is_loaded_but_same_name_callable_is_not_a_module(self):
        for imports, full in (('from . import helper\n', False), ('from .api import helper\n', True)):
            with self.subTest(imports=imports):
                case = self.fixture()
                case.write(
                    'src/cann_ops_tilelang/ops/__init__.py', imports + 'from .bar import bar\nfrom .foo import foo\n'
                )
                case.write('src/cann_ops_tilelang/ops/api.py', 'def helper(): return 1\n')
                case.write('src/cann_ops_tilelang/ops/helper.py', 'import os\nSNAP = os.getenv("KEY")\n')
                case.init_git_base()
                self.check_new_op(
                    case,
                    'from .ops.helper import SNAP\nclass Plan:\n    def __init__(self): self.snap = SNAP\n',
                    full=full,
                )

    def test_prepend_before_eager_snapshot_requires_passive_import_prefix(self):
        kernel = (
            'def pack(*values):\n    return sum(x << i for i, x in enumerate(values))\n'
            'MASK = pack(1, 2)\nBITS = 8\nLANES = sum(BITS << i for i in range(4))\n'
        )
        config = (
            'import os\nKEY = "TEST_CONFIG"\nDEFAULTS = {"size": 3}\nOPTIONS = DEFAULTS.copy()\n'
            'CACHED = os.getenv(KEY)\ndef read(): return CACHED\n'
        )
        for label, prefix in {
            'passive': kernel,
            'write': 'import os\nos.environ["TEST_CONFIG"] = "2"\n',
            'call': 'initialize()\n',
            'modified helper': kernel.replace('x << i', 'effect(x)'),
            'shadowed sum': 'def sum(it): return effect()\n' + kernel,
            'rebound helper': kernel.replace('MASK =', 'from other import pack\nMASK ='),
        }.items():
            with self.subTest(label=label):
                case = self.fixture()
                case.write('src/cann_ops_tilelang/config.py', config)
                case.write('src/cann_ops_tilelang/kernel.py', prefix + 'def run(): pass\n')
                case.write('tests/test_kernel.py', 'from cann_ops_tilelang.kernel import run\n')
                case.write(
                    'src/cann_ops_tilelang/bar.py',
                    'from .kernel import run\nfrom .config import read\ndef bar(): return read()\n',
                )
                init = 'src/cann_ops_tilelang/__init__.py'
                case.write(init, 'from .bar import bar\n')
                case.init_git_base()
                case.write(init, 'from .added import added\nfrom .bar import bar\n')
                module = 'src/cann_ops_tilelang/added.py'
                test = 'tests/test_added.py'
                case.write(module, 'from .config import read\ndef added(): return read()\n')
                case.write(test, 'from cann_ops_tilelang import added\n')
                changed = [init, module, test]
                if label == 'passive':
                    case.assert_selection([init, module, test], 'incremental', [test], base_ref='HEAD')
                    case.write('src/cann_ops_tilelang/kernel.py', prefix + 'def run(): return 1\n')
                    changed.append('src/cann_ops_tilelang/kernel.py')
                case.assert_selection(changed, 'full', ['tests'], base_ref='HEAD')
