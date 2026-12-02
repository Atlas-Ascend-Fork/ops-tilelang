# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT

"""Exercise CI base selection against real branch and merge histories."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SELECTOR = Path(__file__).resolve().parents[1] / 'select_base_ref.py'


class CIBaseRefTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='ops-tilelang-ci-base-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self._git('init', '-b', 'main')
        self._git('config', 'user.name', 'CI base test')
        self._git('config', 'user.email', 'ci-base@example.invalid')
        self._git('config', 'commit.gpgsign', 'false')
        self._git('config', 'core.hooksPath', '')
        self.base = self._commit_file('base.txt', 'base')
        self._git('checkout', '-b', 'feature')
        self.feature_tip = self._commit_file('feature.txt', 'feature change')
        self._git('checkout', 'main')
        self.main_tip = self._commit_file('main.txt', 'target branch update')
        self._git('update-ref', 'refs/remotes/origin/main', self.main_tip)
        self._git('checkout', 'feature')
        self._git('merge', '--no-ff', 'main', '-m', 'Merge main into feature')
        self.feature_merge = self._git('rev-parse', 'HEAD')
        self._git('checkout', '-b', 'ci-merge', 'main')
        self._git('merge', '--no-ff', 'feature', '-m', 'CI merge of feature into main')
        self.ci_merge = self._git('rev-parse', 'HEAD')
        self._git('checkout', 'feature')

    def test_feature_merge_uses_target_base_instead_of_its_first_parent(self):
        self.assertEqual(self._git('rev-parse', 'HEAD^1'), self.feature_tip)
        self.assertEqual(self._select(target_branch='main'), self.main_tip)

    def test_verified_ci_merge_uses_first_parent_without_target_ref(self):
        self._git('checkout', 'ci-merge')
        self._git('update-ref', '-d', 'refs/remotes/origin/main')
        self.assertEqual(self._select(merge_sha=self.ci_merge), self.main_tip)

    def test_missing_or_invalid_context_does_not_guess_from_merge_parents(self):
        for context in ({}, {'merge_sha': self.ci_merge}, {'merge_sha': 'HEAD'}, {'target_branch': 'missing'}):
            with self.subTest(context=context):
                self.assertIsNone(self._select(**context))

    def test_mismatched_ci_sha_falls_back_to_target_base(self):
        self.assertEqual(self._select(merge_sha=self.ci_merge, target_branch='main'), self.main_tip)

    def test_explicit_override_has_priority_even_when_invalid(self):
        self._git('checkout', 'ci-merge')
        context = {'merge_sha': self.ci_merge, 'target_branch': 'main'}
        self.assertEqual(self._select(base_ref=self.base, **context), self.base)
        for base_ref in ('missing-ref', '--all'):
            with self.subTest(base_ref=base_ref):
                self.assertIsNone(self._select(base_ref=base_ref, **context))

    def test_depth_one_checkout_without_visible_parents_has_no_base(self):
        self._git('checkout', 'ci-merge')
        (self.root / '.git/shallow').write_text(self.ci_merge + '\n', encoding='ascii')
        self.assertEqual(self._git('rev-parse', '--is-shallow-repository'), 'true')
        self.assertIsNone(self._select(merge_sha=self.ci_merge))

    def test_depth_two_checkout_keeps_verified_first_parent_available(self):
        self._git('checkout', 'ci-merge')
        parents = self._git('rev-list', '--parents', '-n', '1', 'HEAD').split()[1:]
        (self.root / '.git/shallow').write_text('\n'.join(parents) + '\n', encoding='ascii')
        self.assertEqual(self._git('rev-parse', '--is-shallow-repository'), 'true')
        self.assertEqual(self._select(merge_sha=self.ci_merge), self.main_tip)

    def _git(self, *args):
        found = shutil.which('git')
        if found is None:
            self.skipTest('Git executable is required for repository history tests')
        result = subprocess.run(
            [str(Path(found).resolve()), '-C', str(self.root), *args],
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        )
        return result.stdout.strip()

    def _commit_file(self, name, content):
        (self.root / name).write_text(content + '\n', encoding='utf-8')
        self._git('add', name)
        self._git('commit', '-m', content)
        return self._git('rev-parse', 'HEAD')

    def _select(self, **context):
        arguments = [sys.executable, str(SELECTOR), '--root', str(self.root)]
        arguments.extend(f'--{key.replace("_", "-")}={value}' for key, value in context.items())
        result = subprocess.run(arguments, capture_output=True, text=True, check=False, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, '')
        self.assertRegex(result.stdout, r'\A(?:[0-9a-f]{40}|[0-9a-f]{64})?\n\Z')
        return result.stdout.strip() or None


if __name__ == '__main__':
    unittest.main()
