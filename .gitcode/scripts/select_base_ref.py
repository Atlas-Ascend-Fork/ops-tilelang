# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT

"""Choose a verified Git base for incremental package-initializer analysis."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path


def _git(root: Path, *args: str) -> str | None:
    found = shutil.which('git')
    if found is None:
        return None
    try:
        result = subprocess.run(
            [str(Path(found).resolve()), '-C', str(root), *args],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            check=False,
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _commit(root: Path, ref: str) -> str | None:
    if not ref or ref.startswith('-'):
        return None
    return _git(root, 'rev-parse', '--verify', '--quiet', f'{ref}^{{commit}}')


def select_base_ref(root: Path, base_ref: str = '', merge_sha: str = '', target_branch: str = '') -> str | None:
    if base_ref:
        # A bad explicit override must not silently select a different base.
        return _commit(root, base_ref)
    if re.fullmatch(r'(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})', merge_sha) and _commit(root, 'HEAD') == merge_sha.lower():
        first_parent = _commit(root, 'HEAD^1')
        if first_parent and _commit(root, 'HEAD^2'):
            return first_parent
    if target_branch and not target_branch.startswith('-'):
        return _git(root, 'merge-base', 'HEAD', f'origin/{target_branch}')
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--base-ref', default='')
    parser.add_argument('--merge-sha', default='')
    parser.add_argument('--target-branch', default='')
    arguments = parser.parse_args()
    base = select_base_ref(arguments.root, arguments.base_ref, arguments.merge_sha, arguments.target_branch)
    # An empty result leaves the selector's conservative full-test fallback in place.
    sys.stdout.write((base or '') + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
