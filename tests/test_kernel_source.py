# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Exercise the real TVM callback registry in isolated processes."""

import logging
import os
import subprocess
import sys

import pytest


def _exercise_printer(existing, backend):
    import tvm_ffi
    from tilelang.ascend.callback import register_ascend_postproc
    from tvm.target import Target

    if existing:
        register_ascend_postproc(lambda code, target: code + ' // processed')

    root = logging.getLogger()
    root.setLevel(logging.ERROR)
    handlers = root.handlers.copy()
    from cann_ops_tilelang.common.kernel_source import install_kernel_source_printer

    install_kernel_source_printer()
    install_kernel_source_printer()
    assert root.level == logging.ERROR and root.handlers == handlers

    callback = tvm_ffi.get_global_func('tilelang_callback_ascend_postproc')
    # Exercise AscendC and PTO dispatch keys even on CPU-only TVM builds.
    keys = ['pto', 'ascend'] if backend == 'pto' else ['ascend']
    target = Target({'kind': 'c', 'keys': keys})
    expected = 'kernel() // processed' if existing else 'kernel()'
    assert callback('kernel()', target) == expected


@pytest.mark.parametrize(('existing', 'backend'), [(False, 'ascend'), (True, 'pto')])
def test_kernel_source_printer(existing, backend):
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(sys.path)}
    env.pop('OPS_TILELANG_PRINT_KERNEL_SOURCE', None)
    result = subprocess.run(
        [sys.executable, __file__, str(int(existing)), backend], env=env, capture_output=True, text=True, check=True
    )
    source = 'kernel() // processed' if existing else 'kernel()'
    output = f'===== TileLang Kernel Source ({backend}) =====\n{source}\n===== End Kernel Source =====\n'
    assert result.stdout.count('===== TileLang Kernel Source') == 1
    assert '===== TileLang Kernel Source' not in result.stderr
    assert result.stdout.endswith(output)


if __name__ == '__main__':
    _exercise_printer(sys.argv[1] == '1', sys.argv[2])
