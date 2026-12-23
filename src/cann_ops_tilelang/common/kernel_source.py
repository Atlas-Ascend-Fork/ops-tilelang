# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Print generated device source through TileLang's process-wide Ascend callback."""

import logging
import sys
from functools import cache


@cache
def install_kernel_source_printer() -> None:
    """Register once so repeated imports cannot wrap the same callback twice."""
    import tvm_ffi
    from tilelang.ascend.callback import register_ascend_postproc

    # Keep source dumps independent of the application's root logger and formatting.
    logger = logging.Logger(__name__, level=logging.INFO)
    logger.addHandler(logging.StreamHandler(sys.stdout))

    previous = tvm_ffi.get_global_func('tilelang_callback_ascend_postproc', allow_missing=True)

    def postproc(code: str, target) -> str:
        if previous is not None:
            code = previous(code, target)
        backend = 'pto' if 'pto' in target.keys else 'ascend'
        logger.info('===== TileLang Kernel Source (%s) =====\n%s\n===== End Kernel Source =====', backend, code)
        return code

    register_ascend_postproc(postproc)
