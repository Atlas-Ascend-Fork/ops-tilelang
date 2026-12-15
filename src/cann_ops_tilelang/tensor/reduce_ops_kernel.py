# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

__all__ = [
    'get_full_tensor_1core_kernel',
    'get_full_tensor_multicore_kernel',
    'get_last_dim_longrow_nosplit_kernel',
    'get_last_dim_longrow_split_kernel',
    'get_last_dim_multirow_kernel',
    'get_last_dim_pack_r8_kernel',
    'get_last_dim_vcg_shortrow_kernel',
    'get_ors_simt_kernel',
    'get_scale_exact_r_kernel',
    'get_strided_aligned_kernel',
    'get_strided_fullslice_kernel',
    'get_strided_rowbatch_kernel',
    'get_strided_splitr_kernel',
    'get_tiny_last_dim_scalar_kernel',
]

from .impl.reduce_full import (
    get_full_tensor_1core_kernel,
    get_full_tensor_multicore_kernel,
    get_ors_simt_kernel,
    get_scale_exact_r_kernel,
)
from .impl.reduce_longrow import (
    get_last_dim_longrow_nosplit_kernel,
    get_last_dim_longrow_split_kernel,
)
from .impl.reduce_shortrow import (
    get_last_dim_multirow_kernel,
    get_last_dim_pack_r8_kernel,
    get_last_dim_vcg_shortrow_kernel,
    get_tiny_last_dim_scalar_kernel,
)
from .impl.reduce_strided import (
    get_strided_aligned_kernel,
    get_strided_fullslice_kernel,
    get_strided_rowbatch_kernel,
    get_strided_splitr_kernel,
)
