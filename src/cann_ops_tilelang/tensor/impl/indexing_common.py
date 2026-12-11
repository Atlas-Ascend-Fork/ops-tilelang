# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import logging
import math
from functools import lru_cache

import tilelang
import torch
from tilelang.backend.target import determine_target
from tvm.target import Target

from cann_ops_tilelang.config import (
    get_num_vector_cores,
    require_ascend,
    should_print_kernel_source,
)

INDEX_DTYPE_NAMES = {
    torch.int32: 'int32',
    torch.int64: 'int64',
}

NATIVE_DTYPE_NAMES = {
    torch.bfloat16: 'bfloat16',
    torch.float32: 'float32',
    torch.float16: 'float16',
    torch.int32: 'int32',
    torch.int64: 'int64',
    torch.int16: 'int16',
    torch.int8: 'int8',
    torch.uint8: 'uint8',
}

ACCUM_DTYPE_NAMES = {
    torch.float32: 'float32',
    torch.bfloat16: 'bfloat16',
    torch.float16: 'float16',
    torch.int32: 'int32',
    torch.int64: 'int64',
}

FLOAT_ACCUM_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
INT_ACCUM_DTYPES = (torch.int32, torch.int64)

INDEX_SELECT_DTYPES = (
    torch.bfloat16,
    torch.float32,
    torch.float16,
    torch.int32,
    torch.int64,
    torch.int16,
    torch.int8,
    torch.uint8,
    torch.bool,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
)

RAW_DTYPE_INFO = {
    torch.bool: (torch.int8, 'int8', 1),
    torch.int8: (torch.int8, 'int8', 1),
    torch.uint8: (torch.int8, 'int8', 1),
    torch.float8_e4m3fn: (torch.int8, 'int8', 1),
    torch.float8_e5m2: (torch.int8, 'int8', 1),
    torch.int16: (torch.int16, 'int16', 2),
    torch.float16: (torch.int16, 'int16', 2),
    torch.bfloat16: (torch.int16, 'int16', 2),
    torch.int32: (torch.int32, 'int32', 4),
    torch.float32: (torch.int32, 'int32', 4),
    torch.int64: (torch.int64, 'int64', 8),
    torch.float64: (torch.int64, 'int64', 8),
}

PTO_SIMT_LOCAL_DTYPES = (
    'float16',
    'bfloat16',
    'float32',
    'int8',
    'uint8',
    'int32',
    'uint32',
)

MAGIC_LIMIT = 1 << 30
INT32_LIMIT = 1 << 31


def _target_has_pto(target) -> bool:
    if getattr(getattr(target, 'kind', None), 'name', None) == 'pto':
        return True
    keys = target.keys
    if isinstance(keys, str):
        keys = (keys,)
    return any(str(key) == 'pto' for key in keys)


def is_pto_target() -> bool:
    current = Target.current(allow_none=True)
    if current is not None:
        return _target_has_pto(current)
    raw = tilelang.env.get_default_target()
    if raw is None or (isinstance(raw, str) and raw.strip().lower() == 'auto'):
        return False
    if isinstance(raw, str) and raw.strip().lower() == 'pto':
        return True
    return _target_has_pto(determine_target(raw, return_object=True))


def is_32b_aligned(tensor: torch.Tensor) -> bool:
    if (tensor.data_ptr() & 31) != 0:
        return False
    return tensor.storage_offset() == 0 or not torch.npu.is_current_stream_capturing()


_PLAIN_NPU_FORMATS = frozenset((0, 2, 30, 35, 47))


def log_kernel_source(compiled) -> None:
    if should_print_kernel_source():
        logging.getLogger(__name__).info('%s', compiled.get_kernel_source())


def device_vector_cores(device: torch.device) -> int:
    index = device.index
    if index is None or index == torch.npu.current_device():
        return get_num_vector_cores()
    return get_num_vector_cores(index)


def normalize_dim(dim: int, ndim: int) -> int:
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise TypeError('dim must be a Python int')
    if ndim == 0:
        if dim in (0, -1):
            return 0
        raise IndexError(f'dim={dim} out of range for 0D tensor')
    if dim < -ndim or dim >= ndim:
        raise IndexError(f'dim={dim} out of range [{-ndim}, {ndim - 1}]')
    return dim + ndim if dim < 0 else dim


@lru_cache(maxsize=256)
def magic_div(divisor: int) -> tuple[int, int]:
    bit_len = (divisor - 1).bit_length()
    shift = 30 + bit_len
    multiplier = ((1 << shift) + divisor - 1) // divisor
    return multiplier, shift


def view_raw(tensor: torch.Tensor, raw_torch_dtype: torch.dtype) -> torch.Tensor:
    if tensor.dtype is raw_torch_dtype:
        return tensor
    if tensor.dtype is torch.bool:
        return tensor.view(torch.uint8).view(raw_torch_dtype)
    return tensor.view(raw_torch_dtype)


def _canonical_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    return tuple(strides)


def view_as_int8(tensor: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    base = tensor.view(torch.uint8) if tensor.dtype is torch.bool else tensor
    if base.numel() == 0:
        byte_shape = (*shape[:-1], shape[-1] * base.element_size())
        return torch.empty(byte_shape, dtype=torch.int8, device=base.device)
    norm = torch.as_strided(base, shape, _canonical_strides(shape), base.storage_offset())
    return norm.view(torch.int8)


def validate_npu_tensor(tensor: torch.Tensor, name: str, *, contiguous: bool = True) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f'{name} must be a torch.Tensor')
    if tensor.device.type != 'npu':
        raise ValueError(f'{name} must be on an NPU device')
    if tensor.layout != torch.strided:
        raise ValueError(f'{name} must use torch.strided layout')
    if contiguous and not tensor.is_contiguous():
        raise ValueError(f'{name} must be contiguous')


def validate_npu_formats(named_tensors: tuple[tuple[str, torch.Tensor], ...]) -> None:
    npu_ops = getattr(torch.ops, 'npu', None)
    get_fmt = getattr(npu_ops, 'get_npu_format', None)
    if get_fmt is None:
        import torch_npu

        get_fmt = torch_npu.get_npu_format
    for name, tensor in named_tensors:
        fmt = int(get_fmt(tensor))
        if fmt not in _PLAIN_NPU_FORMATS:
            raise ValueError(
                f'{name} uses unsupported NPU physical format ({fmt}); '
                'convert to ND via torch_npu.npu_format_cast(tensor, 2) first'
            )


def validate_same_device(tensors: tuple[torch.Tensor, ...]) -> torch.device:
    device = tensors[0].device
    for tensor in tensors[1:]:
        if tensor.device != device:
            raise ValueError('all input tensors must be on the same NPU device')
    return device


def validate_index_dtype(index: torch.Tensor) -> str:
    name = INDEX_DTYPE_NAMES.get(index.dtype)
    if name is None:
        raise TypeError(f'index must be int32 or int64, got {index.dtype}')
    return name


def _unimodular_kernel_solve(coeffs: list[int], rhs: int) -> tuple[list[int] | None, list[list[int]]]:
    k = len(coeffs)
    s = list(coeffs)
    u = [[1 if i == j else 0 for j in range(k)] for i in range(k)]
    while True:
        nz = [(abs(s[j]), j) for j in range(k) if s[j] != 0]
        if len(nz) <= 1:
            break
        nz.sort()
        _, p = nz[0]
        sp = s[p]
        for _, j in nz[1:]:
            q = s[j] // sp
            s[j] -= q * sp
            for row in range(k):
                u[row][j] -= q * u[row][p]
    piv = next(j for j in range(k) if s[j] != 0)
    g = s[piv]
    if rhs % g != 0:
        return None, []
    scale = rhs // g
    x0 = [u[row][piv] * scale for row in range(k)]
    basis = [[u[row][j] for row in range(k)] for j in range(k) if j != piv]
    return x0, basis


def _rat_norm(num: int, den: int) -> tuple[int, int]:
    if num == 0:
        return 0, 1
    if den < 0:
        num, den = -num, -den
    g = math.gcd(abs(num), den)
    return num // g, den // g


def _rat_add(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return _rat_norm(a[0] * b[1] + b[0] * a[1], a[1] * b[1])


def _rat_sub(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return _rat_norm(a[0] * b[1] - b[0] * a[1], a[1] * b[1])


def _rat_mul(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return _rat_norm(a[0] * b[0], a[1] * b[1])


def _rat_div(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return _rat_norm(a[0] * b[1], a[1] * b[0])


def _round_rat(val: tuple[int, int]) -> int:
    n, d = val
    return (2 * n + d) // (2 * d) if n >= 0 else -((-2 * n + d) // (2 * d))


def _rat_floor(val: tuple[int, int]) -> int:
    return val[0] // val[1]


def _rat_ceil(val: tuple[int, int]) -> int:
    return -((-val[0]) // val[1])


def _rat_sqrt_ceil(val: tuple[int, int]) -> tuple[int, int]:
    num, den = val
    if num <= 0:
        return 0, 1
    scale = 1024
    target = _ceil_div(num * scale * scale, den)
    root = math.isqrt(target)
    if root * root < target:
        root += 1
    return _rat_norm(root, scale)


def _gram_schmidt(
    basis: list[list[int]],
    inv_b2: list[tuple[int, int]],
) -> tuple[list[list[tuple[int, int]]], list[list[tuple[int, int]]], list[tuple[int, int]]]:
    r, k = len(basis), len(inv_b2)
    bstar: list[list[tuple[int, int]]] = []
    mu = [[(0, 1)] * r for _ in range(r)]
    norms = [(0, 1)] * r
    for i in range(r):
        vec = [(x, 1) for x in basis[i]]
        for j in range(i):
            dot_ij = (0, 1)
            for t in range(k):
                term = _rat_mul((basis[i][t], 1), _rat_mul(bstar[j][t], inv_b2[t]))
                dot_ij = _rat_add(dot_ij, term)
            coef = _rat_div(dot_ij, norms[j])
            mu[i][j] = coef
            for t in range(k):
                vec[t] = _rat_sub(vec[t], _rat_mul(coef, bstar[j][t]))
        bstar.append(vec)
        norm_i = (0, 1)
        for t in range(k):
            norm_i = _rat_add(norm_i, _rat_mul(_rat_mul(vec[t], vec[t]), inv_b2[t]))
        norms[i] = norm_i
    return bstar, mu, norms


def _lll_swap(
    cur: list[list[int]],
    bstar: list[list[tuple[int, int]]],
    mu: list[list[tuple[int, int]]],
    norms: list[tuple[int, int]],
    idx: int,
) -> None:
    cur[idx], cur[idx - 1] = cur[idx - 1], cur[idx]
    m_val = mu[idx][idx - 1]
    b_prev, b_curr = norms[idx - 1], norms[idx]
    b_new_prev = _rat_add(b_curr, _rat_mul(_rat_mul(m_val, m_val), b_prev))
    mu_new = _rat_div(_rat_mul(m_val, b_prev), b_new_prev)
    norms[idx - 1] = b_new_prev
    norms[idx] = _rat_div(_rat_mul(b_prev, b_curr), b_new_prev)
    old_prev, old_curr = bstar[idx - 1], bstar[idx]
    new_prev = [_rat_add(c, _rat_mul(m_val, p)) for p, c in zip(old_prev, old_curr, strict=True)]
    bstar[idx - 1] = new_prev
    bstar[idx] = [_rat_sub(p, _rat_mul(mu_new, np)) for p, np in zip(old_prev, new_prev, strict=True)]
    mu[idx][idx - 1] = mu_new
    for j in range(idx - 1):
        mu[idx - 1][j], mu[idx][j] = mu[idx][j], mu[idx - 1][j]
    for row in range(idx + 1, len(cur)):
        t1, t2 = mu[row][idx - 1], mu[row][idx]
        new_t2 = _rat_sub(t1, _rat_mul(m_val, t2))
        mu[row][idx - 1] = _rat_add(t2, _rat_mul(mu_new, new_t2))
        mu[row][idx] = new_t2


def _lll_reduce(
    basis: list[list[int]],
    inv_b2: list[tuple[int, int]],
) -> tuple[list[list[int]], list[list[tuple[int, int]]], list[list[tuple[int, int]]], list[tuple[int, int]]]:
    cur = [list(v) for v in basis]
    r = len(cur)
    bstar, mu, norms = _gram_schmidt(cur, inv_b2)
    idx = 1
    while idx < r:
        for j in range(idx - 1, -1, -1):
            q = _round_rat(mu[idx][j])
            if q == 0:
                continue
            cur[idx] = [a - q * b for a, b in zip(cur[idx], cur[j], strict=True)]
            mu[idx][j] = _rat_sub(mu[idx][j], (q, 1))
            for m in range(j):
                mu[idx][m] = _rat_sub(mu[idx][m], _rat_mul((q, 1), mu[j][m]))
        m_prev = mu[idx][idx - 1]
        lovasz = _rat_mul(_rat_sub((3, 4), _rat_mul(m_prev, m_prev)), norms[idx - 1])
        if norms[idx][0] * lovasz[1] >= lovasz[0] * norms[idx][1]:
            idx += 1
        else:
            _lll_swap(cur, bstar, mu, norms, idx)
            idx = max(idx - 1, 1)
    return cur, bstar, mu, norms


def _vec_in_box(vec: list[int], bounds: list[int]) -> bool:
    return all(abs(v) <= b for v, b in zip(vec, bounds, strict=True))


def _exact_lvl_bounds(rem: tuple[int, int], norm_l: tuple[int, int], shift: tuple[int, int]) -> tuple[int, int]:
    p, q = shift
    num = rem[0] * norm_l[1] * q * q
    den = rem[1] * norm_l[0]
    rad = math.isqrt(num // den)
    return -((p + rad) // q), (-p + rad) // q


def _zigzag_range(lo: int, hi: int, center: int):
    mid = min(max(center, lo), hi)
    yield mid
    step = 1
    while mid - step >= lo or mid + step <= hi:
        if mid + step <= hi:
            yield mid + step
        if mid - step >= lo:
            yield mid - step
        step += 1


def _cs_tails(
    bstar: list[list[tuple[int, int]]],
    norms: list[tuple[int, int]],
) -> list[list[tuple[int, int]]]:
    r = len(bstar)
    k = len(bstar[0])
    tails = [[(0, 1)] * k for _ in range(r)]
    for lvl in range(1, r):
        prev = tails[lvl - 1]
        vec = bstar[lvl - 1]
        n_prev = norms[lvl - 1]
        tails[lvl] = [_rat_add(prev[i], _rat_div(_rat_mul(vec[i], vec[i]), n_prev)) for i in range(k)]
    return tails


def _tighten_lvl_bounds(
    bounds: tuple[int, int],
    rem: tuple[int, int],
    fixed: list[tuple[int, int]],
    lvl_data: tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]], tuple[int, int]],
) -> tuple[int, int]:
    lo, hi = bounds
    b_lvl, cs_lvl, half, shift = lvl_data
    for fx, bv, cs_v, hf in zip(fixed, b_lvl, cs_lvl, half, strict=True):
        if bv[0] == 0:
            continue
        bound = _rat_add(hf, _rat_sqrt_ceil(_rat_mul(rem, cs_v)))
        lo_r = _rat_sub(_rat_div(_rat_sub((-bound[0], bound[1]), fx), bv), shift)
        hi_r = _rat_sub(_rat_div(_rat_sub(bound, fx), bv), shift)
        if bv[0] < 0:
            lo_r, hi_r = hi_r, lo_r
        lo = max(lo, _rat_ceil(lo_r))
        hi = min(hi, _rat_floor(hi_r))
        if lo > hi:
            return lo, hi
    return lo, hi


def _cs_prune(
    next_fixed: list[tuple[int, int]],
    rem_next: tuple[int, int],
    cs_lvl: list[tuple[int, int]],
    half: list[tuple[int, int]],
) -> bool:
    for fx, cs_v, hf in zip(next_fixed, cs_lvl, half, strict=True):
        abs_fx = (abs(fx[0]), fx[1])
        if abs_fx[0] * hf[1] <= hf[0] * abs_fx[1]:
            continue
        exc = _rat_sub(abs_fx, hf)
        exc2 = _rat_mul(exc, exc)
        rhs = _rat_mul(rem_next, cs_v)
        if exc2[0] * rhs[1] > rhs[0] * exc2[1]:
            return True
    return False


def _int_rref(rows: list[list[int]], k: int) -> tuple[list[list[int]], list[int]]:
    mat = [list(r) for r in rows]
    m = len(mat)
    pivots: list[int] = []
    p_row = 0
    for col in range(k):
        if p_row >= m:
            break
        hit = next((i for i in range(p_row, m) if mat[i][col] != 0), -1)
        if hit < 0:
            continue
        mat[p_row], mat[hit] = mat[hit], mat[p_row]
        piv = mat[p_row]
        pv = piv[col]
        for i in range(m):
            if i == p_row or mat[i][col] == 0:
                continue
            iv = mat[i][col]
            g = math.gcd(abs(pv), abs(iv))
            fi, fp = pv // g, iv // g
            row_i = [fi * a - fp * b for a, b in zip(mat[i], piv, strict=True)]
            rg = math.gcd(*row_i)
            mat[i] = [v // rg for v in row_i] if rg > 1 else row_i
        pivots.append(col)
        p_row += 1
    return mat, pivots


def _nullspace_rows(rows: list[list[int]], k: int) -> list[list[int]]:
    mat, pivots = _int_rref(rows, k)
    piv_set = set(pivots)
    null_rows: list[list[int]] = []
    for f_col in range(k):
        if f_col in piv_set:
            continue
        scale = 1
        for r_idx, p_col in enumerate(pivots):
            if mat[r_idx][f_col] != 0:
                scale = math.lcm(scale, abs(mat[r_idx][p_col]))
        vec = [0] * k
        vec[f_col] = scale
        for r_idx, p_col in enumerate(pivots):
            if mat[r_idx][f_col] != 0:
                vec[p_col] = -(mat[r_idx][f_col] * scale) // mat[r_idx][p_col]
        rg = math.gcd(*vec)
        null_rows.append([v // rg for v in vec] if rg > 1 else vec)
    return null_rows


def _vec_box_bounds(vec: list[int], box_lo: list[int], box_hi: list[int]) -> tuple[int, int]:
    lo_sum = 0
    hi_sum = 0
    for v, bl, bh in zip(vec, box_lo, box_hi, strict=True):
        if v >= 0:
            lo_sum += v * bl
            hi_sum += v * bh
        else:
            lo_sum += v * bh
            hi_sum += v * bl
    return lo_sum, hi_sum


def _tighten_by_null(
    bounds: tuple[int, int],
    null_meta: list[tuple[list[int], int, int]],
    base_int: list[int],
    b_lvl: list[int],
) -> tuple[int, int]:
    lo, hi = bounds
    for vec, l_sum, u_sum in null_meta:
        cur = sum(v * b for v, b in zip(vec, base_int, strict=True))
        step = sum(v * b for v, b in zip(vec, b_lvl, strict=True))
        if step == 0:
            if cur < l_sum or cur > u_sum:
                return 1, 0
            continue
        if step > 0:
            lo = max(lo, _ceil_div(l_sum - cur, step))
            hi = min(hi, (u_sum - cur) // step)
        else:
            lo = max(lo, _ceil_div(cur - u_sum, -step))
            hi = min(hi, (cur - l_sum) // (-step))
        if lo > hi:
            return lo, hi
    return lo, hi


def _certify_farkas(
    null_meta: list[tuple[list[int], int, int]],
    res: list[float],
    scales: list[float],
    base_int: list[int],
    box_bounds: tuple[list[int], list[int]],
) -> bool:
    raw_y = [rv / sc for rv, sc in zip(res, scales, strict=True)]
    max_y = max(abs(yv) for yv in raw_y)
    if max_y <= 0.0 or not math.isfinite(max_y):
        return False
    mult = 1_000_000.0 / max_y
    y_int = [round(yv * mult) for yv in raw_y]
    k = len(base_int)
    comb = [sum(y_int[r] * null_meta[r][0][i] for r in range(len(y_int))) for i in range(k)]
    l_sum, u_sum = _vec_box_bounds(comb, box_bounds[0], box_bounds[1])
    cur = sum(c * bv for c, bv in zip(comb, base_int, strict=True))
    return cur < l_sum or cur > u_sum


def _build_farkas_system(
    null_meta: list[tuple[list[int], int, int]],
    base_int: list[int],
    box_bounds: tuple[list[int], list[int]],
) -> tuple[list[float], list[list[float]], list[float]] | bool:
    box_lo, box_hi = box_bounds
    widths = [hi - lo for lo, hi in zip(box_lo, box_hi, strict=True)]
    scales: list[float] = []
    a_f: list[list[float]] = []
    b_f: list[float] = []
    for row, l_sum, u_sum in null_meta:
        cur = sum(v * bv for v, bv in zip(row, base_int, strict=True))
        if cur < l_sum or cur > u_sum:
            return True
        if cur.bit_length() > 500 or any((v * w).bit_length() > 500 for v, w in zip(row, widths, strict=True)):
            return False
        a_u = [float(v * w) for v, w in zip(row, widths, strict=True)]
        norm = math.sqrt(sum(av * av for av in a_u))
        if norm <= 0.0 or not math.isfinite(norm):
            return False
        b_u = float(cur - sum(v * lo for v, lo in zip(row, box_lo, strict=True)))
        scales.append(norm)
        a_f.append([av / norm for av in a_u])
        b_f.append(b_u / norm)
    return scales, a_f, b_f


def _farkas_infeasible(
    null_meta: list[tuple[list[int], int, int]],
    base_int: list[int],
    box_bounds: tuple[list[int], list[int]],
) -> bool:
    p = len(null_meta)
    if p <= 1:
        return False
    built = _build_farkas_system(null_meta, base_int, box_bounds)
    if isinstance(built, bool):
        return built
    scales, a_f, b_f = built
    k = len(base_int)
    u = [0.5] * k
    step = 1.0 / p
    for _ in range(32):
        res = [sum(a_f[r][i] * u[i] for i in range(k)) - b_f[r] for r in range(p)]
        r2 = sum(rv * rv for rv in res)
        if r2 <= 1e-18 or not math.isfinite(r2):
            return False
        grad = [sum(res[r] * a_f[r][i] for r in range(p)) for i in range(k)]
        sep = sum(min(0.0, g) for g in grad) - sum(res[r] * b_f[r] for r in range(p))
        if sep > 0.0 and _certify_farkas(null_meta, res, scales, base_int, box_bounds):
            return True
        u = [min(1.0, max(0.0, ui - step * gi)) for ui, gi in zip(u, grad, strict=True)]
    return False


def _check_lvl0(
    box_bounds: tuple[list[int], list[int]],
    base_int: list[int],
    b0_vec: list[int],
    sym_break: bool,
    any_nz: bool,
) -> bool:
    box_lo, box_hi = box_bounds
    lo: int | None = 0 if sym_break and not any_nz else None
    hi: int | None = None
    for base, bl, bh, step in zip(base_int, box_lo, box_hi, b0_vec, strict=True):
        if step == 0:
            if base < bl or base > bh:
                return False
            continue
        if step > 0:
            c_lo, c_hi = _ceil_div(bl - base, step), (bh - base) // step
        else:
            c_lo, c_hi = _ceil_div(base - bh, -step), (base - bl) // (-step)
        lo = c_lo if lo is None else max(lo, c_lo)
        hi = c_hi if hi is None else min(hi, c_hi)
        if lo > hi:
            return False
    return any_nz or not sym_break or lo != 0 or hi != 0


def _lvl_search_bounds(
    lvl: int,
    rem: tuple[int, int],
    state: tuple[list[int], list[tuple[int, int]], list[int], bool],
    ctx: tuple,
) -> tuple[int, int, tuple[int, int]]:
    coeffs, fixed, base_int, any_nz = state
    basis, bstar, mu, norms, alpha, tails, half, null_meta, box_bounds, sym_break = ctx
    shift = alpha[lvl]
    for j in range(lvl + 1, len(basis)):
        shift = _rat_add(shift, _rat_mul(mu[j][lvl], (coeffs[j], 1)))
    lo, hi = _exact_lvl_bounds(rem, norms[lvl], shift)
    lo, hi = _tighten_lvl_bounds((lo, hi), rem, fixed, (bstar[lvl], tails[lvl], half, shift))
    lo, hi = _tighten_by_null((lo, hi), null_meta[lvl - 1], base_int, basis[lvl])
    if sym_break and not any_nz and lo < 0:
        lo = 0
    if lo <= hi and hi - lo >= 2 and _farkas_infeasible(null_meta[lvl], base_int, box_bounds):
        return 1, 0, shift
    return lo, hi, shift


def _enum_step(
    lvl: int,
    partial: tuple[int, int],
    fixed: list[tuple[int, int]],
    base_int: list[int],
    any_nz: bool,
    coeffs: list[int],
    r2: tuple[int, int],
    ctx: tuple,
) -> bool:
    basis, bstar, _, norms, _, tails, _, _, box_bounds, sym_break = ctx
    if lvl == 0:
        return _check_lvl0(box_bounds, base_int, basis[0], sym_break, any_nz)
    rem = _rat_sub(r2, partial)
    if rem[0] < 0:
        return False
    lo, hi, shift = _lvl_search_bounds(lvl, rem, (coeffs, fixed, base_int, any_nz), ctx)
    if lo > hi:
        return False
    center = _round_rat((-shift[0], shift[1]))
    for val in _zigzag_range(lo, hi, center):
        diff = _rat_add((val, 1), shift)
        nxt = _rat_add(partial, _rat_mul(_rat_mul(diff, diff), norms[lvl]))
        rem_nxt = _rat_sub(r2, nxt)
        if rem_nxt[0] < 0:
            continue
        nxt_fixed = [_rat_add(fx, _rat_mul(diff, bv)) for fx, bv in zip(fixed, bstar[lvl], strict=True)]
        if _cs_prune(nxt_fixed, rem_nxt, tails[lvl], ctx[6]):
            continue
        nxt_base = [bi + val * bvi for bi, bvi in zip(base_int, basis[lvl], strict=True)]
        coeffs[lvl] = val
        if _enum_step(lvl - 1, nxt, nxt_fixed, nxt_base, any_nz or val != 0, coeffs, r2, ctx):
            return True
    coeffs[lvl] = 0
    return False


def _search_enum_box(
    lat: tuple[list[list[int]], list[list[tuple[int, int]]], list[list[tuple[int, int]]], list[tuple[int, int]]],
    box: tuple[list[int], list[int], list[int], list[tuple[int, int]]],
    r2: tuple[int, int],
    proj: tuple[list[tuple[int, int]], tuple[int, int], list[tuple[int, int]]],
    *,
    sym_break: bool,
) -> bool:
    basis, bstar, mu, norms = lat
    x0, box_lo, box_hi, half = box
    alpha, perp, w_perp = proj
    if perp[0] * r2[1] > r2[0] * perp[1]:
        return False
    r, k = len(basis), len(x0)
    coeffs = [0] * r
    tails = _cs_tails(bstar, norms)
    box_bounds = (box_lo, box_hi)
    null_meta = [
        [(vec, *_vec_box_bounds(vec, box_lo, box_hi)) for vec in _nullspace_rows(basis[: m + 1], k)] for m in range(r)
    ]
    ctx = (basis, bstar, mu, norms, alpha, tails, half, null_meta, box_bounds, sym_break)
    return _enum_step(r - 1, perp, w_perp, x0, False, coeffs, r2, ctx)


def _has_lattice_overlap(dims: list[tuple[int, int]]) -> bool:
    if math.prod(sz for _, sz in dims) > 1 + sum((sz - 1) * st for st, sz in dims):
        return True
    g = math.gcd(*(st for st, _ in dims))
    strides = [st // g for st, _ in dims]
    bounds = [sz - 1 for _, sz in dims]
    inv_b2 = [(1, b * b) for b in bounds]
    _, basis = _unimodular_kernel_solve(strides, 0)
    if any(_vec_in_box(vec, bounds) for vec in basis):
        return True
    reduced, bstar, mu, norms = _lll_reduce(basis, inv_b2)
    if any(_vec_in_box(vec, bounds) for vec in reduced):
        return True
    k = len(bounds)
    box = ([0] * k, [-b for b in bounds], bounds, [(b, 1) for b in bounds])
    proj = ([(0, 1)] * len(reduced), (0, 1), [(0, 1)] * k)
    return _search_enum_box((reduced, bstar, mu, norms), box, (k, 1), proj, sym_break=True)


def _pair_overlaps(d0: tuple[int, int], d1: tuple[int, int]) -> bool:
    s0, n0 = d0
    s1, n1 = d1
    g = math.gcd(s0, s1)
    return (s1 // g) < n0 and (s0 // g) < n1


def _peel_disjoint_dim(dims: list[tuple[int, int]]) -> int | None:
    max_rest = sum((sz - 1) * st for st, sz in dims[:-1])
    if dims[-1][0] > max_rest:
        return len(dims) - 1
    for i, (st, sz) in enumerate(dims):
        g_other = math.gcd(*(s for j, (s, _) in enumerate(dims) if j != i))
        step_order = g_other // math.gcd(g_other, st)
        if sz <= step_order:
            return i
    return None


def _has_any_pair_overlap(dims: list[tuple[int, int]]) -> bool:
    for i, d0 in enumerate(dims):
        for d1 in dims[slice(i + 1, None)]:
            if _pair_overlaps(d0, d1):
                return True
    return False


def _has_internal_overlap(tensor: torch.Tensor) -> bool:
    numel = int(tensor.numel())
    if numel <= 1 or tensor.is_contiguous():
        return False
    dims = [(int(st), int(sz)) for sz, st in zip(tensor.shape, tensor.stride(), strict=True) if sz > 1]
    if any(st <= 0 for st, _ in dims):
        return True
    dims.sort(key=lambda item: item[0])
    while len(dims) > 2:
        peel = _peel_disjoint_dim(dims)
        if peel is None:
            break
        dims.pop(peel)
    if len(dims) <= 1:
        return False
    if len(dims) == 2:
        return _pair_overlaps(dims[0], dims[1])
    if _has_any_pair_overlap(dims):
        return True
    return _has_lattice_overlap(dims)


def validate_no_internal_overlap(tensor: torch.Tensor) -> None:
    if _has_internal_overlap(tensor):
        raise ValueError('in-place target must not have overlapping internal storage')


def _byte_dims(tensor: torch.Tensor) -> list[tuple[int, int]]:
    elem_size = tensor.element_size()
    return [(int(st) * elem_size, int(sz)) for sz, st in zip(tensor.shape, tensor.stride(), strict=True) if sz > 1]


def _span_bytes(elem_size: int, dims: list[tuple[int, int]]) -> int:
    total = elem_size
    for st, sz in dims:
        if st > 0:
            total += (sz - 1) * st
    return total


def _ring_disjoint(
    t_info: tuple[int, int, list[tuple[int, int]]],
    o_info: tuple[int, int, list[tuple[int, int]]],
    mod: int,
) -> bool:
    t_off, t_es, t_dims = t_info
    o_off, o_es, o_dims = o_info
    t_in = _span_bytes(t_es, [(st, sz) for st, sz in t_dims if st % mod != 0])
    o_in = _span_bytes(o_es, [(st, sz) for st, sz in o_dims if st % mod != 0])
    if t_in + o_in > mod:
        return False
    delta = (o_off - t_off) % mod
    return delta >= t_in and (mod - delta) >= o_in


def _split_mod_iff(
    t_info: tuple[int, int, list[tuple[int, int]]],
    o_info: tuple[int, int, list[tuple[int, int]]],
    mod: int,
) -> (
    tuple[
        tuple[int, int, list[tuple[int, int]]],
        tuple[int, int, list[tuple[int, int]]],
        tuple[int, int, list[tuple[int, int]]],
        tuple[int, int, list[tuple[int, int]]],
    ]
    | None
):
    t_off, t_es, t_dims = t_info
    o_off, o_es, o_dims = o_info
    t_sub = [(st, sz) for st, sz in t_dims if st % mod != 0]
    o_sub = [(st, sz) for st, sz in o_dims if st % mod != 0]
    t_hi = [(st // mod, sz) for st, sz in t_dims if st % mod == 0]
    o_hi = [(st // mod, sz) for st, sz in o_dims if st % mod == 0]
    if not t_hi and not o_hi:
        return None
    if not t_sub and not o_sub and mod <= 1:
        return None
    t_in = _span_bytes(t_es, t_sub)
    o_in = _span_bytes(o_es, o_sub)
    d_t = (o_off - t_off) % mod
    if t_in <= mod and d_t + o_in <= mod:
        q_o = (o_off - t_off) // mod
        return (0, t_es, t_sub), (d_t, o_es, o_sub), (0, 1, t_hi), (q_o, 1, o_hi)
    d_o = (t_off - o_off) % mod
    if o_in <= mod and d_o + t_in <= mod:
        q_t = (t_off - o_off) // mod
        return (d_o, t_es, t_sub), (0, o_es, o_sub), (q_t, 1, t_hi), (0, 1, o_hi)
    return None


def _ceil_div(a: int, b: int) -> int:
    return -((-a) // b)


def _min_mod_affine(n: int, a: int, b: int, m: int) -> int:
    a %= m
    b %= m
    best = b
    while n > 1 and a > 0:
        best = min(best, b)
        if 2 * a > m:
            b = (a * (n - 1) + b) % m
            a = m - a
            best = min(best, b)
            continue
        wraps = (b + a * (n - 1)) // m
        if wraps == 0:
            break
        b = (b - m) % a
        m, a, n = a, (-m) % a, wraps
    return min(best, b)


def _range_hits(lo: int, hi: int, st: int, nt: int) -> bool:
    return max(0, _ceil_div(lo, st)) <= min(nt - 1, hi // st)


def _disjoint_1d(
    t_info: tuple[int, int, list[tuple[int, int]]],
    o_info: tuple[int, int, list[tuple[int, int]]],
) -> bool:
    t_off, t_es, t_dims = t_info
    o_off, o_es, o_dims = o_info
    t_pos = [(st, sz) for st, sz in t_dims if st > 0]
    o_pos = [(st, sz) for st, sz in o_dims if st > 0]
    if len(t_pos) != 1 or len(o_pos) != 1:
        return False
    s_t, n_t = t_pos[0]
    s_o, n_o = o_pos[0]
    lo = o_off - t_off - t_es + 1
    hi = o_off - t_off + o_es - 1
    width = hi - lo
    if width >= s_o:
        return not _range_hits(lo, hi + (n_o - 1) * s_o, s_t, n_t)
    if _range_hits(lo, hi, s_t, n_t):
        return False
    if n_o > 1 and _range_hits(lo + (n_o - 1) * s_o, hi + (n_o - 1) * s_o, s_t, n_t):
        return False
    if n_o <= 2:
        return True
    i_lo = max(0, _ceil_div(lo + s_o, s_t))
    i_hi = min(n_t - 1, (hi + (n_o - 2) * s_o) // s_t)
    if i_lo > i_hi:
        return True
    return _min_mod_affine(i_hi - i_lo + 1, s_t, i_lo * s_t - lo, s_o) > width


def _collapse_contiguous_dims(
    info: tuple[int, int, list[tuple[int, int]]],
) -> tuple[int, int, list[tuple[int, int]]]:
    off, es, dims = info
    if any(st < 0 for st, _ in dims):
        return off, es, dims
    rem = sorted(((st, sz) for st, sz in dims if st > 0 and sz > 1), key=lambda item: item[0])
    out: list[tuple[int, int]] = []
    for st, sz in rem:
        if st == es:
            es *= sz
            continue
        merged = False
        for i, (ps, pn) in enumerate(out):
            if st == ps * pn:
                out[i] = (ps, pn * sz)
                merged = True
                break
        if not merged:
            out.append((st, sz))
    return off, es, out


def _candidate_moduli(pos_strides: list[int]) -> list[int]:
    mods = list(pos_strides)
    pref = pos_strides[0]
    for st in pos_strides[1:]:
        pref = math.gcd(pref, st)
        mods.append(pref)
    pairs: list[int] = []
    for i, sa in enumerate(pos_strides):
        for sb in pos_strides[slice(i + 1, None)]:
            pairs.append(math.gcd(sa, sb))
    mods.extend(pairs)
    for g in dict.fromkeys(pairs):
        for st in pos_strides:
            mods.append(math.gcd(g, st))
    return sorted({m for m in mods if m > 0}, reverse=True)


def _outer_box_1d(
    info: tuple[int, int, list[tuple[int, int]]],
) -> tuple[int, int, list[tuple[int, int]]]:
    off, es, dims = info
    pos = [(st, sz) for st, sz in dims if st > 0]
    if not pos:
        return off, es, [(1, 1)]
    outer_idx = max(range(len(pos)), key=lambda i: pos[i][0])
    outer = pos.pop(outer_idx)
    return off, _span_bytes(es, pos), [outer]


def _weighted_dot(
    vec_a: list[tuple[int, int]],
    vec_b: list[tuple[int, int]],
    inv_b2: list[tuple[int, int]],
) -> tuple[int, int]:
    acc = (0, 1)
    for va, vb, w in zip(vec_a, vec_b, inv_b2, strict=True):
        acc = _rat_add(acc, _rat_mul(_rat_mul(va, vb), w))
    return acc


def _babai_and_project(
    x0: list[int],
    basis: list[list[int]],
    bstar: list[list[tuple[int, int]]],
    norms: list[tuple[int, int]],
    inv_b2: list[tuple[int, int]],
    lims: list[int],
) -> tuple[list[int], list[tuple[int, int]] | None, tuple[int, int], list[tuple[int, int]]]:
    r = len(basis)
    w_vec = [_rat_norm(2 * x - lim, 2) for x, lim in zip(x0, lims, strict=True)]
    for j in range(r - 1, -1, -1):
        q = _round_rat(_rat_div(_weighted_dot(w_vec, bstar[j], inv_b2), norms[j]))
        if q != 0:
            x0 = [x - q * b for x, b in zip(x0, basis[j], strict=True)]
            w_vec = [_rat_norm(2 * x - lim, 2) for x, lim in zip(x0, lims, strict=True)]
    if all(0 <= x <= lim for x, lim in zip(x0, lims, strict=True)):
        return x0, None, (0, 1), []
    alpha: list[tuple[int, int]] = []
    w_perp = list(w_vec)
    for j in range(r):
        coef = _rat_div(_weighted_dot(w_vec, bstar[j], inv_b2), norms[j])
        alpha.append(coef)
        for t, bv in enumerate(bstar[j]):
            w_perp[t] = _rat_sub(w_perp[t], _rat_mul(coef, bv))
    perp = _weighted_dot(w_perp, w_perp, inv_b2)
    return x0, alpha, perp, w_perp


def _build_affine_system(
    t_info: tuple[int, int, list[tuple[int, int]]],
    o_info: tuple[int, int, list[tuple[int, int]]],
) -> tuple[list[int], list[int], int] | bool:
    t_off, t_es, t_dims = t_info
    o_off, o_es, o_dims = o_info
    t_pos = [(st, sz) for st, sz in t_dims if st > 0 and sz > 1]
    o_pos = [(st, sz) for st, sz in o_dims if st > 0 and sz > 1]
    lo = o_off - t_off - t_es + 1
    hi = o_off - t_off + o_es - 1
    if not t_pos and not o_pos:
        return lo <= 0 <= hi
    g = math.gcd(*(st for st, _ in t_pos), *(st for st, _ in o_pos))
    m_lo = _ceil_div(lo, g)
    m_hi = hi // g
    if m_lo > m_hi:
        return False
    by_stride: dict[int, list[int]] = {}
    for st, sz in t_pos:
        by_stride.setdefault(st // g, [0, 0])[0] += sz - 1
    for st, sz in o_pos:
        by_stride.setdefault(st // g, [0, 0])[1] += sz - 1
    coeffs: list[int] = []
    lims: list[int] = []
    rhs = m_lo
    for step, (t_lim, o_lim) in by_stride.items():
        if t_lim > 0:
            coeffs.append(step)
            lims.append(t_lim + o_lim)
            rhs += step * o_lim
        else:
            coeffs.append(-step)
            lims.append(o_lim)
    if m_hi > m_lo:
        coeffs.append(-1)
        lims.append(m_hi - m_lo)
    return coeffs, lims, rhs


def _has_affine_lattice_overlap(
    t_info: tuple[int, int, list[tuple[int, int]]],
    o_info: tuple[int, int, list[tuple[int, int]]],
) -> bool:
    built = _build_affine_system(t_info, o_info)
    if isinstance(built, bool):
        return built
    coeffs, lims, rhs = built
    x0, basis = _unimodular_kernel_solve(coeffs, rhs)
    if x0 is None:
        return False
    if not basis:
        return 0 <= x0[0] <= lims[0]
    inv_b2 = [_rat_norm(4, lim * lim) for lim in lims]
    reduced, bstar, mu, norms = _lll_reduce(basis, inv_b2)
    x0, alpha, perp, w_perp = _babai_and_project(x0, reduced, bstar, norms, inv_b2, lims)
    if alpha is None:
        return True
    k = len(lims)
    half = [_rat_norm(lim, 2) for lim in lims]
    box = (x0, [0] * k, lims, half)
    return _search_enum_box((reduced, bstar, mu, norms), box, (k, 1), (alpha, perp, w_perp), sym_break=False)


def _dims_disjoint(
    t_info: tuple[int, int, list[tuple[int, int]]],
    o_info: tuple[int, int, list[tuple[int, int]]],
) -> bool:
    t_info = _collapse_contiguous_dims(t_info)
    o_info = _collapse_contiguous_dims(o_info)
    t_off, t_es, t_dims = t_info
    o_off, o_es, o_dims = o_info
    if any(st < 0 for st, _ in t_dims) or any(st < 0 for st, _ in o_dims):
        return False
    t_span = _span_bytes(t_es, t_dims)
    o_span = _span_bytes(o_es, o_dims)
    if t_off + t_span <= o_off or o_off + o_span <= t_off:
        return True
    pos_strides = sorted({st for st, _ in t_dims if st > 0} | {st for st, _ in o_dims if st > 0}, reverse=True)
    if not pos_strides:
        return False
    mods = _candidate_moduli(pos_strides)
    for mod in mods:
        if _ring_disjoint(t_info, o_info, mod):
            return True
    min_mod = max(t_es, o_es)
    for mod in mods:
        if mod < min_mod:
            break
        split = _split_mod_iff(t_info, o_info, mod)
        if split is not None:
            sub_t, sub_o, hi_t, hi_o = split
            return _dims_disjoint(sub_t, sub_o) or _dims_disjoint(hi_t, hi_o)
    if _disjoint_1d(_outer_box_1d(t_info), _outer_box_1d(o_info)):
        return True
    return not _has_affine_lattice_overlap(t_info, o_info)


def _tensor_byte_info(tensor: torch.Tensor, *, runtime: bool) -> tuple[int, int, list[tuple[int, int]]]:
    elem_size = tensor.element_size()
    start = int(tensor.data_ptr()) if runtime else int(tensor.storage_offset()) * elem_size
    return start, elem_size, _byte_dims(tensor)


def validate_storage_non_overlapping(
    target: torch.Tensor,
    others: tuple[torch.Tensor, ...],
) -> None:
    if target.numel() == 0:
        return
    t_storage = target.untyped_storage()
    t_info = _tensor_byte_info(target, runtime=False)
    for other in others:
        if other.numel() == 0 or other.untyped_storage() is not t_storage:
            continue
        o_info = _tensor_byte_info(other, runtime=False)
        if not _dims_disjoint(t_info, o_info):
            raise ValueError('in-place target must not overlap other input tensors')


def validate_runtime_non_overlapping(
    target: torch.Tensor,
    others: tuple[torch.Tensor, ...],
    *,
    skip_same_storage: bool = False,
) -> None:
    if target.numel() == 0:
        return
    t_storage = target.untyped_storage() if skip_same_storage else None
    t_info = _tensor_byte_info(target, runtime=True)
    for other in others:
        if other.numel() == 0 or (t_storage is not None and other.untyped_storage() is t_storage):
            continue
        o_info = _tensor_byte_info(other, runtime=True)
        if not _dims_disjoint(t_info, o_info):
            raise ValueError('in-place target must not overlap other input tensors')


def compute_inner_elems(shape: tuple[int, ...], axis: int) -> int:
    return math.prod(shape[slice(axis + 1, None)]) if axis + 1 < len(shape) else 1


def compute_3d_dims(shape: tuple[int, ...], dim: int) -> tuple[int, int, int]:
    outer = math.prod(shape[:dim]) if dim > 0 else 1
    axis_len = int(shape[dim])
    inner = compute_inner_elems(shape, dim)
    return outer, axis_len, inner


def validate_scatter_common(
    self_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
    allowed_dtypes,
    inplace: bool,
) -> tuple[int, str]:
    validate_npu_tensor(self_tensor, 'self_tensor', contiguous=False)
    validate_npu_tensor(index, 'index', contiguous=False)
    validate_npu_tensor(src, 'src', contiguous=False)
    validate_same_device((self_tensor, index, src))
    if self_tensor.dtype not in allowed_dtypes:
        raise TypeError(f'unsupported data dtype: {self_tensor.dtype}')
    if src.dtype != self_tensor.dtype:
        raise TypeError(f'src.dtype ({src.dtype}) must match self_tensor.dtype ({self_tensor.dtype})')
    index_dtype = validate_index_dtype(index)
    if self_tensor.ndim > 8:
        raise ValueError(f'supports 0D..8D tensors, got ndim={self_tensor.ndim}')
    if self_tensor.ndim != index.ndim or src.ndim != index.ndim:
        raise ValueError('self_tensor, index and src must have the same rank')
    axis = normalize_dim(dim, self_tensor.ndim)
    for j in range(self_tensor.ndim):
        if j != axis and index.shape[j] > self_tensor.shape[j]:
            raise ValueError(f'index.shape[{j}] ({index.shape[j]}) must be <= self.shape[{j}] ({self_tensor.shape[j]})')
        if index.shape[j] > src.shape[j]:
            raise ValueError(f'index.shape[{j}] ({index.shape[j]}) must be <= src.shape[{j}] ({src.shape[j]})')
    if self_tensor.ndim > 0 and self_tensor.shape[axis] == 0 and index.numel() > 0:
        raise IndexError(f'index out of range for empty target axis dim={axis}')
    if inplace:
        validate_no_internal_overlap(self_tensor)
        validate_storage_non_overlapping(self_tensor, (index, src))
    return axis, index_dtype


def is_contiguous_2d_last_dim(
    out_tensor: torch.Tensor,
    index: torch.Tensor,
    src: torch.Tensor,
    axis: int,
) -> bool:
    if out_tensor.ndim != 2 or axis != 1:
        return False
    if not out_tensor.is_contiguous() or not index.is_contiguous() or not src.is_contiguous():
        return False
    if out_tensor.shape[0] != index.shape[0]:
        return False
    return src.shape[0] == index.shape[0] and src.shape[1] == index.shape[1]


def check_ascend_and_overlap(self_tensor: torch.Tensor, others: tuple[torch.Tensor, ...], inplace: bool) -> int:
    require_ascend()
    validate_npu_formats((('self_tensor', self_tensor), ('index', others[0]), ('src', others[1])))
    if inplace:
        validate_runtime_non_overlapping(self_tensor, others, skip_same_storage=True)
    return device_vector_cores(self_tensor.device)


def prepare_scatter_views(
    out_tensor: torch.Tensor,
    index: torch.Tensor,
    src: torch.Tensor,
    axis: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    need_self_prefix = any(j != axis and index.shape[j] < out_tensor.shape[j] for j in range(out_tensor.ndim))
    need_src_prefix = any(index.shape[j] < src.shape[j] for j in range(src.ndim))
    src_work = src[tuple(slice(0, index.shape[j]) for j in range(src.ndim))] if need_src_prefix else src
    if not src_work.is_contiguous():
        src_work = src_work.contiguous()
    idx_work = index if index.is_contiguous() else index.contiguous()
    if need_self_prefix:
        prefix = tuple(slice(None) if j == axis else slice(0, index.shape[j]) for j in range(out_tensor.ndim))
        target_view = out_tensor[prefix]
        return target_view.contiguous(), idx_work, src_work, target_view
    if not out_tensor.is_contiguous():
        return out_tensor.contiguous(), idx_work, src_work, out_tensor
    return out_tensor, idx_work, src_work, None
