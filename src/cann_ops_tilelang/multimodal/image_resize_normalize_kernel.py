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

"""TileLang implementation of channel-wise bilinear resize and normalization."""

from functools import lru_cache
from math import ceil, floor, gcd
from struct import pack, unpack
from typing import NamedTuple

import tilelang
import tilelang.ascend.language as T


def _scale(n, m, corners):
    value = n / m
    if corners:
        value = (n - 1) / (m - 1) if m > 1 else 0.0
    return unpack('f', pack('f', value))[0]


@T.macro
def _half_pixel_coordinate(coord, index, scale):
    # Fused multiply-add gives the FP32 interpolation coordinate a single rounding.
    coord[0] = T.simd.vdup(-0.5, 'float32')
    T.simd.vaxpy(coord[0], T.simd.vadds(index, 0.5), scale)


@T.macro
def _division_factors(std, one):
    # Scale by 2**floor((127 - exponent) / 2) before taking the reciprocal.
    # Even the smallest subnormal divisor becomes normal for the FTZ divide.
    # Finish with multiplies so subnormal numerators and results survive.
    bits = T.reinterpret(std, 'uint32x64')
    exponent = T.simd.vand(T.simd.vshrs(bits, 23), T.simd.vdup(255, 'uint32'))
    # Bias the factor exponent back by 127 (381 = 3 * 127).
    split_exp = T.simd.vshrs(T.simd.vsub(T.simd.vdup(381, 'uint32'), exponent), 1)
    factor = T.reinterpret(T.simd.vshls(split_exp, 23), 'float32x64')
    inv = T.simd.vdiv(one, T.simd.vmul(std, factor), precision='ftz_true')
    return factor, inv


@T.macro
def _divide_normalized(value, mean, std):
    factor, inv = _division_factors(std, T.simd.vdup(1.0, 'float32'))
    return T.simd.vmul(T.simd.vmul(T.simd.vsub(value, mean), factor), inv)


class _Resize(NamedTuple):
    """Compile-time shape, numeric format and target core count."""

    batch: int
    channels: int
    height: int
    width: int
    oh: int
    ow: int
    dtype: str
    corners: bool
    cores: int

    @property
    def planes(self):
        return self.batch * self.channels


@tilelang.jit(pass_configs={'tl.enable_auto_schedule': False})
def _packed_rows_kernel(batch: int, channels: int, height: int, width: int, oh: int, ow: int, dtype: str, count: int):
    sy, sx = _scale(height, oh, False), _scale(width, ow, False)
    groups = oh // count
    blocks = batch * channels * groups
    same_y = height % oh == 0 and (height // oh) % 2 == 1
    same_x = width % ow == 0 and (width // ow) % 2 == 1
    taps = 1 if same_y else 2
    pitch = ceil(taps * width / 16) * 16
    chunks = count * ow // 64

    @T.macro
    def load_packed_rows(image, src, plane, first):
        for r in T.unroll(count, explicit=True):
            if height % oh == 0:
                top = (first + r) * (height // oh) + (height // oh - 1) // 2
            else:
                top = T.cast((T.cast(first + r, 'float32') + 0.5) * sy - 0.5, 'int32')
            addr = (plane * height + top) * width
            stop = addr + taps * width
            offset = r * pitch
            end = offset + taps * width
            T.copy(image[addr:stop], src[offset:end], l2_cache_ctrl='NOTALLOC_KEEP')

    @T.macro
    def interpolate_packed(src, coord, one, first, r, idx, wx):
        ab = T.simd.vgather2(src[0], idx)
        a = T.simd.vcvt(ab, 'float32', part=0)
        b = T.simd.vcvt(ab, 'float32', part=1)
        ix = T.simd.vsub(one, wx)
        upper = a if same_x else T.simd.vadd(T.simd.vmul(a, ix), T.simd.vmul(b, wx))
        if same_y:
            value = upper
        else:
            if same_x:
                lower = b
            else:
                cd = T.simd.vgather2(src[width], idx)
                lower = T.simd.vadd(
                    T.simd.vmul(T.simd.vcvt(cd, 'float32', part=0), ix),
                    T.simd.vmul(T.simd.vcvt(cd, 'float32', part=1), wx),
                )
            if height % oh == 0:
                wy = T.simd.vdup(0.5, 'float32')
            else:
                _half_pixel_coordinate(coord, T.simd.vcvt(T.simd.vadds(r, first), 'float32'), sy)
                y = coord[0]
                wy = T.simd.vsub(y, T.simd.vcvt(T.simd.vcvt(y, 'int32', round='ROUND_F'), 'float32'))
            value = T.simd.vadd(T.simd.vmul(upper, T.simd.vsub(one, wy)), T.simd.vmul(lower, wy))
        return value

    @T.macro
    def process_packed_rows(src, dest, mvals, svals, plane, first):
        with T.SimdVF():
            coord = T.simd.alloc_local((1,), 'float32')
            one = T.simd.vdup(1.0, 'float32')
            m = T.simd.vcvt(T.simd.vld(mvals[plane % channels], dist='BRC_B16'), 'float32', part=0)
            d = T.simd.vcvt(T.simd.vld(svals[plane % channels], dist='BRC_B16'), 'float32', part=0)
            for k in T.unroll(chunks, explicit=True):
                pix = T.simd.vci(k * 64, 'int32')
                r = T.simd.vcvt(T.simd.vmuls(T.simd.vcvt(pix, 'float32'), 1.0 / ow), 'int32', round='ROUND_F')
                col = T.simd.vsub(pix, T.simd.vmuls(r, ow))
                if width % ow == 0:
                    hop = width // ow
                    left = T.simd.vadds(T.simd.vmuls(col, hop), (hop - 1) // 2)
                    wx = T.simd.vdup(0.0 if same_x else 0.5, 'float32')
                else:
                    _half_pixel_coordinate(coord, T.simd.vcvt(col, 'float32'), sx)
                    x = coord[0]
                    left = T.simd.vcvt(x, 'int32', round='ROUND_F')
                    wx = T.simd.vsub(x, T.simd.vcvt(left, 'float32'))
                j = T.simd.vadd(T.simd.vmuls(r, pitch), left)
                nxt = T.simd.vadds(j, width if same_x and not same_y else 1)
                idx = T.reinterpret(T.simd.vor(j, T.simd.vshls(nxt, 16)), 'uint16x128')
                value = interpolate_packed(src, coord, one, first, r, idx, wx)
                if dtype == 'float16':
                    z = T.simd.vdiv(T.simd.vsub(value, m), d, precision='ftz_true')
                else:
                    z = _divide_normalized(value, m, d)
                T.simd.vsts(dest[k * 64], T.simd.vcvt(z, dtype), dist='PK_B32')

    @T.prim_func
    def main(
        image: T.Tensor((batch * channels * height * width,), dtype),
        mean: T.Tensor((channels,), dtype),
        std: T.Tensor((channels,), dtype),
        output: T.Tensor((batch * channels * oh * ow,), dtype),
    ):
        with T.Kernel(blocks) as core:
            plane = core // groups
            first = (core % groups) * count
            src = T.alloc_shared((count * pitch,), dtype)
            dest = T.alloc_shared((count * ow,), dtype)
            mvals = T.alloc_shared((channels,), dtype)
            svals = T.alloc_shared((channels,), dtype)
            T.copy(mean[0:channels], mvals[0:channels])
            T.copy(std[0:channels], svals[0:channels])
            load_packed_rows(image, src, plane, first)
            T.ascend_set_flag('MTE2_V', 0)
            T.ascend_wait_flag('MTE2_V', 0)
            process_packed_rows(src, dest, mvals, svals, plane, first)
            T.ascend_set_flag('V_MTE3', 0)
            T.ascend_wait_flag('V_MTE3', 0)
            target = (plane * oh + first) * ow
            size = count * ow
            stop = target + size
            T.copy(dest[0:size], output[target:stop])
            T.ascend_pipe_barrier('PIPE_ALL')

    return main


@tilelang.jit(pass_configs={'tl.enable_auto_schedule': False})
def _strided_rows_kernel(batch: int, channels: int, height: int, width: int, oh: int, ow: int, rows: int):
    """Stream integer-spaced input rows and interpolate flat pairs of output rows."""
    period = 64 // gcd(ow, 64)
    groups = ceil(oh / rows)
    jump = height // oh
    sx = _scale(width, ow, False)

    @T.macro
    def interpolate_strided_rows(src, dst, mm, ss, plane):
        with T.SimdVF():
            m = T.simd.vld(mm[plane % channels], dist='BRC_B32')
            d = T.simd.vld(ss[plane % channels], dist='BRC_B32')
            one = T.simd.vdup(1.0, 'float32')
            factor, inv = _division_factors(d, one)
            acc = T.simd.alloc_local((1,), 'float32')
            coord = T.simd.alloc_local((1,), 'float32')
            for k in T.unroll(period * ow // 64, explicit=True):
                r0 = (k * 64) // ow
                col0 = (k * 64) % ow
                seq = T.simd.vci(col0, 'int32')
                nxt = T.simd.vshrs(T.simd.vadds(seq, 65536 - ow), 16)
                col = T.simd.vsub(seq, T.simd.vmuls(nxt, ow))
                _half_pixel_coordinate(coord, T.simd.vcvt(col, 'float32'), sx)
                x = coord[0]
                left_col = T.simd.vcvt(x, 'int32', round='ROUND_F')
                wx = T.simd.vsub(x, T.simd.vcvt(left_col, 'float32'))
                ix = T.simd.vsub(one, wx)
                addr = T.simd.vadd(left_col, T.simd.vmuls(nxt, width))
                left = T.reinterpret(addr, 'uint32x64')
                right = T.reinterpret(T.simd.vadds(addr, 1), 'uint32x64')
                for j in T.unroll(rows // period, explicit=True):
                    a = T.simd.vgather2(src[j * period + r0, 0], left)
                    b = T.simd.vgather2(src[j * period + r0, 0], right)
                    acc[0] = T.simd.vmul(a, ix)
                    T.simd.vmula(acc[0], b, wx)
                    v = T.simd.vmul(T.simd.vmul(T.simd.vsub(acc[0], m), factor), inv)
                    T.simd.vsts(dst[j * period * ow + k * 64], v)

    @T.prim_func
    def main(
        image: T.Tensor((batch * channels * height * width,), 'float32'),
        mean: T.Tensor((channels,), 'float32'),
        std: T.Tensor((channels,), 'float32'),
        output: T.Tensor((batch * channels * oh * ow,), 'float32'),
    ):
        inp = T.view(image, shape=(batch * channels * oh, jump * width), dtype='float32')
        with T.Kernel(batch * channels * groups) as core:
            plane = core // groups
            group = core % groups
            first = plane * oh + T.min(group * rows, oh - rows) if oh % rows else core * rows
            src = T.alloc_shared((rows, width), 'float32')
            dst = T.alloc_shared((rows * ow,), 'float32')
            mm = T.alloc_shared((channels,), 'float32')
            ss = T.alloc_shared((channels,), 'float32')
            T.copy(mean[0:channels], mm[0:channels])
            T.copy(std[0:channels], ss[0:channels])
            start = (jump // 2) * width
            row_end = first + rows
            col_end = start + width
            T.copy(inp[first:row_end, start:col_end], src[0:rows, 0:width])
            T.ascend_set_flag('MTE2_V', 0)
            T.ascend_wait_flag('MTE2_V', 0)
            interpolate_strided_rows(src, dst, mm, ss, plane)
            T.ascend_set_flag('V_MTE3', 0)
            T.ascend_wait_flag('V_MTE3', 0)
            target = first * ow
            size = rows * ow
            stop = target + size
            if oh % rows and group == groups - 1:
                skip = (rows - oh % rows) * ow
                start_out = target + skip
                T.copy(dst[skip:size], output[start_out:stop])
            else:
                T.copy(dst[0:size], output[target:stop])
            T.ascend_pipe_barrier('PIPE_ALL')

    return main


class _Transfers(NamedTuple):
    """Input layout and DMA parameters shared by the loader and interpolator."""

    periodic: bool
    slab: bool
    pairs: bool
    multi_dma: bool
    pair_dma: bool
    row_dma: bool
    row_phase: bool
    stripe_height: int
    slab_rows: int
    phase_count: int
    input_step: int
    halo: int
    span: int
    pair_stride: int


def _can_shuffle(width, ow, sx, chunks, half, corners):
    if not half or corners or width < 128:
        return False
    if width % 16:
        return False
    # Each aligned load must include both neighbours, including clamped endpoints.
    for k in range(chunks):
        base = max(0, min(width - 128, ((k * 64 * width // ow - 2) // 16) * 16))
        first = max(0, floor((k * 64 + 0.5) * sx - 0.5))
        last = min(width - 1, floor((min(ow - 1, k * 64 + 63) + 0.5) * sx - 0.5) + 1)
        if first < base or last >= base + 128:
            return False
    return True


def _periodic_stripe(cfg, rows, line, stripe_height, item):
    aligned = cfg.oh % rows == 0 and not cfg.corners and cfg.width == line
    integral = (rows * cfg.height) % cfg.oh == 0
    in_range = cfg.height <= 2 * cfg.oh and cfg.height <= 8192
    short = rows <= 16 or (cfg.height == cfg.oh and rows <= 64)
    fits = (stripe_height + 2) * cfg.width * item <= 48 * 1024
    return aligned and integral and in_range and short and fits


def _transfer_plan(cfg, rows, line, sy, same_y):
    height, width, oh = cfg.height, cfg.width, cfg.oh
    item = 4 if cfg.dtype == 'float32' else 2
    stripe_height = rows * height // oh
    periodic = _periodic_stripe(cfg, rows, line, stripe_height, item)
    halo = 1 if height < oh else 0
    slab_rows = min(height, ceil((rows - 1) * sy) + 3)
    slab_fits = 0.5 <= sy <= 2.1 and slab_rows * line * item <= 48 * 1024
    slab = not periodic and rows > 1 and width == line and slab_fits
    distinct = not cfg.corners and height >= 2 * oh
    pairs = distinct and not same_y and line != width
    period = gcd(height, oh)
    phase_count = oh // period
    input_step = height // period
    row_phase = _use_row_phase(cfg, rows, periodic)
    aligned = line == width and oh % rows == 0
    row_dma = distinct and aligned and height % oh == 0
    multi_dma = _use_multi_dma(cfg, rows, phase_count, row_phase, slab, pairs, line)
    pair_dma = _use_pair_dma(cfg, rows, phase_count, aligned, same_y, periodic, slab, multi_dma)
    return _Transfers(
        periodic=periodic,
        slab=slab,
        pairs=pairs,
        multi_dma=multi_dma,
        pair_dma=pair_dma,
        row_dma=row_dma,
        row_phase=row_phase,
        stripe_height=stripe_height,
        slab_rows=slab_rows,
        phase_count=phase_count,
        input_step=input_step,
        halo=halo,
        span=stripe_height + 2 * halo,
        pair_stride=ceil(2 * width / 16) * 16,
    )


def _use_row_phase(cfg, rows, periodic):
    downsample = cfg.oh < cfg.height <= 8192 and not cfg.corners
    exact = cfg.oh % rows == 0 and rows * cfg.height % cfg.oh == 0
    power_of_two = rows & (rows - 1) == 0
    return cfg.dtype == 'bfloat16' and not periodic and downsample and exact and power_of_two


def _use_multi_dma(cfg, rows, phase_count, row_phase, slab, pairs, line):
    phased = row_phase and not slab and not pairs
    aligned = 1 < phase_count <= 8 and rows % phase_count == 0 and line == cfg.width
    return phased and aligned and cfg.height >= 2 * cfg.oh


def _use_pair_dma(cfg, rows, denominator, aligned, same_y, periodic, slab, multi_dma):
    separate_rows = not cfg.corners and cfg.height >= 2 * cfg.oh and not same_y
    available = not periodic and not slab and not multi_dma
    exact = denominator & (denominator - 1) == 0 and cfg.height * denominator < 2**22
    return aligned and separate_rows and available and rows % 2 == 0 and exact


def _horizontal_macros(cfg, unbounded_x, shuffle):
    width, ow, corners = cfg.width, cfg.ow, cfg.corners
    sx = _scale(width, ow, corners)

    @T.macro
    def horizontal_coordinates(coord, k):
        col = T.simd.vcvt(T.simd.vci(k * 64, 'int32'), 'float32')
        if corners:
            x = T.simd.vmins(T.simd.vmuls(col, sx), width - 1.0)
        else:
            _half_pixel_coordinate(coord, col, sx)
            raw_x = coord[0]
            if unbounded_x:
                x = raw_x
            elif width >= ow:
                x = T.simd.vmins(raw_x, width - 1.0)
            else:
                x = T.simd.vmins(T.simd.vmaxs(raw_x, 0.0), width - 1.0)
        left = T.simd.vcvt(x, 'int32', round='ROUND_F')
        right = T.simd.vadds(left, 1) if unbounded_x else T.simd.vmins(T.simd.vadds(left, 1), width - 1)
        return x, left, right

    @T.macro
    def pack_indices(left, right, k):
        if shuffle:
            start = T.max(0, T.min(width - 128, ((k * 64 * width // ow - 2) // 16) * 16))
            left = T.simd.vadds(left, -start)
            right = T.simd.vadds(right, -start)
        both = T.reinterpret(T.simd.vor(left, T.simd.vshls(right, 16)), 'uint16x128')
        return both

    return horizontal_coordinates, pack_indices


def _coordinate_macros(cfg, chunks, inline_x, unbounded_x, shuffle, need_y_weights):
    """Use the same coordinate calculation for inline and precomputed weights."""
    height, oh, corners = cfg.height, cfg.oh, cfg.corners
    half = cfg.dtype != 'float32'
    sy = _scale(height, oh, corners)
    horizontal_coordinates, pack_indices = _horizontal_macros(cfg, unbounded_x, shuffle)

    @T.macro
    def prepare_columns(coord, x_index, x_weight):
        for k in range(chunks):
            x, left, right = horizontal_coordinates(coord, k)
            T.simd.vsts(x_weight[k, 0], T.simd.vsub(x, T.simd.vcvt(left, 'float32')))
            if half:
                both = pack_indices(left, right, k)
                T.simd.vsts(x_index[0, k, 0], both, dist='NORM_B16')
            else:
                T.simd.vsts(x_index[0, k, 0], T.reinterpret(left, 'uint32x64'))
                T.simd.vsts(x_index[1, k, 0], T.reinterpret(right, 'uint32x64'))

    @T.macro
    def prepare_rows(coord, y_weight):
        for k in range(ceil(oh / 64)):
            row = T.simd.vcvt(T.simd.vci(k * 64, 'int32'), 'float32')
            if corners:
                y = T.simd.vmins(T.simd.vmuls(row, sy), height - 1.0)
            else:
                _half_pixel_coordinate(coord, row, sy)
                y = T.simd.vmins(T.simd.vmaxs(coord[0], 0.0), height - 1.0)
            top = T.simd.vcvt(y, 'int32', round='ROUND_F')
            T.simd.vsts(y_weight[k * 64], T.simd.vsub(y, T.simd.vcvt(top, 'float32')))

    @T.macro
    def prepare_weights(x_index, x_weight, y_weight):
        if not inline_x or need_y_weights:
            with T.SimdVF():
                coord = T.simd.alloc_local((1,), 'float32')
                if not inline_x:
                    prepare_columns(coord, x_index, x_weight)
                if need_y_weights:
                    prepare_rows(coord, y_weight)
            T.ascend_pipe_barrier('PIPE_V')

    @T.macro
    def column_weights(coord, k, x_index, x_weight):
        if inline_x:
            x, left, right = horizontal_coordinates(coord, k)
            wx = T.simd.vsub(x, T.simd.vcvt(left, 'float32'))
            if half:
                idx = pack_indices(left, right, k)
            else:
                idx = T.reinterpret(left, 'uint32x64')
                id2 = T.reinterpret(right, 'uint32x64')
        else:
            idx = T.simd.vld(x_index[0, k, 0])
            if not half:
                id2 = T.simd.vld(x_index[1, k, 0])
            wx = T.simd.vld(x_weight[k, 0])
        # In 16-bit mode both indices are packed in idx.
        return idx, idx if half else id2, wx

    return prepare_weights, column_weights


def _block_loaders(cfg, plan, rows, taps, sy, source_cache):
    height, width, oh, dtype, corners = cfg.height, cfg.width, cfg.oh, cfg.dtype, cfg.corners
    stripe_height, halo, span = plan.stripe_height, plan.halo, plan.span
    slab_rows = plan.slab_rows
    phase_count, input_step = plan.phase_count, plan.input_step
    groups = ceil(oh / rows)
    transfer_width = taps * width

    @T.macro
    def load_stripe(image, tile, slot, plane, job):
        base_row = (job % groups) * stripe_height
        addr = (plane * height + base_row) * width
        stop = addr + stripe_height * width
        stripe_end = halo + stripe_height
        T.copy(image[addr:stop], tile[slot, halo:stripe_end, 0:width], l2_cache_ctrl=source_cache)
        if halo:
            upper_addr = (plane * height + T.max(0, base_row - 1)) * width
            lower_addr = (plane * height + T.min(height - 1, base_row + stripe_height)) * width
            upper_end = upper_addr + width
            lower_end = lower_addr + width
            T.copy(image[upper_addr:upper_end], tile[slot, 0, 0:width], l2_cache_ctrl=source_cache)
            T.copy(image[lower_addr:lower_end], tile[slot, span - 1, 0:width], l2_cache_ctrl=source_cache)

    @T.macro
    def load_phases(strips, source, slot, plane, first):
        ub = T.view(source, shape=(2, rows // phase_count, phase_count * taps * width), dtype=dtype)
        start = plane * (oh // phase_count) + first // phase_count
        for phase in T.unroll(phase_count, explicit=True):
            input_offset = (((2 * phase + 1) * input_step - phase_count) // (2 * phase_count)) * width
            local = phase * taps * width
            count = rows // phase_count
            stop = start + count
            input_end = input_offset + transfer_width
            local_end = local + transfer_width
            T.copy(
                strips[start:stop, input_offset:input_end],
                ub[slot, 0:count, local:local_end],
                l2_cache_ctrl=source_cache,
            )

    @T.macro
    def load_slab(image, slab_buf, slot, plane, first):
        pos0 = T.cast(first, 'float32') * sy if corners else T.max((T.cast(first, 'float32') + 0.5) * sy - 0.5, 0.0)
        origin = T.min(T.cast(pos0, 'int32'), height - slab_rows)
        address = (plane * height + origin) * width
        stop = address + slab_rows * width
        T.copy(image[address:stop], slab_buf[slot, 0:slab_rows, 0:width], l2_cache_ctrl=source_cache)
        return origin

    @T.macro
    def load_integral_rows(xrows, source, slot, plane, first):
        packed = T.view(source, shape=(2, rows, taps * width), dtype=dtype)
        dy = height // oh
        xoff = ((dy - 1) // 2) * width
        startrow = plane * oh + first
        row_end = startrow + rows
        col_end = xoff + transfer_width
        T.copy(
            xrows[startrow:row_end, xoff:col_end],
            packed[slot, 0:rows, 0:transfer_width],
            l2_cache_ctrl=source_cache,
        )

    return load_stripe, load_phases, load_slab, load_integral_rows


def _load_macros(cfg, plan, rows, taps, same_y, sy):
    """Prefer block transfers and handle residual layouts in row pairs or individual rows."""
    batch, channels, height, width, oh, _, dtype, corners, _ = cfg
    stripe_height, pair_stride = plan.stripe_height, plan.pair_stride
    source_cache = 'NOTALLOC_KEEP' if height >= 2 * oh or height == oh else 'NORMAL_FV'
    consecutive = not corners and height >= 2 * oh and not same_y and width % 16 == 0
    pair_width = 2 * width
    load_stripe, load_phases, load_slab, load_integral_rows = _block_loaders(cfg, plan, rows, taps, sy, source_cache)

    @T.macro
    def load_row_pairs(image, source, slot, plane, first):
        if plan.pairs:
            write_pairs = T.view(source, shape=(2, rows // 2, 2, pair_stride), dtype=dtype)
        else:
            write_pairs = T.view(source, shape=(2, rows // 2, 2, 2 * width), dtype=dtype)
        for group in T.unroll(rows // 2, explicit=True):
            r0 = first + group * 2
            y0 = ((2 * r0 + 1) * height - oh) // (2 * oh)
            y1 = ((2 * r0 + 3) * height - oh) // (2 * oh)
            jump = y1 - y0
            view = T.StridedTensor(
                (batch * channels * height - jump - 1, 2, 2 * width),
                (width, jump * width, 1),
                dtype,
                data=image.data,
            )
            T.copy(view[plane * height + y0, 0:2, 0:pair_width], write_pairs[slot, group, 0:2, 0:pair_width])

    @T.macro
    def load_one_row(image, source, slot, plane, first, r):
        if plan.row_phase:
            top = (first // rows) * stripe_height + ((2 * r + 1) * stripe_height - rows) // (2 * rows)
        else:
            if corners:
                y = T.cast(T.min(first + r, oh - 1), 'float32') * sy
            else:
                y = T.max((T.cast(T.min(first + r, oh - 1), 'float32') + 0.5) * sy - 0.5, 0.0)
            top = T.min(T.cast(y, 'int32'), height - 1)
        a = (plane * height + top) * width
        if plan.pairs:
            end_pair = a + pair_width
            T.copy(image[a:end_pair], source[slot, r, 0:pair_width], l2_cache_ctrl=source_cache)
        elif consecutive:
            end_pair = a + pair_width
            T.copy(image[a:end_pair], source[slot, r, 0:2, 0:width], l2_cache_ctrl=source_cache)
        else:
            end_a = a + width
            T.copy(image[a:end_a], source[slot, r, 0, 0:width], l2_cache_ctrl=source_cache)
            if not same_y:
                b = (plane * height + T.min(top + 1, height - 1)) * width
                end_b = b + width
                T.copy(image[b:end_b], source[slot, r, 1, 0:width], l2_cache_ctrl=source_cache)

    @T.macro
    def load_rows(image, row_view, source, slot, plane, first, job):
        if plan.periodic:
            load_stripe(image, source, slot, plane, job)
        elif plan.multi_dma:
            load_phases(row_view, source, slot, plane, first)
        elif plan.slab:
            origin = load_slab(image, source, slot, plane, first)
        elif plan.row_dma:
            load_integral_rows(row_view, source, slot, plane, first)
        else:
            if plan.pair_dma:
                load_row_pairs(image, source, slot, plane, first)
            for r in T.unroll(0 if plan.pair_dma else rows, explicit=True):
                load_one_row(image, source, slot, plane, first, r)
        return origin if plan.slab else 0

    return load_rows


def _store_macros(cfg, rows, output_stride):
    oh, ow, dtype = cfg.oh, cfg.ow, cfg.dtype
    half = dtype != 'float32'

    @T.macro
    def normalize_and_store(result, mv, sv, dest, slot, r, k, store_mask):
        value = T.simd.vmul(T.simd.vsub(result, mv), sv) if dtype == 'float16' else _divide_normalized(result, mv, sv)
        if half:
            T.simd.vsts(
                dest[slot, r * output_stride + k * 64],
                T.simd.vcvt(value, dtype),
                mask=store_mask,
                dist='PK_B32',
            )
        else:
            T.simd.vsts(dest[slot, r * output_stride + k * 64], value, mask=store_mask)

    @T.macro
    def store_rows(dest, output, slot, plane, first):
        out = (plane * oh + first) * ow
        if output_stride == ow:
            valid = rows * ow if oh % rows == 0 else T.min(rows, oh - first) * ow
            stop = out + valid
            T.copy(dest[slot, 0:valid], output[out:stop])
        else:
            for r in T.unroll(rows, explicit=True):
                if oh % rows == 0 or first + r < oh:
                    offset = r * output_stride
                    end = offset + ow
                    row_start = out + r * ow
                    row_end = out + (r + 1) * ow
                    T.copy(dest[slot, offset:end], output[row_start:row_end])

    return normalize_and_store, store_rows


def _stripe_interpolator(cfg, plan, rows, shuffle, normalize_and_store):
    height, width, oh, ow = cfg.height, cfg.width, cfg.oh, cfg.ow
    dtype = cfg.dtype
    half = dtype != 'float32'
    span, stripe_height, halo = plan.span, plan.stripe_height, plan.halo
    band_rows = 4 if rows % 4 == 0 else 1

    @T.macro
    def stripe_neighbours(tile, slot, t, k, idx, id2):
        if shuffle:
            start = T.max(0, T.min(width - 128, ((k * 64 * width // ow - 2) // 16) * 16))
            raw = T.reinterpret(T.simd.vld(tile[slot, t, start]), 'uint16x128')
            ab = T.reinterpret(
                T.simd.vselr(raw, idx),
                'float16x128' if dtype == 'float16' else 'bfloat16x128',
            )
        else:
            ab = T.simd.vgather2(tile[slot, t, 0], idx)
        if half:
            a = T.simd.vcvt(ab, 'float32', part=0)
            b = T.simd.vcvt(ab, 'float32', part=1)
        else:
            a = ab
            b = T.simd.vgather2(tile[slot, t, 0], id2)
        return a, b

    @T.macro
    def store_mixed_rows(mixed, t, mv, sv, dest, slot, k, store_mask):
        for r in T.unroll(rows, explicit=True):
            num = (2 * r + 1) * stripe_height - rows + halo * 2 * rows
            low = num // (2 * rows)
            high = T.min(low + 1, span - 1)
            if high == t:
                fraction = T.cast(num % (2 * rows), 'float32') * (0.5 / rows)
                result = T.simd.vadd(
                    T.simd.vmuls(mixed[low % 2], 1.0 - fraction),
                    T.simd.vmuls(mixed[high % 2], fraction),
                )
                normalize_and_store(result, mv, sv, dest, slot, r, k, store_mask)

    @T.macro
    def interpolate_stripe(tile, dest, slot, k, store_mask, weights, stats, lhs):
        idx, id2, wx, ix = weights
        mv, sv = stats
        if height == oh:
            for band in T.serial(span // band_rows):
                for lane_row in T.unroll(band_rows, explicit=True):
                    t = band * band_rows + lane_row
                    a, b = stripe_neighbours(tile, slot, t, k, idx, id2)
                    lhs[0] = T.simd.vmul(a, ix)
                    T.simd.vmula(lhs[0], b, wx)
                    result = lhs[0]
                    normalize_and_store(result, mv, sv, dest, slot, t, k, store_mask)
        else:
            mixed = T.simd.alloc_local((2,), 'float32')
            for t in T.unroll(span, explicit=True):
                a, b = stripe_neighbours(tile, slot, t, k, idx, id2)
                if height < oh:
                    mixed[t % 2] = T.simd.vadd(T.simd.vmul(a, ix), T.simd.vmul(b, wx))
                else:
                    lhs[0] = T.simd.vmul(a, ix)
                    T.simd.vmula(lhs[0], b, wx)
                    mixed[t % 2] = lhs[0]
                store_mixed_rows(mixed, t, mv, sv, dest, slot, k, store_mask)

    return interpolate_stripe


def _row_interpolator(cfg, plan, rows, shuffle, same_x, same_y, even_y, normalize_and_store):
    height, width, oh, ow = cfg.height, cfg.width, cfg.oh, cfg.ow
    dtype, corners = cfg.dtype, cfg.corners
    half = dtype != 'float32'
    sy = _scale(height, oh, corners)
    stripe_height = plan.stripe_height

    @T.macro
    def slab_indices(first, r, origin):
        if corners:
            y = T.cast(T.min(first + r, oh - 1), 'float32') * sy
        else:
            y = T.max((T.cast(T.min(first + r, oh - 1), 'float32') + 0.5) * sy - 0.5, 0.0)
        local_top = T.min(T.cast(y, 'int32'), height - 1) - origin
        local_bottom = T.min(local_top + 1, height - 1 - origin)
        return local_top, local_bottom

    @T.macro
    def horizontal_sample(source, slot, r, local_row, tap, start, weights, acc):
        idx, id2, wx, ix = weights
        if shuffle:
            if plan.slab:
                raw = T.reinterpret(T.simd.vld(source[slot, local_row, start]), 'uint16x128')
            else:
                raw = T.reinterpret(T.simd.vld(source[slot, r, tap, start]), 'uint16x128')
            ab = T.reinterpret(
                T.simd.vselr(raw, idx),
                'float16x128' if dtype == 'float16' else 'bfloat16x128',
            )
        elif plan.pairs:
            ab = T.simd.vgather2(source[slot, r, tap * width], idx)
        elif plan.slab:
            ab = T.simd.vgather2(source[slot, local_row, 0], idx)
        else:
            ab = T.simd.vgather2(source[slot, r, tap, 0], idx)
        if half:
            a = T.simd.vcvt(ab, 'float32', part=0)
            b = T.simd.vcvt(ab, 'float32', part=1)
        else:
            a = ab
            if plan.pairs:
                b = T.simd.vgather2(source[slot, r, tap * width], id2)
            elif plan.slab:
                b = T.simd.vgather2(source[slot, local_row, 0], id2)
            else:
                b = T.simd.vgather2(source[slot, r, tap, 0], id2)
        if same_x:
            sample = a
        else:
            acc[0] = T.simd.vmul(a, ix)
            T.simd.vmula(acc[0], b, wx)
            sample = acc[0]
        return sample

    @T.macro
    def vertical_blend(upper, lower, first, r, y_weight, one, yacc):
        if plan.row_phase:
            frac = T.cast(((2 * r + 1) * stripe_height - rows) % (2 * rows), 'float32') * (0.5 / rows)
            yacc[0] = T.simd.vmuls(upper, 1.0 - frac)
            T.simd.vaxpy(yacc[0], lower, frac)
            v = yacc[0]
        else:
            wy = T.simd.vdup(0.5, 'float32') if even_y else T.simd.vld(y_weight[first + r], dist='BRC_B32')
            v = T.simd.vadd(T.simd.vmul(upper, T.simd.vsub(one, wy)), T.simd.vmul(lower, wy))
        return v

    @T.macro
    def interpolate_rows(source, dest, slot, k, store_mask, weights, stats, scratch, first, origin):
        mv, sv = stats
        one, lhs, rhs, yacc, y_weight = scratch
        for r in T.unroll(rows, explicit=True):
            if plan.slab:
                local_top, local_bottom = slab_indices(first, r, origin)
            else:
                local_top, local_bottom = 0, 0
            start = T.max(0, T.min(width - 128, (k * 64 * width // ow - 2) // 16 * 16)) if shuffle else 0
            upper = horizontal_sample(source, slot, r, local_top, 0, start, weights, lhs)
            if same_y:
                v = upper
            else:
                lower = horizontal_sample(source, slot, r, local_bottom, 1, start, weights, rhs)
                v = vertical_blend(upper, lower, first, r, y_weight, one, yacc)
            normalize_and_store(v, mv, sv, dest, slot, r, k, store_mask)

    return interpolate_rows


def _vector_compute(cfg, plan, rows, compact, column_weights, interpolate_stripe, interpolate_rows):
    dtype, channels, ow = cfg.dtype, cfg.channels, cfg.ow
    half = dtype != 'float32'
    chunks = ceil(ow / 64)

    def column_loop(count):
        return T.unroll(count, explicit=True) if chunks <= 4 else T.serial(count)

    @T.macro
    def compute_tile(source, dest, slot, plane, first, origin, mean_values, std_values, tables):
        x_index, x_weight, y_weight = tables
        with T.SimdVF():
            coord = T.simd.alloc_local((1,), 'float32')
            yacc = T.simd.alloc_local((1,), 'float32')
            lhs = T.simd.alloc_local((1,), 'float32')
            rhs = T.simd.alloc_local((1,), 'float32')
            one = T.simd.vdup(1.0, 'float32')
            if half:
                m16 = T.simd.vld(mean_values[plane % channels], dist='BRC_B16')
                s16 = T.simd.vld(std_values[plane % channels], dist='BRC_B16')
                mv = T.simd.vcvt(m16, 'float32', part=0)
                den = T.simd.vcvt(s16, 'float32', part=0)
                sv = T.simd.vdiv(one, den, precision='ftz_true') if dtype == 'float16' else den
            else:
                mv = T.simd.vld(mean_values[plane % channels], dist='BRC_B32')
                sv = T.simd.vld(std_values[plane % channels], dist='BRC_B32')
            for block_col in column_loop(chunks):
                k = chunks - 1 - block_col if compact and ow % 64 else block_col
                store_mask = T.simd.update_mask(T.min(64, ow - k * 64), 32) if compact and ow % 64 else T.simd.pset(32)
                idx, id2, wx = column_weights(coord, k, x_index, x_weight)
                ix = T.simd.vsub(one, wx)
                if plan.periodic:
                    interpolate_stripe(source, dest, slot, k, store_mask, (idx, id2, wx, ix), (mv, sv), lhs)
                else:
                    interpolate_rows(
                        source,
                        dest,
                        slot,
                        k,
                        store_mask,
                        (idx, id2, wx, ix),
                        (mv, sv),
                        (one, lhs, rhs, yacc, y_weight),
                        first,
                        origin,
                    )

    return compute_tile


def _pipeline(cfg, jobs, groups, blocks, rows, load_rows, compute_tile, store_rows):
    """Alternate two slots and wait for a consumer before reusing its buffer."""
    cores = cfg.cores

    @T.macro
    def process_job(job, image, row_view, source, dest, output, mean_values, std_values, tables):
        slot = (job // blocks) % 2
        plane = job // groups
        first = (job % groups) * rows
        if jobs > cores:
            T.ascend_wait_flag('V_MTE2', slot)
        origin = load_rows(image, row_view, source, slot, plane, first, job)
        T.ascend_set_flag('MTE2_V', slot)
        T.ascend_wait_flag('MTE2_V', slot)
        if jobs > cores:
            T.ascend_wait_flag('MTE3_V', slot)
        compute_tile(source, dest, slot, plane, first, origin, mean_values, std_values, tables)
        if jobs > cores:
            T.ascend_set_flag('V_MTE2', slot)
        T.ascend_set_flag('V_MTE3', slot)
        T.ascend_wait_flag('V_MTE3', slot)
        store_rows(dest, output, slot, plane, first)
        if jobs > cores:
            T.ascend_set_flag('MTE3_V', slot)

    @T.macro
    def run_pipeline(core, image, row_view, source, dest, output, mean_values, std_values, tables):
        if jobs > cores:
            T.ascend_set_flag('V_MTE2', 0)
            T.ascend_set_flag('V_MTE2', 1)
            T.ascend_set_flag('MTE3_V', 0)
            T.ascend_set_flag('MTE3_V', 1)
        for job in T.Persistent([jobs], blocks, core):
            if job < jobs:
                process_job(job, image, row_view, source, dest, output, mean_values, std_values, tables)
        if jobs > cores:
            T.ascend_wait_flag('MTE3_V', 0)
            T.ascend_wait_flag('MTE3_V', 1)
        T.ascend_pipe_barrier('PIPE_ALL')

    return run_pipeline


@tilelang.jit(pass_configs={'tl.enable_auto_schedule': False})
def _vector_kernel(
    batch: int,
    channels: int,
    height: int,
    width: int,
    oh: int,
    ow: int,
    dtype: str,
    corners: bool,
    cores: int,
    rows: int,
):
    cfg = _Resize(batch, channels, height, width, oh, ow, dtype, corners, cores)
    plan, taps, output_stride, prepare_weights, run_pipeline = _vector_macros(cfg, rows)
    chunks = ceil(ow / 64)
    line = ceil(width / 16) * 16
    blocks = min(cores, batch * channels * ceil(oh / rows))
    half = dtype != 'float32'
    lanes = 128 if half else 64
    itype = 'uint16' if half else 'uint32'

    @T.prim_func
    def main(
        image: T.Tensor((batch * channels * height * width,), dtype),
        mean: T.Tensor((channels,), dtype),
        std: T.Tensor((channels,), dtype),
        output: T.Tensor((batch * channels * oh * ow,), dtype),
    ):
        if plan.row_dma:
            row_view = T.view(image, shape=(batch * channels * oh, (height // oh) * width), dtype=dtype)
        elif plan.multi_dma:
            row_view = T.view(
                image, shape=(batch * channels * (oh // plan.phase_count), plan.input_step * width), dtype=dtype
            )
        else:
            row_view = image
        with T.Kernel(blocks) as core:
            if plan.periodic:
                source = T.alloc_shared((2, plan.span, width), dtype)
            elif plan.slab:
                source = T.alloc_shared((2, plan.slab_rows, line), dtype)
            elif plan.pairs:
                source = T.alloc_shared((2, rows, plan.pair_stride), dtype)
            else:
                source = T.alloc_shared((2, rows, taps, line), dtype)
            dest = T.alloc_shared((2, rows * output_stride + 64), dtype)
            x_index = T.alloc_shared((1 if half else 2, chunks, lanes), itype)
            x_weight = T.alloc_shared((chunks, 64), 'float32')
            y_weight = T.alloc_shared((ceil(oh / 64) * 64,), 'float32')
            mean_values = T.alloc_shared((channels,), dtype)
            std_values = T.alloc_shared((channels,), dtype)
            T.copy(mean[0:channels], mean_values[0:channels])
            T.copy(std[0:channels], std_values[0:channels])
            prepare_weights(x_index, x_weight, y_weight)
            run_pipeline(
                core, image, row_view, source, dest, output, mean_values, std_values, (x_index, x_weight, y_weight)
            )

    return main


def _sampling_modes(cfg):
    _, _, height, width, oh, ow, _, corners, _ = cfg
    odd_x = width % ow == 0 and (width // ow) % 2 == 1
    integral_y = not corners and height % oh == 0
    same_x = not corners and odd_x and width < 2**22
    same_y = height == oh or (integral_y and (height // oh) % 2 == 1)
    even_y = integral_y and (height // oh) % 2 == 0
    return same_x, same_y, even_y


def _weight_options(cfg, chunks, jobs, plan, same_x, same_y, even_y):
    if cfg.height == cfg.oh:
        inline_x = chunks <= 4 and jobs <= 2 * cfg.cores
    else:
        inline_x = chunks <= 8 and (jobs <= 2 * cfg.cores or plan.periodic or same_x)
    aligned = cfg.ow % 64 == 0 and cfg.width < 2**20
    unbounded_x = not cfg.corners and cfg.width >= 2 * cfg.ow and aligned
    need_y_weights = not (plan.row_phase or plan.periodic or same_y or even_y)
    return inline_x, unbounded_x, need_y_weights


def _vector_macros(cfg, rows):
    """Specialize the load, compute and store macros before building a single kernel."""
    batch, channels, height, width, oh, ow, dtype, corners, cores = cfg
    sy, sx = _scale(height, oh, corners), _scale(width, ow, corners)
    half = dtype != 'float32'
    chunks = ceil(ow / 64)
    line = ceil(width / 16) * 16
    # Emit the final partial chunk before chunk zero. Its scratch padding can
    # overlap the following row; that row's valid first chunk overwrites it.
    compact = ow % (16 if half else 8) == 0
    output_stride = ow if compact else chunks * 64
    groups = ceil(oh / rows)
    jobs = batch * channels * groups
    blocks = min(cores, jobs)
    same_x, same_y, even_y = _sampling_modes(cfg)
    taps = 1 if same_y else 2
    plan = _transfer_plan(cfg, rows, line, sy, same_y)
    shuffle = _can_shuffle(width, ow, sx, chunks, half, corners)
    inline_x, unbounded_x, need_y_weights = _weight_options(cfg, chunks, jobs, plan, same_x, same_y, even_y)
    prepare_weights, column_weights = _coordinate_macros(cfg, chunks, inline_x, unbounded_x, shuffle, need_y_weights)
    load_rows = _load_macros(cfg, plan, rows, taps, same_y, sy)
    normalize_and_store, store_rows = _store_macros(cfg, rows, output_stride)
    interpolate_stripe = _stripe_interpolator(cfg, plan, rows, shuffle, normalize_and_store)
    interpolate_rows = _row_interpolator(cfg, plan, rows, shuffle, same_x, same_y, even_y, normalize_and_store)
    compute_tile = _vector_compute(cfg, plan, rows, compact, column_weights, interpolate_stripe, interpolate_rows)
    run_pipeline = _pipeline(cfg, jobs, groups, blocks, rows, load_rows, compute_tile, store_rows)
    return plan, taps, output_stride, prepare_weights, run_pipeline


def _packed_row_count(cfg):
    single_plane = cfg.planes == 1 and cfg.oh * cfg.ow >= 2048
    supported = cfg.dtype != 'float32' and not cfg.corners
    aligned = 16 <= cfg.ow <= 96 and cfg.ow % 16 == 0
    downsample = cfg.height >= 2 * cfg.oh and cfg.width >= 2 * cfg.ow
    bounded = cfg.height < 2**17 and cfg.width <= 2048
    if not all((single_plane, supported, aligned, downsample, bounded)):
        return 0
    count = 64 // gcd(cfg.ow, 64)
    return count if cfg.oh % count == 0 and cfg.oh // count >= 8 else 0


def _strided_row_count(cfg):
    supported = cfg.dtype == 'float32' and not cfg.corners
    odd_step = cfg.height % cfg.oh == 0 and (cfg.height // cfg.oh) % 2 == 1
    downsample = cfg.width >= 2 * cfg.ow and 64 <= cfg.ow <= 256
    aligned = cfg.ow % 16 == 0 and cfg.width % 8 == 0
    bounded = cfg.width <= 4096 and cfg.height < 2**20
    if not all((supported, odd_step, downsample, aligned, bounded)):
        return 0
    row_period = 64 // gcd(cfg.ow, 64)
    groups_per_plane = max(1, cfg.cores // cfg.planes)
    rows = ceil(cfg.oh / (groups_per_plane * row_period)) * row_period
    fits = rows <= min(cfg.oh, 32) and cfg.planes * ceil(cfg.oh / rows) <= 65535
    return rows if fits and (cfg.width + cfg.ow) * rows * 4 < 144 * 1024 else 0


def _row_candidates(cfg, sparse_half, item, line):
    short_output = sparse_half and cfg.oh * cfg.ow <= 2048
    single_plane = cfg.planes == 1 and cfg.height <= cfg.oh
    wide_tile = item == 2 and (short_output or single_plane) and cfg.width <= 1024
    aligned = cfg.height == cfg.oh and cfg.height <= 8192 and cfg.width == line
    half_height_tile = item == 2 and aligned and cfg.planes > 1 and not cfg.corners
    candidates = (16, 8, 4, 2, 1)
    if wide_tile:
        candidates = (32, *candidates)
    if half_height_tile:
        candidates = (64, 56, 48, 32, 24, *candidates)
    return candidates, wide_tile, half_height_tile


def _vector_row_count(cfg):
    _, _, height, width, oh, ow, dtype, _, cores = cfg
    planes = cfg.planes
    item = 4 if dtype == 'float32' else 2
    sparse_half = item == 2 and planes > 1 and height >= 2 * oh and width >= 2 * ow
    threshold = 32 if sparse_half else 240
    if planes * oh * ow <= cores * threshold or width >= 65536:
        return 0
    integral_downsample = height >= 2 * oh and height % oh == 0
    allow_partial = planes == 1 or height == oh or sparse_half or integral_downsample
    wide_transfer = item == 2 and width >= 768 and height >= 2 * oh
    return _choose_vector_rows(cfg, item, sparse_half, allow_partial, wide_transfer)


def _choose_vector_rows(cfg, item, sparse_half, allow_partial, wide_transfer):
    _, channels, _, width, oh, ow, _, _, cores = cfg
    planes = cfg.planes
    line = ceil(width / 16) * 16
    padded = ceil(ow / 64) * 64
    candidates, wide_tile, half_height_tile = _row_candidates(cfg, sparse_half, item, line)
    min_jobs = (cores + 3) // 4 if wide_tile else (cores + 1) // 2
    for row_count in candidates:
        # Bound each two-row input transfer batch for wide half-precision reductions.
        if wide_transfer and 2 * width * item * row_count > 32 * 1024:
            continue
        if half_height_tile and row_count >= 24:
            if (row_count + 2) * width * item > 48 * 1024:
                continue
            occupied = oh % row_count == 0 and planes * (oh // row_count) >= (3 * cores) // 4
            budget = 2 * row_count * (line + padded) * item + 16 * padded + 8 * channels + 8192
        else:
            budget = 2 * row_count * item * (2 * line + padded) + 12 * padded + 4 * ceil(oh / 64) * 64 + 8 * channels
            if allow_partial:
                occupied = planes * ceil(oh / row_count) >= min_jobs
            else:
                occupied = oh % row_count == 0 and planes * oh >= row_count * cores
        if occupied and budget <= 160 * 1024:
            return row_count
    return 0


@tilelang.jit(pass_configs={'tl.enable_auto_schedule': False})
def _simt_kernel(
    batch: int, channels: int, height: int, width: int, oh: int, ow: int, dtype: str, corners: bool, cores: int
):
    sy = _scale(height, oh, corners)
    sx = _scale(width, ow, corners)
    pixels = batch * channels * oh * ow
    # Each group owns complete rows in one channel plane.
    columns = min(256, 32 * ceil(ow / 32))
    stripes = ceil(ow / columns)
    rows_per_group = min(2, max(1, 256 // columns))
    lanes = columns * rows_per_group
    row_groups = ceil(oh / rows_per_group)
    jobs = batch * channels * row_groups * stripes
    group_rows = batch * channels == 1 and ow >= 32 and oh * ow > 1024
    if not group_rows:
        lanes = min(512, max(32, ceil(pixels / (32 * cores)) * 32))
        if ow < 32 and batch * channels > 1:
            lanes = 128
        jobs = ceil(pixels / lanes)
    blocks = min(jobs, 65535)
    tiles_per_block = ceil(jobs / blocks)
    integral_y = not corners and height % oh == 0 and height < 2**22
    integral_x = not corners and width % ow == 0 and width < 2**22
    dy, dx = height // oh, width // ow

    @T.macro
    def blend_pixel(image, output, plane, pixel, neighbours, weights, m, denom):
        top, left, right = neighbours
        wx, wy = weights
        if integral_x and dx % 2 == 1:
            upper = T.cast(image[plane, top, left], 'float32')
        else:
            upper = (
                T.cast(image[plane, top, left], 'float32') * (1.0 - wx)
                + T.cast(image[plane, top, right], 'float32') * wx
            )
        if integral_y and dy % 2 == 1:
            value = upper
        else:
            bottom = T.min(top + 1, height - 1)
            if integral_x and dx % 2 == 1:
                lower = T.cast(image[plane, bottom, left], 'float32')
            else:
                lower = (
                    T.cast(image[plane, bottom, left], 'float32') * (1.0 - wx)
                    + T.cast(image[plane, bottom, right], 'float32') * wx
                )
            value = upper * (1.0 - wy) + lower * wy
        if dtype == 'float16':
            output[pixel] = T.cast((value - m) / denom, dtype)
        else:
            # Same exponent split as the vector path, using scalar lane operations.
            exponent = (T.reinterpret(denom, 'uint32') >> 23) & 255
            factor = T.reinterpret(((381 - exponent) >> 1) << 23, 'float32')
            inv = T.float32(1.0) / (denom * factor)
            output[pixel] = T.cast(((value - m) * factor) * inv, dtype)

    @T.macro
    def sample_pixel(image, mean, std, output, plane, row, col, pixel):
        c = plane % channels
        m = T.cast(mean[c], 'float32')
        denom = T.cast(std[c], 'float32')
        if integral_x:
            left = col * dx + (dx - 1) // 2
            wx = T.float32(0.5 if dx % 2 == 0 else 0.0)
        else:
            if corners:
                x = T.min(T.cast(col, 'float32') * sx, width - 1.0)
            else:
                x = T.min(T.max((T.cast(col, 'float32') + 0.5) * sx - 0.5, 0.0), width - 1.0)
            left = T.max(0, T.min(T.cast(x, 'int32'), width - 1))
            wx = x - T.cast(left, 'float32')
        right = T.min(left + 1, width - 1)
        if integral_y:
            top = row * dy + (dy - 1) // 2
            wy = T.float32(0.5 if dy % 2 == 0 else 0.0)
        else:
            if corners:
                y = T.min(T.cast(row, 'float32') * sy, height - 1.0)
            else:
                y = T.min(T.max((T.cast(row, 'float32') + 0.5) * sy - 0.5, 0.0), height - 1.0)
            top = T.max(0, T.min(T.cast(y, 'int32'), height - 1))
            wy = y - T.cast(top, 'float32')
        blend_pixel(image, output, plane, pixel, (top, left, right), (wx, wy), m, denom)

    @T.macro
    def process_pixel(image, mean, std, output, job, lane):
        if group_rows:
            plane = job // (row_groups * stripes)
            row = ((job // stripes) % row_groups) * rows_per_group + lane // columns
            col = (job % stripes) * columns + lane % columns
            pixel = (plane * oh + row) * ow + col
            active = job < jobs and row < oh and col < ow
        else:
            pixel = job * lanes + lane
            plane = pixel // (oh * ow)
            row = (pixel // ow) % oh
            col = pixel % ow
            active = pixel < pixels
        if active:
            sample_pixel(image, mean, std, output, plane, row, col, pixel)

    @T.prim_func
    def main(
        image: T.Tensor((batch * channels, height, width), dtype),
        mean: T.Tensor((channels,), dtype),
        std: T.Tensor((channels,), dtype),
        output: T.Tensor((batch * channels * oh * ow,), dtype),
    ):
        with T.Kernel(blocks) as core, T.SimtVF(threads=lanes):
            lane = T.get_thread_binding()
            for turn in range(tiles_per_block):
                job = core + turn * blocks
                process_pixel(image, mean, std, output, job, lane)

    return main


@lru_cache(maxsize=128)
def get_image_resize_normalize_kernel(batch, channels, height, width, oh, ow, dtype, corners, cores):
    cfg = _Resize(batch, channels, height, width, oh, ow, dtype, corners, cores)
    count = _packed_row_count(cfg)
    if count:
        return _packed_rows_kernel(batch, channels, height, width, oh, ow, dtype, count), False
    rows = _strided_row_count(cfg)
    if rows:
        return _strided_rows_kernel(batch, channels, height, width, oh, ow, rows), False
    rows = _vector_row_count(cfg)
    if rows:
        return _vector_kernel(*cfg, rows), False
    return _simt_kernel(*cfg), True
