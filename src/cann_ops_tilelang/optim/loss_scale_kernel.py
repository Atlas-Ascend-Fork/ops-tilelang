# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT

"""Generalized TileLang kernels for AMP gradient unscale and loss scale updates."""

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

_THREADS = 64
_DISPATCH_WIDTH = 4


def _gradient_args(count: int, size, dtype: str):
    return tuple(T.arg(f'grad_{i}', T.Tensor((size,), dtype)) for i in range(count))


def _varlen_gradient_args(count: int, dtype: str):
    return tuple(T.arg(f'grad_{i}', T.Tensor((T.dynamic(f'n_{i}'),), dtype)) for i in range(count))


def _init_meta_macro(count: int, tile: int):
    """Unrolled compile-time macro that records per-tensor lengths and active bulk tiles in UB."""
    if count == 0:

        @T.macro
        def noop(grads, n_arr, bulk_arr, active_g, active_bulk, state):
            state[0] = 0
            state[1] = 0
            state[2] = 0

        return noop
    prev = _init_meta_macro(count - 1, tile)
    idx = count - 1

    @T.macro
    def step(grads, n_arr, bulk_arr, active_g, active_bulk, state):
        prev(grads, n_arr, bulk_arr, active_g, active_bulk, state)
        # Keep each dynamic extent's name distinct in the generated PTO launch signature.
        n_arr[idx] = grads[idx].shape[0]
        ti = grads[idx].shape[0] // tile
        bi = ti * tile
        bulk_arr[idx] = bi
        if bi > 0:
            pos = state[1]
            active_g[pos] = idx
            active_bulk[pos] = bi
            state[1] = pos + 1
        state[0] = state[0] + ti
        if bi < grads[idx].shape[0]:
            state[2] = 1

    return step


def _copy_tree(lo: int, hi: int, chunk: int, store: bool):
    """Select one gradient tensor from a compile-time slice [lo, hi) via binary dispatch."""
    if hi - lo == 1:

        @T.macro
        def leaf(grads, group, start, values, slot):
            stop = start + chunk
            if store:
                T.copy(values[slot, :chunk], grads[lo][start:stop], l2_cache_ctrl='NORMAL_LV')
            else:
                T.copy(grads[lo][start:stop], values[slot, :chunk])

        return leaf
    mid = (lo + hi) // 2
    left = _copy_tree(lo, mid, chunk, store)
    right = _copy_tree(mid, hi, chunk, store)

    @T.macro
    def branch(grads, group, start, values, slot):
        if group < mid:
            left(grads, group, start, values, slot)
        else:
            right(grads, group, start, values, slot)

    return branch


@T.macro
def _set_found_inf(flag_bits):
    """Publish exactly 1.0f, including when the previous flag contains NaN."""
    T.atomic_min(flag_bits[0], T.int32(0x3F800000))
    T.atomic_max(flag_bits[0], T.int32(0x3F800000))
    T.ascend_threadfence()


@T.macro
def _unscale_tail_lanes(grad, tail_start, tail_len, lane, scale, flag_bits, dtype):
    bad = T.alloc_var(T.int32, init=0)
    for wave in T.serial((tail_len + _THREADS - 1) // _THREADS):
        offset = wave * _THREADS + lane
        if offset < tail_len:
            pos = tail_start + offset
            value = T.cast(grad[pos], T.float32)
            bits = T.reinterpret('uint32', value)
            if (bits & T.uint32(0x7F800000)) == T.uint32(0x7F800000):
                bad = 1
            grad[pos] = T.cast(value * scale, dtype)
    if bad != 0:
        _set_found_inf(flag_bits)


def _tail_tree(lo: int, hi: int, dtype: str):
    """Unscale [tail_start, tail_start + tail_len) of one gradient in [lo, hi) inside SimtVF."""
    if hi - lo == 1:

        @T.macro
        def leaf(grads, group, tail_start, tail_len, lane, scale, flag_bits):
            _unscale_tail_lanes(grads[lo], tail_start, tail_len, lane, scale, flag_bits, dtype)

        return leaf
    mid = (lo + hi) // 2
    left = _tail_tree(lo, mid, dtype)
    right = _tail_tree(mid, hi, dtype)

    @T.macro
    def branch(grads, group, tail_start, tail_len, lane, scale, flag_bits):
        if group < mid:
            left(grads, group, tail_start, tail_len, lane, scale, flag_bits)
        else:
            right(grads, group, tail_start, tail_len, lane, scale, flag_bits)

    return branch


def _partition_dispatch(count: int, tree, *parameters, start: int = 0):
    """Build the four-way dispatch on the host; only the group tests run on device."""
    stop = min(start + _DISPATCH_WIDTH, count)
    branch = tree(start, stop, *parameters)
    if stop == count:
        if start == 0:
            return branch

        @T.macro
        def last(grads, group, *arguments):
            if group >= start:
                branch(grads, group, *arguments)

        return last

    remaining = _partition_dispatch(count, tree, *parameters, start=stop)

    @T.macro
    def dispatch(grads, group, *arguments):
        if group // _DISPATCH_WIDTH == start // _DISPATCH_WIDTH:
            branch(grads, group, *arguments)
        remaining(grads, group, *arguments)

    return dispatch


def _simd_unscale(
    buf,
    width: int,
    dtype: str,
    factor,
    highest,
    flag_slot: int = 0,
    *,
    buf_slot: int | None = None,
    fresh: bool = False,
):
    """Detect non-finite values in original elements and unscale in place in 1D or 2D UB."""
    unroll2 = width >= 128 and width % 128 == 0
    narrow = dtype != 'float32'

    if buf_slot is None:
        if narrow:

            @T.macro
            def load_lane(offset):
                return S.vcvt(S.vld(buf[offset], dist='UNPK_B16'), T.float32, part=0)

            @T.macro
            def store_lane(offset, product):
                S.vsts(buf[offset], S.vcvt(product, dtype), dist='PK_B32')

        else:

            @T.macro
            def load_lane(offset):
                return S.vld(buf[offset])

            @T.macro
            def store_lane(offset, product):
                S.vsts(buf[offset], product)

    elif narrow:

        @T.macro
        def load_lane(offset):
            return S.vcvt(S.vld(buf[buf_slot, offset], dist='UNPK_B16'), T.float32, part=0)

        @T.macro
        def store_lane(offset, product):
            S.vsts(buf[buf_slot, offset], S.vcvt(product, dtype), dist='PK_B32')

    else:

        @T.macro
        def load_lane(offset):
            return S.vld(buf[buf_slot, offset])

        @T.macro
        def store_lane(offset, product):
            S.vsts(buf[buf_slot, offset], product)

    @T.macro
    def run():
        with T.SimdVF():
            mask = S.pset(32, 'PAT_ALL')
            multiplier = S.vld(factor[0], dist='BRC_B32')
            clear_sign = S.vdup(0x7FFFFFFF, T.int32, mask)
            mx0 = S.alloc_var(T.int32)
            if fresh:  # noqa: SIM108
                mx0 = S.vdup(0, T.int32, mask)
            else:
                mx0 = S.vld(highest[flag_slot], dist='BRC_B32')
            if unroll2:
                mx1 = S.alloc_var(T.int32)
                mx1 = S.vdup(0, T.int32, mask)
                for idx in T.serial(width // 128):
                    i0 = idx * 128
                    i1 = i0 + 64
                    v0 = load_lane(i0)
                    v1 = load_lane(i1)
                    b0 = S.vand(T.reinterpret(v0, 'int32x64'), clear_sign, mask)
                    b1 = S.vand(T.reinterpret(v1, 'int32x64'), clear_sign, mask)
                    mx0 = S.vmax(mx0, b0, mask)
                    mx1 = S.vmax(mx1, b1, mask)
                    store_lane(i0, S.vmul(v0, multiplier, mask))
                    store_lane(i1, S.vmul(v1, multiplier, mask))
                mx0 = S.vmax(mx0, mx1, mask)
            else:
                for idx in T.serial(width // 64):
                    i = idx * 64
                    value = load_lane(i)
                    bits = S.vand(T.reinterpret(value, 'int32x64'), clear_sign, mask)
                    mx0 = S.vmax(mx0, bits, mask)
                    store_lane(i, S.vmul(value, multiplier, mask))
            S.vsts(highest[flag_slot], S.vcmax(mx0, mask), dist='ONEPT_B32')

    return run


def _list_tile_step(load_tile, store_tile, buf, tile, dtype, factor, highest):
    """Move and unscale one tile; each ring slot owns its matching DMA/vector events."""
    compute_0 = _simd_unscale(buf, tile, dtype, factor, highest, 0, buf_slot=0)
    compute_1 = _simd_unscale(buf, tile, dtype, factor, highest, 1, buf_slot=1)
    compute_2 = _simd_unscale(buf, tile, dtype, factor, highest, 2, buf_slot=2)

    @T.macro
    def run(grads, step, group, start):
        slot = step % 3
        if slot == 0:
            T.ascend_wait_flag('MTE3_MTE2', 0)
        elif slot == 1:
            T.ascend_wait_flag('MTE3_MTE2', 1)
        else:
            T.ascend_wait_flag('MTE3_MTE2', 2)
        load_tile(grads, group, start, buf, slot)
        if slot == 0:
            T.ascend_set_flag('MTE2_V', 0)
            T.ascend_wait_flag('MTE2_V', 0)
            compute_0()
            T.ascend_set_flag('V_MTE3', 0)
            T.ascend_wait_flag('V_MTE3', 0)
        elif slot == 1:
            T.ascend_set_flag('MTE2_V', 1)
            T.ascend_wait_flag('MTE2_V', 1)
            compute_1()
            T.ascend_set_flag('V_MTE3', 1)
            T.ascend_wait_flag('V_MTE3', 1)
        else:
            T.ascend_set_flag('MTE2_V', 2)
            T.ascend_wait_flag('MTE2_V', 2)
            compute_2()
            T.ascend_set_flag('V_MTE3', 2)
            T.ascend_wait_flag('V_MTE3', 2)
        store_tile(grads, group, start, buf, slot)
        if slot == 0:
            T.ascend_set_flag('MTE3_MTE2', 0)
        elif slot == 1:
            T.ascend_set_flag('MTE3_MTE2', 1)
        else:
            T.ascend_set_flag('MTE3_MTE2', 2)

    return run


@T.macro
def _publish_flag_3(flag_bits, highest):
    """Atomically set found_inf to 1.0f if any ring-buffer SIMD slot saw Inf/NaN."""
    with T.SimtVF(threads=1):
        if highest[0] >= 0x7F800000 or highest[1] >= 0x7F800000 or highest[2] >= 0x7F800000:
            _set_found_inf(flag_bits)


@tilelang.jit(out_idx=None)
def get_unscale_vector_kernel(dtype: str, cores: int):
    """Generalized 3-stage ring-buffered T.Pipelined SIMD kernel for any 32B-aligned contiguous tensor."""
    # 3 stages * 32 KB/slot = 96 KB UB (<= 128 KB occupancy sweet spot):
    # - 16-bit: 16384 elems/slot (32 KB), 3-stage ring lets MTE2 / V / MTE3 run on distinct slots.
    # - float32: 8192 elems/slot (32 KB), same 96 KB UB budget.
    elem_bytes = 4 if dtype == 'float32' else 2
    block = 32768 // elem_bytes
    sub = 256
    n_sym = T.dynamic('n')

    @T.prim_func
    def unscale_vector_kernel(
        inv: T.Tensor[(1,), T.float32],
        flag: T.Tensor[(1,), T.float32],
        grad: T.Tensor[(n_sym,), dtype],
    ):
        n = grad.shape[0]
        full_blocks = n // block
        base_blks = full_blocks // cores
        extra_blks = full_blocks % cores
        rem_start = full_blocks * block
        rem_sub = (n - rem_start) // sub
        base_sub = rem_sub // cores
        extra_sub = rem_sub % cores
        tail_start = rem_start + rem_sub * sub

        with T.Kernel(cores) as core:
            flag_bits = T.make_tensor_from_addr(flag.data, (1,), T.int32)
            buf = T.alloc_shared((block,), dtype)
            factor = T.alloc_shared((8,), T.float32)
            highest = T.alloc_shared((64,), T.int32)
            T.annotate_buffer_versions({buf: 3})

            T.copy(inv[:1], factor[:1])
            with T.SimdVF():
                S.vsts(highest[0], S.vdup(0, T.int32))

            compute_block = _simd_unscale(buf, block, dtype, factor, highest, 0)
            compute_sub = _simd_unscale(buf, sub, dtype, factor, highest, 0)

            blk_begin = core * base_blks + T.min(core, extra_blks)
            blk_cnt = base_blks + T.if_then_else(core < extra_blks, 1, 0)
            for step in T.Pipelined(blk_cnt, num_stages=3):
                pos = (blk_begin + step) * block
                end = pos + block
                T.copy(grad[pos:end], buf[:block])
                compute_block()
                T.copy(buf[:block], grad[pos:end], l2_cache_ctrl='NORMAL_LV')

            sub_begin = core * base_sub + T.min(core, extra_sub)
            sub_cnt = base_sub + T.if_then_else(core < extra_sub, 1, 0)
            for step in T.Pipelined(sub_cnt, num_stages=3):
                pos = rem_start + (sub_begin + step) * sub
                end = pos + sub
                T.copy(grad[pos:end], buf[:sub])
                compute_sub()
                T.copy(buf[:sub], grad[pos:end], l2_cache_ctrl='NORMAL_LV')

            if core == 0 and tail_start < n:
                tail_len = n - tail_start
                with T.SimtVF(threads=_THREADS):
                    lane = T.get_thread_binding()
                    scale = inv[0]
                    _unscale_tail_lanes(grad, tail_start, tail_len, lane, scale, flag_bits, dtype)

            with T.SimtVF(threads=1):
                if highest[0] >= 0x7F800000:
                    _set_found_inf(flag_bits)

    return unscale_vector_kernel


@T.macro
def _publish_direct_flag(flag_bits, highest, core, cores, count, has_second):
    if has_second:
        with T.SimtVF(threads=1):
            if highest[0] >= 0x7F800000 or (core + cores < count and highest[1] >= 0x7F800000):
                _set_found_inf(flag_bits)
    else:
        with T.SimtVF(threads=1):
            if highest[0] >= 0x7F800000:
                _set_found_inf(flag_bits)


def _mixed_bulk_tiles(run_tile, tile):
    @T.macro
    def run(grads, active_bulk, active_g, num_active, t_begin, t_cnt):
        rem = T.alloc_var(T.int32, init=t_begin)
        a_cur = T.alloc_var(T.int32, init=0)
        s_cur = T.alloc_var(T.int32, init=0)
        cur_g = T.alloc_var(T.int32, init=0)
        cur_bulk = T.alloc_var(T.int32, init=0)
        found_start = T.alloc_var(T.int32, init=0)
        for k in T.serial(num_active):
            if found_start == 0:
                bk = active_bulk[k]
                tk = bk // tile
                if rem < tk:
                    a_cur = k
                    s_cur = rem * tile
                    cur_g = active_g[k]
                    cur_bulk = bk
                    found_start = 1
                else:
                    rem = rem - tk

        T.ascend_set_flag('MTE3_MTE2', 0)
        T.ascend_set_flag('MTE3_MTE2', 1)
        T.ascend_set_flag('MTE3_MTE2', 2)
        for step in T.serial(t_cnt):
            run_tile(grads, step, cur_g, s_cur)
            s_cur = s_cur + tile
            if s_cur == cur_bulk:
                s_cur = 0
                a_cur = a_cur + 1
                if a_cur < num_active:
                    cur_g = active_g[a_cur]
                    cur_bulk = active_bulk[a_cur]
        T.ascend_wait_flag('MTE3_MTE2', 0)
        T.ascend_wait_flag('MTE3_MTE2', 1)
        T.ascend_wait_flag('MTE3_MTE2', 2)

    return run


def _list_tail_visits(unscale_tail, count, cores, uniform):
    if uniform:

        @T.macro
        def run(grads, bulk_end, tail_len, core, inv, flag_bits):
            with T.SimtVF(threads=_THREADS):
                lane = T.get_thread_binding()
                scale = inv[0]
                for g_iter in T.serial((count + cores - 1) // cores):
                    g_idx = core + g_iter * cores
                    if g_idx < count:
                        unscale_tail(grads, g_idx, bulk_end, tail_len, lane, scale, flag_bits)

        return run

    @T.macro
    def visit_tail(grads, g_idx, start, length, inv, flag_bits):
        if length > 0:
            with T.SimtVF(threads=_THREADS):
                lane = T.get_thread_binding()
                unscale_tail(grads, g_idx, start, length, lane, inv[0], flag_bits)

    @T.macro
    def run(grads, bulk_arr, n_arr, core, inv, flag_bits):
        for g_iter in T.serial((count + cores - 1) // cores):
            g_idx = core + g_iter * cores
            if g_idx < count:
                start = bulk_arr[g_idx]
                length = n_arr[g_idx] - start
                visit_tail(grads, g_idx, start, length, inv, flag_bits)

    return run


@tilelang.jit(
    out_idx=None,
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
)
def get_unscale_list_kernel(
    count: int,
    tile: int,
    dtype: str,
    cores: int,
    single_tile: bool = False,
    uniform: bool = True,
):
    """Generalized single-launch SIMD+SimtVF kernel for aligned (uniform or mixed-length) gradient lists."""
    # Direct loop-free path when every tensor fits in one tile and each core owns at most 2 tensors.
    # Measured 1.19x-1.37x faster than the general 3-slot list kernel on Ascend 950DT for single-tile
    # small-tensor lists (e.g. 64x1024 FP16/BF16/FP32: 2.92-3.28 us vs 3.90-4.01 us).
    direct = uniform and single_tile and count <= 2 * cores
    has_second = direct and count > cores
    if direct:
        first_hi = cores if has_second else count
        load_first = _copy_tree(0, first_hi, tile, False)
        store_first = _copy_tree(0, first_hi, tile, True)
        load_second = _copy_tree(cores, count, tile, False) if has_second else None
        store_second = _copy_tree(cores, count, tile, True) if has_second else None
        size_sym = tile

        @T.prim_func
        def unscale_list_direct_kernel(inv: T.Tensor[(1,), T.float32], flag: T.Tensor[(1,), T.float32]):
            grads = _gradient_args(count, size_sym, dtype)
            with T.Kernel(cores) as core:
                flag_bits = T.make_tensor_from_addr(flag.data, (1,), T.int32)
                highest = T.alloc_shared((64,), T.int32)
                buf = T.alloc_shared((2 if has_second else 1, tile), dtype)
                factor = T.alloc_shared((8,), T.float32)

                T.copy(inv[:1], factor[:1])
                load_first(grads, core, 0, buf, 0)
                T.ascend_set_flag('MTE2_V', 0)
                if has_second and core + cores < count:
                    load_second(grads, core + cores, 0, buf, 1)
                    T.ascend_set_flag('MTE2_V', 1)

                compute_0 = _simd_unscale(buf, tile, dtype, factor, highest, 0, buf_slot=0, fresh=True)
                T.ascend_wait_flag('MTE2_V', 0)
                compute_0()
                T.ascend_set_flag('V_MTE3', 0)
                T.ascend_wait_flag('V_MTE3', 0)
                store_first(grads, core, 0, buf, 0)

                if has_second:
                    compute_1 = _simd_unscale(buf, tile, dtype, factor, highest, 1, buf_slot=1, fresh=True)
                    if core + cores < count:
                        T.ascend_wait_flag('MTE2_V', 1)
                        compute_1()
                        T.ascend_set_flag('V_MTE3', 1)
                        T.ascend_wait_flag('V_MTE3', 1)
                        store_second(grads, core + cores, 0, buf, 1)

                T.ascend_pipe_barrier('PIPE_ALL')
                _publish_direct_flag(flag_bits, highest, core, cores, count, has_second)

        return unscale_list_direct_kernel

    load_tile = _partition_dispatch(count, _copy_tree, tile, False)
    store_tile = _partition_dispatch(count, _copy_tree, tile, True)
    unscale_tail = _partition_dispatch(count, _tail_tree, dtype)
    visit_tails = _list_tail_visits(unscale_tail, count, cores, uniform)
    if uniform:
        size_sym = T.dynamic('n')

        @T.prim_func
        def unscale_list_kernel(inv: T.Tensor[(1,), T.float32], flag: T.Tensor[(1,), T.float32]):
            grads = _gradient_args(count, size_sym, dtype)
            n = grads[0].shape[0]
            tiles_per_grad = n // tile
            bulk_end = tiles_per_grad * tile
            total_tiles = count * tiles_per_grad
            base_tiles = total_tiles // cores
            extra_tiles = total_tiles % cores

            with T.Kernel(cores) as core:
                flag_bits = T.make_tensor_from_addr(flag.data, (1,), T.int32)
                highest = T.alloc_shared((64,), T.int32)
                buf = T.alloc_shared((3, tile), dtype)
                factor = T.alloc_shared((8,), T.float32)

                with T.SimdVF():
                    S.vsts(highest[0], S.vdup(0, T.int32))
                T.copy(inv[:1], factor[:1])
                T.ascend_pipe_barrier('PIPE_ALL')

                run_tile = _list_tile_step(load_tile, store_tile, buf, tile, dtype, factor, highest)

                t_begin = core * base_tiles + T.min(core, extra_tiles)
                t_cnt = base_tiles + T.if_then_else(core < extra_tiles, 1, 0)
                g_cur = T.alloc_var(T.int32)
                s_cur = T.alloc_var(T.int32)
                g_cur = t_begin // tiles_per_grad
                s_cur = (t_begin % tiles_per_grad) * tile

                T.ascend_set_flag('MTE3_MTE2', 0)
                T.ascend_set_flag('MTE3_MTE2', 1)
                T.ascend_set_flag('MTE3_MTE2', 2)
                for step in T.serial(t_cnt):
                    run_tile(grads, step, g_cur, s_cur)
                    s_cur = s_cur + tile
                    if s_cur == bulk_end:
                        s_cur = 0
                        g_cur = g_cur + 1
                T.ascend_wait_flag('MTE3_MTE2', 0)
                T.ascend_wait_flag('MTE3_MTE2', 1)
                T.ascend_wait_flag('MTE3_MTE2', 2)

                T.ascend_pipe_barrier('PIPE_ALL')
                _publish_flag_3(flag_bits, highest)

                if bulk_end < n:
                    tail_len = n - bulk_end
                    visit_tails(grads, bulk_end, tail_len, core, inv, flag_bits)

        return unscale_list_kernel

    init_meta = _init_meta_macro(count, tile)
    meta_cap = max(64, ((count + 7) // 8) * 8)

    @T.prim_func
    def unscale_list_kernel(inv: T.Tensor[(1,), T.float32], flag: T.Tensor[(1,), T.float32]):
        grads = _varlen_gradient_args(count, dtype)
        with T.Kernel(cores) as core:
            flag_bits = T.make_tensor_from_addr(flag.data, (1,), T.int32)
            highest = T.alloc_shared((64,), T.int32)
            buf = T.alloc_shared((3, tile), dtype)
            factor = T.alloc_shared((8,), T.float32)
            n_arr = T.alloc_shared((meta_cap,), T.int32)
            bulk_arr = T.alloc_shared((meta_cap,), T.int32)
            active_g = T.alloc_shared((meta_cap,), T.int32)
            active_bulk = T.alloc_shared((meta_cap,), T.int32)
            state = T.alloc_shared((8,), T.int32)

            with T.SimdVF():
                S.vsts(highest[0], S.vdup(0, T.int32))
            T.copy(inv[:1], factor[:1])
            init_meta(grads, n_arr, bulk_arr, active_g, active_bulk, state)
            T.ascend_pipe_barrier('PIPE_ALL')

            total_tiles = state[0]
            num_active = state[1]
            has_tail = state[2]

            run_tile = _list_tile_step(load_tile, store_tile, buf, tile, dtype, factor, highest)

            base_tiles = total_tiles // cores
            extra_tiles = total_tiles % cores
            t_begin = core * base_tiles + T.min(core, extra_tiles)
            t_cnt = base_tiles + T.if_then_else(core < extra_tiles, 1, 0)

            run_bulk = _mixed_bulk_tiles(run_tile, tile)
            run_bulk(grads, active_bulk, active_g, num_active, t_begin, t_cnt)

            T.ascend_pipe_barrier('PIPE_ALL')
            _publish_flag_3(flag_bits, highest)

            if has_tail != 0:
                visit_tails(grads, bulk_arr, n_arr, core, inv, flag_bits)

    return unscale_list_kernel


@T.macro
def _scalar_lane(grad, full_waves, step, lane_off, rem_start, rem_len, scale, flag_bits, dtype):
    bad = T.alloc_var(T.int32, init=0)
    for wave in T.serial(full_waves):
        index = wave * step + lane_off
        value = T.cast(grad[index], T.float32)
        bits = T.reinterpret('uint32', value)
        if (bits & T.uint32(0x7F800000)) == T.uint32(0x7F800000):
            bad = 1
        grad[index] = T.cast(value * scale, dtype)
    if lane_off < rem_len:
        index = rem_start + lane_off
        value = T.cast(grad[index], T.float32)
        bits = T.reinterpret('uint32', value)
        if (bits & T.uint32(0x7F800000)) == T.uint32(0x7F800000):
            bad = 1
        grad[index] = T.cast(value * scale, dtype)
    if bad != 0:
        _set_found_inf(flag_bits)


@tilelang.jit(out_idx=None)
def get_unscale_scalar_kernel(dtype: str, cores: int):
    """Generalized fallback SimtVF kernel for unaligned or arbitrary-size tensors."""
    n_sym = T.dynamic('n')

    @T.prim_func
    def unscale_scalar_kernel(
        grad: T.Tensor[(n_sym,), dtype],
        inv: T.Tensor[(1,), T.float32],
        flag: T.Tensor[(1,), T.float32],
    ):
        n = grad.shape[0]
        step = _THREADS * cores
        full_waves = n // step
        rem_start = full_waves * step
        rem_len = n - rem_start

        with T.Kernel(cores) as core:
            flag_bits = T.make_tensor_from_addr(flag.data, (1,), T.int32)
            with T.SimtVF(threads=_THREADS):
                lane = T.get_thread_binding()
                lane_off = core * _THREADS + lane
                scale = inv[0]
                _scalar_lane(grad, full_waves, step, lane_off, rem_start, rem_len, scale, flag_bits, dtype)

    return unscale_scalar_kernel


@tilelang.jit(out_idx=None)
def get_amp_update_scale_kernel(dtype: str):
    """Runtime-parameterized AMP loss-scale update kernel (one compilation per dtype)."""

    @T.prim_func
    def amp_update_scale_kernel(
        scale: T.Tensor[(1,), dtype],
        tracker: T.Tensor[(1,), T.int32],
        found_inf: T.Tensor[(1,), dtype],
        new_scale: T.Tensor[(1,), dtype],
        new_tracker: T.Tensor[(1,), T.int32],
        growth_bits: T.int32,
        backoff_bits: T.int32,
        interval: T.int32,
    ):
        with T.Kernel(1):  # noqa: SIM117 -- distinct TileLang device and SIMT scopes
            with T.SimtVF(threads=1):
                value = T.cast(scale[0], T.float32)
                flag = T.cast(found_inf[0], T.float32)
                if flag != 0.0:
                    new_scale[0] = T.cast(value * T.reinterpret('float32', T.cast(backoff_bits, T.uint32)), dtype)
                    new_tracker[0] = 0
                elif tracker[0] == interval - 1:
                    grown = value * T.reinterpret('float32', T.cast(growth_bits, T.uint32))
                    bits = T.reinterpret('uint32', grown)
                    finite = (bits & T.uint32(0x7F800000)) != T.uint32(0x7F800000)
                    new_scale[0] = T.if_then_else(finite, T.cast(grown, dtype), scale[0])
                    new_tracker[0] = 0
                else:
                    new_scale[0] = scale[0]
                    new_tracker[0] = tracker[0] + 1

    return amp_update_scale_kernel
