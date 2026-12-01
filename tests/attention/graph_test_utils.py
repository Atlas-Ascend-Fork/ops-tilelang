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

"""Small utilities shared by attention graph tests; no collected cases."""

from contextlib import contextmanager
from functools import wraps
from importlib import import_module

import pytest
import torch
from tilelang import tvm

from cann_ops_tilelang import config

CORE_CONFIG_PHASES = ('default', 'reduced', 'same', 'invalid_ai', 'reset', 'cap', 'changed_cap', 'unset')


@contextmanager
def capture_graph_events(events):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        yield
        torch.npu.synchronize()
    counts = {event.key: event.count for event in profile.key_averages()}
    events.append({name: counts.get(name, 0) for name in ('acl_graph_capture', 'acl_graph_replay', 'fx_run_eagerly')})


def assert_capture_and_replay(events):
    assert events[0]['acl_graph_capture'] > 0, events
    assert all(item['acl_graph_replay'] > 0 for item in events[1:]), events
    assert not any(item['fx_run_eagerly'] for item in events), events


def assert_core_config_graphs(events, *, has_work=True):
    if not has_work:
        return
    for phase, _, event in events:
        assert event['fx_run_eagerly'] == 0 and event['acl_graph_replay'] > 0, (phase, event)
        if phase in ('same', 'invalid_ai'):
            assert event['acl_graph_capture'] == 0, (phase, event)
        else:
            assert event['acl_graph_capture'] > 0, (phase, event)


def track_kernel_cores(monkeypatch, module_name, factory_name, *, n_seq=None):
    """Inspect actual factory results without bypassing any JIT caches."""
    module = import_module(f'cann_ops_tilelang.attention.{module_name}')
    factory = getattr(module, factory_name)
    records = []
    tir = tvm.tirx

    @wraps(factory)
    def tracked(*args, **kwargs):
        kernel = factory(*args, **kwargs)
        grids = []

        def visit(node):
            if (
                isinstance(node, tir.For)
                and node.thread_binding is not None
                and node.thread_binding.thread_tag == 'blockIdx.x'
            ):
                bindings = {}

                def bind_sequence_count(expr):
                    if isinstance(expr, tir.Var) and expr.name == 'n_seq' and n_seq is not None:
                        bindings[expr] = tir.IntImm(expr.dtype, n_seq)

                tir.stmt_functor.post_order_visit(node.extent, bind_sequence_count)
                extent = tvm.arith.Analyzer().simplify(tir.stmt_functor.substitute(node.extent, bindings))
                assert isinstance(extent, tir.IntImm), str(extent)
                grids.append(int(extent))

        tir.stmt_functor.post_order_visit(kernel.prim_func.body, visit)
        records.append((config.get_num_vector_cores(), grids))
        return kernel

    monkeypatch.setattr(module, factory_name, tracked)
    return records


def assert_kernel_core_counts(records, *, max_tasks=None):
    assert records
    for requested, grids in records:
        expected = requested if max_tasks is None else min(requested, max_tasks)
        assert grids == [expected], (requested, grids, max_tasks)


@contextmanager
def core_configuration_session(monkeypatch):
    torch.compiler.reset()
    try:
        with monkeypatch.context() as environment:
            environment.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
            config.reset_runtime_config()
            default_ai_cores = config.get_num_ai_cores()
            assert default_ai_cores >= 8
            yield default_ai_cores, environment
    finally:
        config.reset_runtime_config()
        torch.compiler.reset()


def apply_core_phase(phase, default_ai_cores, environment):
    if phase in ('reduced', 'same'):
        config.set_num_ai_cores(default_ai_cores - 2)
    elif phase == 'invalid_ai':
        with pytest.raises(ValueError):
            config.set_num_ai_cores(0)
    elif phase == 'reset':
        config.reset_runtime_config()
    elif phase in ('cap', 'changed_cap'):
        reduction = 8 if phase == 'cap' else 12
        environment.setenv('OPS_TILELANG_NUM_VECTOR_CORES', str(2 * default_ai_cores - reduction))
        config.clear_runtime_caches()
    elif phase == 'unset':
        environment.delenv('OPS_TILELANG_NUM_VECTOR_CORES')
        config.clear_runtime_caches()


def decode_compile_inputs(n_seq=2):
    sq = 2 - torch.arange(n_seq, dtype=torch.int32) % 2
    sk = sq + 2
    cu = sq.cumsum(0, dtype=torch.int32)
    blocks = torch.arange(n_seq, dtype=torch.int32) + 7
    offsets = torch.arange(n_seq + 1, dtype=torch.int32)
    placeholder = torch.arange(n_seq) % 2 == 1
    return tuple(tensor.to('npu') for tensor in (sq, sk, cu, blocks, offsets, placeholder))


def decode_compile_outputs(names, max_num_blocks=2, total_q=3):
    bool_names = {'valid_token_mask', 'gate_force_random', 'fix_routing_mask'}
    pair_names = {'kv_ca_index_offset_len_4', 'kv_ca_index_offset_len_128', 'kv_swa_index_offset_len'}
    result = {}
    for name in names:
        shape = (
            (total_q, max_num_blocks)
            if name == 'block_tables_out'
            else (total_q, 2)
            if name in pair_names
            else (total_q,)
        )
        result[name] = torch.zeros(shape, dtype=torch.bool if name in bool_names else torch.int32, device='npu')
    return result
