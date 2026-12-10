"""CPU contract tests for the migrated Compressor wrapper and oracle."""

import torch

from flashinfer.operators.attention.compressor import cases
from flashinfer.operators.attention.compressor.operator import OPERATOR, infer


def _metadata_case(shape=(6, 5120), cmp_ratio=2, cache_mode=2, grad_enabled=False):
    x = torch.empty(shape, dtype=torch.bfloat16)
    wkv = torch.empty((512, 5120), dtype=torch.bfloat16)
    return dict(
        x=x, wkv=wkv, wgate=wkv.clone(), state_cache=torch.empty((4, 128, 1024)),
        norm_weight=torch.ones((512,), dtype=torch.bfloat16),
        ape=None, state_block_table=torch.empty((1,), dtype=torch.int32),
        cu_seqlens=torch.tensor([0, 6], dtype=torch.int32),
        seqused=torch.tensor([6], dtype=torch.int32),
        start_pos=torch.tensor([0], dtype=torch.int32), cmp_ratio=cmp_ratio,
        coff=1, cache_mode=cache_mode, state_cache_stride_dim0=131072,
        grad_enabled=grad_enabled,
    )


def test_token_aligned_metadata_only_for_a2_ring_decode():
    invocation = infer(_metadata_case(), None)
    assert tuple(invocation.outputs[0].shape) == (6, 512)
    assert tuple(invocation.outputs[1].shape) == (4, 2, 512)
    ordinary = infer(_metadata_case(cache_mode=1), None)
    assert tuple(ordinary.outputs[0].shape) == (4, 512)
    grads = infer(_metadata_case(grad_enabled=True), None)
    assert tuple(grads.outputs[0].shape) == (4, 512)


def test_bsh_and_th_metadata():
    args = _metadata_case(shape=(6, 4, 5120), cmp_ratio=4)
    args["cu_seqlens"] = None
    args["state_block_table"] = torch.empty((6, 2), dtype=torch.int32)
    invocation = infer(args, None)
    assert tuple(invocation.outputs[0].shape) == (6, 1, 512)
    assert tuple(invocation.outputs[1].shape) == (6, 1, 4, 512)


def test_cpu_oracle_shapes_and_softmax():
    configuration = cases.CASE_PARAMETERS[0]
    expected = cases.golden_with_ratio(
        torch.randn((6, 5120)), torch.randn((512, 5120)) * 0.01,
        torch.randn((512, 5120)) * 0.01, torch.ones((512,)), configuration["cmp_ratio"])
    assert tuple(expected[0].shape) == (3, 512)
    assert tuple(expected[1].shape) == (3, 2, 512)
    torch.testing.assert_close(expected[1].sum(1), torch.ones((3, 512)))


def test_cpu_oracle_rms_norm_is_independent_per_128_channels():
    values = torch.randn((7, 512)) * 3 + 4
    weight = torch.rand((512,)) * 0.5 + 0.75
    normalized = cases.rms_norm_chunks(values, weight)
    segments = normalized.reshape(7, 4, 128)
    expected = values.reshape(7, 4, 128) * torch.rsqrt(
        values.reshape(7, 4, 128).square().mean(-1, keepdim=True) + 1.0e-6
    ) * weight.reshape(4, 128)
    torch.testing.assert_close(segments, expected, atol=2e-6, rtol=2e-6)
