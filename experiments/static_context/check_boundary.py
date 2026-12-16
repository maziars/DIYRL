"""Check both missing cross-rank gradient directions on a loaded Qwen3.5 learner."""

import json

import torch
from megatron.core import mpu
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.utils import unwrap_model
from slime_plugins.models.qwen3_5 import Attention

from diyrl.long_context.layout import zigzag
from diyrl.long_context.spec import ContextGDN


def check(learner):
    """Use unsharded FLA on the identical weights and input as the reference."""
    rank = mpu.get_context_parallel_rank()
    layer = unwrap_model(learner.models[0]).decoder.layers[0].self_attention
    if not isinstance(layer, ContextGDN):
        raise ValueError("Expected the static two-Spark GDN model spec")
    n = 2048
    rng = torch.Generator(device="cuda").manual_seed(789)
    x = torch.randn((n, 1, 2560), device="cuda", dtype=torch.bfloat16, generator=rng) * 0.05
    cu = torch.tensor([0, n], device="cuda", dtype=torch.int32)
    params = PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=n, max_seqlen_kv=n
    )
    selected = layer.args.diyrl_gdn
    try:
        for boundary, peer in ((512, 0), (1536, 1)):
            upstream = torch.zeros_like(x)
            upstream[boundary] = torch.randn(
                upstream[boundary].shape, device="cuda", dtype=x.dtype, generator=rng
            )
            ref_input = x.detach().requires_grad_()
            ref = layer.hf_forward(ref_input.transpose(0, 1), params).transpose(0, 1)
            full_grad = torch.autograd.grad(ref, ref_input, upstream)[0]
            expected = zigzag(full_grad, (n,), rank).float()
            assert expected.norm() > 0
            for mode in ("stock", "gather", "heads"):
                layer.args.diyrl_gdn = mode
                forward = Attention.forward if mode == "stock" else ContextGDN.forward
                inp = zigzag(x, (n,), rank).detach().requires_grad_()
                actual, _ = forward(layer, inp, None, packed_seq_params=params)
                torch.testing.assert_close(actual, zigzag(ref.detach(), (n,), rank), rtol=0, atol=0)
                grad = torch.autograd.grad(actual, inp, zigzag(upstream, (n,), rank))[0].float()
                rel = float((grad - expected).norm() / expected.norm())
                print(
                    json.dumps(
                        dict(
                            mode=mode,
                            rank=rank,
                            boundary=boundary,
                            relative_l2=rel,
                            norm=float(grad.norm()),
                            reference=float(expected.norm()),
                        )
                    ),
                    flush=True,
                )
                if mode == "stock" and rank == peer:
                    assert grad.count_nonzero() == 0, "Revisit the negative control on an upstream update"
                else:
                    assert rel < 0.02, "Unexpected GDN adjoint error on a frozen layer"
    finally:
        layer.args.diyrl_gdn = selected
