"""Qwen3.5-4B text block spec. All parameters keep their upstream names and ownership."""

from copy import deepcopy

import torch
import torch.distributed as dist
import torch.nn.functional as F
from fla.modules.conv.causal_conv1d import causal_conv1d
from megatron.core import mpu
from megatron.core.transformer.spec_utils import ModuleSpec
from slime_plugins.models import qwen3_5
from torch.nn.attention import SDPBackend, sdpa_kernel

from diyrl.gb10 import compat

from .layout import Gather, chronological, heads, lengths_for, tokens, zigzag


class ContextGDN(qwen3_5.Attention):
    def forward(self, hidden_states, attention_mask=None, *args, packed_seq_params=None, **kwargs):
        if attention_mask is not None or hidden_states.ndim != 3 or hidden_states.shape[1] != 1:
            raise ValueError("GDN requires packed self attention without an explicit mask")
        group = mpu.get_context_parallel_group()
        rank = dist.get_rank(group)
        lengths = lengths_for(packed_seq_params, hidden_states.size(0), group)
        if getattr(self.args, "diyrl_gdn", "heads") == "gather":
            full = chronological(Gather.apply(hidden_states, group), lengths)
            y = self.hf_forward(full.transpose(0, 1), packed_seq_params)
            return zigzag(y.transpose(0, 1), lengths, rank), None

        gdn = self.linear_attn
        if (
            gdn.num_k_heads % 2
            or gdn.num_v_heads % gdn.num_k_heads
            or gdn.conv1d.bias is not None
            or gdn.gdn_backend != "fla"
        ):
            raise ValueError("Expected even key heads, grouped value heads and bias-free FLA convolution")
        x = self.input_layernorm(hidden_states[:, 0])
        n = x.shape[0]
        dims = (gdn.key_dim, gdn.key_dim, gdn.value_dim)
        # Q, K and V use separate contiguous head ranges. Exchange projected
        # heads, leaving the residual stream, Z gate and output projection local.
        projected = gdn.in_proj_qkv(x).split(dims, dim=-1)
        qkv = torch.cat([heads(p, lengths, group) for p in projected], dim=-1).unsqueeze(0)
        weights = gdn.conv1d.weight[:, 0, :].split(dims, dim=0)
        local_weight = torch.cat([w.chunk(2, dim=0)[rank] for w in weights], dim=0)
        cu = packed_seq_params.cu_seqlens_q
        conv, _ = causal_conv1d(
            x=qkv,
            weight=local_weight,
            bias=None,
            activation=gdn.conv1d.activation,
            backend=gdn.conv1d.backend,
            cu_seqlens=cu,
        )
        q, k, v = conv.split([d // 2 for d in dims], dim=-1)
        repeat = gdn.num_v_heads // gdn.num_k_heads
        q = q.reshape(1, 2 * n, -1, gdn.head_k_dim).repeat_interleave(repeat, dim=2)
        k = k.reshape(1, 2 * n, -1, gdn.head_k_dim).repeat_interleave(repeat, dim=2)
        v = v.reshape(1, 2 * n, -1, gdn.head_v_dim)
        # GB10's narrow BF16 GEMMs can change reduction order below 512
        # rows. A few changed gate values compound through the recurrence.
        # Pad only the two gate projections. Discard the extra rows before
        # communicating or computing any gate, attention or recurrent state.
        gate_input = F.pad(x, (0, 0, 0, 512 - n)) if n < 512 else x
        beta = heads(gdn.in_proj_b(gate_input)[:n].sigmoid(), lengths, group).unsqueeze(0)
        g = -gdn.A_log.float().exp() * F.softplus(gdn.in_proj_a(gate_input)[:n].float() + gdn.dt_bias)
        out, _ = gdn.chunk_gated_delta_rule(
            q,
            k,
            v,
            g=heads(g, lengths, group).unsqueeze(0),
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
        )
        z = gdn.in_proj_z(x).reshape(-1, gdn.head_v_dim)
        local = tokens(out.reshape(2 * n, -1), lengths, group).reshape(-1, gdn.head_v_dim)
        return gdn.out_proj(gdn.norm(local, z).view(n, 1, -1)), None


class PackedFlashAttention(torch.nn.Module):
    """Use the GB10 Flash SDPA kernel after Megatron applies per-row RoPE."""

    def __init__(self, config, layer_number, attn_mask_type, attention_type, **kwargs):
        super().__init__()
        if attention_type != "self" or config.attention_dropout:
            raise ValueError("Only causal self attention with dropout disabled is supported")

    def forward(
        self,
        query,
        key,
        value,
        attention_mask,
        attn_mask_type=None,
        attention_bias=None,
        packed_seq_params=None,
        **kwargs,
    ):
        if (
            attention_mask is not None
            or attention_bias is not None
            or query.ndim != 3
            or query.shape[1:] != (16, 256)
            or key.shape[1:] != (4, 256)
            or key.shape != value.shape
        ):
            raise ValueError("Expected Qwen3.5-4B THD grouped-query attention with no explicit mask or bias")
        group = mpu.get_context_parallel_group()
        lengths = lengths_for(packed_seq_params, query.size(0), group)

        def redistribute(x):
            n, h, d = x.shape
            y = heads(x.reshape(n, -1), lengths, group).view(1, 2 * n, h // 2, d)
            return y.transpose(1, 2).split(lengths, dim=2)

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            rows = [
                F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True, dropout_p=0.0)
                .transpose(1, 2)
                .reshape(q.size(2), -1)
                for q, k, v in zip(*map(redistribute, (query, key, value)), strict=True)
            ]
        return tokens(rows[0] if len(rows) == 1 else torch.cat(rows), lengths, group)


def get_spec(args, config, vp_stage=None):
    if args.context_parallel_size == 1:
        return qwen3_5.get_qwen3_5_spec(args, config, vp_stage)
    if (
        mpu.get_context_parallel_world_size() != 2
        or dist.get_world_size() != 2
        or args.context_parallel_size != 2
        or args.tensor_model_parallel_size != 1
        or args.pipeline_model_parallel_size != 1
        or args.sequence_parallel
        or args.allgather_cp
        or args.num_layers != 32
        or args.hidden_size != 2560
        or args.num_experts
        or args.hidden_dropout
        or args.attention_dropout
        or getattr(args, "diyrl_gdn", "heads") not in ("heads", "gather")
    ):
        raise ValueError(
            "Static CP requires the dense Qwen3.5-4B text model, TP=PP=DP=1, CP=2 and zero dropout"
        )
    compat.check(compat.QWEN, qwen3_5)
    block = qwen3_5.get_qwen3_5_spec(args, config, vp_stage)
    linear = 0
    for index, layer in enumerate(block.layer_specs):
        # Megatron shares some spec objects between layers.
        layer = block.layer_specs[index] = deepcopy(layer)
        attn = layer.submodules.self_attention
        if attn.module is qwen3_5.Attention:
            attn.module = ContextGDN
            linear += 1
        else:
            attn.submodules.core_attention = ModuleSpec(module=PackedFlashAttention)
    if len(block.layer_specs) != 32 or linear != 24:
        raise ValueError("Expected 24 Gated DeltaNet and eight full-attention layers")
    return block
