"""Run with the optional Qwen3.5 row-SDPA experiment installed."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.mlx.kv_cache import (
    BatchedDecodeContext, ContiguousAttentionKVCache, MLXAttentionWrapper, patch_model_attention,
)


class IdentityRope:
    def __call__(self, x, *, offset):
        return x


class TinyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_heads = self.n_kv_heads = 1
        self.head_dim = 32
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Identity()
        self.k_proj = nn.Identity()
        self.v_proj = nn.Identity()
        self.o_proj = nn.Identity()
        self.rope = IdentityRope()


class TrueLengthSDPATests(unittest.TestCase):
    def test_only_explicit_qwen35_full_attention_uses_separate_sdpa(self):
        for model_type, enabled, expected in (
            ("qwen3_5", True, True), ("qwen3_5", False, False), ("qwen3", True, False),
        ):
            with self.subTest(model_type=model_type, enabled=enabled):
                layer = nn.Module()
                layer.self_attn = TinyAttention()
                model = SimpleNamespace(layers=[layer], model_type=model_type)
                with patch.object(envs.SGLANG_MLX_QWEN35_ROW_SDPA, "get", return_value=enabled):
                    self.assertEqual(patch_model_attention(model), 1)
                self.assertEqual(layer.self_attn._row_sdpa, expected)
        self.assertFalse(MLXAttentionWrapper(TinyAttention(), 0, window_size=32, row_sdpa=True)._row_sdpa)

    def test_distinct_rows_keep_their_own_history_and_offsets(self):
        wrapper = MLXAttentionWrapper(TinyAttention(), 0, row_sdpa=True)
        lengths = [3, 9]
        caches = [ContiguousAttentionKVCache(1, 32, 16, mx.float32) for _ in lengths]
        for i, (cache, length) in enumerate(zip(caches, lengths, strict=True)):
            prior = mx.full((1, 1, length, 32), 2.0 + i)
            cache.update_and_fetch(prior, prior)
        x = mx.stack([mx.full((1, 32), 11.0), mx.full((1, 32), 23.0)], axis=0)
        ctx = BatchedDecodeContext(batch_size=2, seq_lens=lengths, attention_layer_caches=[caches])
        widths = []
        original = mx.fast.scaled_dot_product_attention

        def observed(query, key, value, **kwargs):
            widths.append((query.shape[0], key.shape[2], kwargs.get("mask")))
            return original(query, key, value, **kwargs)

        with patch.object(mx.fast, "scaled_dot_product_attention", observed):
            mx.eval(wrapper._batched_decode(x, ctx))
        self.assertEqual(widths, [(1, 4, None), (1, 10, None)])
        for i, (length, cache) in enumerate(zip(lengths, caches, strict=True)):
            self.assertEqual(cache.offset, length + 1)
            for buffer in cache.get_kv():
                self.assertTrue(mx.all(buffer[:, :, :length, :] == 2.0 + i).item())
                self.assertTrue(mx.all(buffer[:, :, length, :] == x[i]).item())
        caches[0].keys[:, :, 0, :] = 99
        self.assertTrue(mx.all(caches[1].keys[:, :, 0, :] == 3).item())


if __name__ == "__main__":
    unittest.main()
