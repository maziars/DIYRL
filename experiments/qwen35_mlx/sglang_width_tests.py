"""Ownership and sampling-boundary checks for the fixed-width Qwen3.5 experiment."""
import unittest
from types import SimpleNamespace

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache
from sglang.srt.hardware_backend.mlx.kv_cache import BatchedDecodeContext, ContiguousAttentionKVCache, MLXAttentionWrapper
from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner

from sglang_sdpa_tests import TinyAttention


class FixedWidthTests(unittest.TestCase):
    def test_padding_never_enters_attention_cache(self):
        wrapper = MLXAttentionWrapper(TinyAttention(), 0, row_sdpa=True)
        caches = [ContiguousAttentionKVCache(1, 32, 16, mx.float32) for _ in range(2)]
        rows = mx.broadcast_to(mx.arange(1,5)[:,None,None], (4,1,32)).astype(mx.float32)
        context = BatchedDecodeContext(batch_size=2, seq_lens=[0,0], attention_layer_caches=[caches])
        output = wrapper._batched_decode(rows, context)
        self.assertEqual(output.shape, (4,1,32))
        self.assertTrue(mx.all(output[2:] == 0).item())
        for i, cache in enumerate(caches):
            self.assertEqual(cache.offset, 1)
            self.assertTrue(mx.all(cache.get_kv()[0] == i+1).item())

    def test_only_real_recurrent_rows_are_persisted(self):
        def mixer(hidden, mask, cache):
            self.assertIsNone(mask)
            self.assertEqual(cache[0].shape, (4,1,2))
            self.assertEqual(cache[1].shape, (4,1,2))
            for i in range(2):
                self.assertTrue(mx.all(cache[i][2:] == 0).item())
                cache[i] = cache[i] + hidden
            return hidden

        identity = lambda x: x
        layer = SimpleNamespace(linear_attn=mixer, input_layernorm=identity,
                                post_attention_layernorm=identity, mlp=identity)
        real = [ArraysCache(2), ArraysCache(2)]
        for i,c in enumerate(real):
            c.cache = [mx.full((1,1,2), (i+1)*10 + slot) for slot in range(2)]
        x=mx.broadcast_to(mx.arange(1,5)[:,None,None], (4,1,2))
        MlxModelRunner._decode_auxiliary_layer_batched(layer,x,real)
        for i,c in enumerate(real):
            self.assertEqual(c.batch_size, 1)
            for j,v in enumerate(c.cache):
                self.assertEqual(v.shape, (1,1,2))
                self.assertTrue(mx.all(v == (i+1)*11+j).item())
        real[0].cache[0] = mx.zeros_like(real[0].cache[0])
        self.assertTrue(mx.all(real[1].cache[0] == 22).item())

    def test_model_and_sampler_observe_different_widths(self):
        class Runner(MlxModelRunner):
            _fixed_decode_width = 4
            def _build_batched_decode_context(self,caches,req_ids):
                self.observed_ids = req_ids.copy()
                return BatchedDecodeContext(batch_size=len(caches),seq_lens=[0]*len(caches),attention_layer_caches=[])
        runner = Runner.__new__(Runner)
        runner._cache_layout = SimpleNamespace(num_layers=0)
        runner._model_embed = lambda ids: ids[:,:,None]
        runner._model_norm = lambda x: x
        def project(x):
            self.assertEqual(x.shape, (4,1,1))
            self.assertEqual(x[:,0,0].tolist(), [5,7,0,0])
            return mx.broadcast_to(x, (4,1,5))
        runner._model_lm_head = project
        logits = runner._decode_with_hybrid_batching([[],[]],mx.array([[5],[7]]),["a","b"])
        self.assertEqual(logits.shape, (2,5))
        self.assertEqual(logits[:,0].tolist(), [5,7])
        self.assertEqual(runner.observed_ids,["a","b"])

if __name__ == "__main__":
    unittest.main()
