"""CPU tests for the optional shared-pool write hook and its live readback."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx

from diyrl.generation import mlx_reload
from diyrl.generation.worker import CheckpointCache, MacSGLang


class PoolWriteTests(unittest.TestCase):
    def test_materializes_every_shared_k_and_v_after_prefill_and_release(self):
        arrays = [object() for _ in range(16)]
        pool = SimpleNamespace(all_buffers=lambda: arrays)
        runner = SimpleNamespace(_attention_kv_pool=pool)
        pending = []
        def evaluate(*values):
            self.assertEqual(list(values), arrays)
            pending.clear()

        mx = SimpleNamespace(eval=Mock(side_effect=evaluate))
        with patch.dict(sys.modules, {"mlx": SimpleNamespace(core=mx), "mlx.core": mx}):
            for start, slots in ((0, [1, 2]), (2, [3])):
                pending.append(object())
                self.assertIsNone(mlx_reload._finish_pool_write(None, runner, None, start, slots))
                self.assertFalse(pending)
            self.assertEqual(runner._diyrl_pool_writes, 2)
            mlx_reload._finish_pool_write(None, runner, None, 0, [])
            runner._attention_kv_pool = None
            mlx_reload._finish_pool_write(None, runner, None, 0, [1])
            self.assertEqual(mx.eval.call_count, 2)
            runner._attention_kv_pool = pool
            mx.eval.side_effect = RuntimeError("write failed")
            with self.assertRaisesRegex(RuntimeError, "write failed"):
                mlx_reload._finish_pool_write(None, runner, None, 2, [3])
            self.assertEqual(runner._diyrl_pool_writes, 2)

    def test_hook_is_after_the_native_write_and_opt_in(self):
        kind = SimpleNamespace(BEFORE="before", AFTER="after", AROUND="around")
        for use_mlx, enabled in (("0", "1"), ("1", "0"), ("1", "1")):
            registry = SimpleNamespace(register=Mock())
            stub = SimpleNamespace(HookRegistry=registry, HookType=kind)
            env = {"SGLANG_USE_MLX": use_mlx, mlx_reload.POOL_WRITES_ENV: enabled}
            with (patch.dict(sys.modules, {"sglang.srt.plugins.hook_registry": stub}),
                  patch.dict(os.environ, env), patch.object(mlx_reload, "version", return_value="0.5.23")):
                mlx_reload.register()
            installed = [call.args for call in registry.register.call_args_list
                         if call.args[0] == mlx_reload._POOL_WRITE]
            expected = [(mlx_reload._POOL_WRITE, mlx_reload._finish_pool_write, kind.AFTER)]
            self.assertEqual(installed, expected if use_mlx == enabled == "1" else [])


class PoolWriteWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_readback_rejects_missing_hook(self):
        with TemporaryDirectory() as root:
            cache = CheckpointCache(Path(root))
            with self.assertRaisesRegex(ValueError, "Qwen3.5"):
                MacSGLang(cache, Path("python"), 32, 66560, 1200, finish_pool_writes=True)
            worker = MacSGLang(cache, Path("python"), 32, 66560, 1200, finish_pool_writes=True,
                               qwen35_prefill_block=512, max_total_tokens=131072)
            await worker.http.aclose()
            worker.url = "http://native.test"
            plugin = dict(pid=7, reload=True, reclaim=True, prefill_block=512, decode_width=32,
                          max_input_tokens=65536, max_context_tokens=66559, slots=32, max_total_tokens=131072,
                          snapshots=dict(installed=True, enabled=True, capacity=128))
            def info(_request):
                return httpx.Response(200, json={"internal_states": [{mlx_reload.PLUGIN_NAME: plugin}]})
            async with httpx.AsyncClient(transport=httpx.MockTransport(info)) as worker.http:
                with self.assertRaisesRegex(RuntimeError, "shared KV write"):
                    await worker._plugin_pid()
                plugin["pool_write_barrier"] = True
                self.assertEqual(await worker._plugin_pid(), 7)
                self.assertTrue(worker.native_profile["pool_write_barrier"])
