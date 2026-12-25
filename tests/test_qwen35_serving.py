from contextlib import redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from diyrl.generation.qwen35_serving import cache_options, check_model, main
from diyrl.generation.worker import CheckpointCache, MacSGLang


class ServingProfileTests(unittest.TestCase):
    def test_profile_keeps_batched_decode_and_overrides_incompatible_fusion(self):
        flags, env = cache_options("mlx", 64, 16)
        self.assertNotIn("--disable-radix-cache", flags)
        self.assertEqual(env["SGLANG_MLX_QWEN35_ROW_SDPA"], "1")
        self.assertEqual(env["SGLANG_MLX_QWEN35_DECODE_WIDTH"], "16")
        self.assertEqual(env["SGLANG_MLX_HYBRID_SINGLE_ROW_DECODE"], "0")
        self.assertEqual(env["SGLANG_MLX_FUSE_SWIGLU"], "0")
        with self.assertRaises(ValueError):
            cache_options("mlx", 65, 16)
        with self.assertRaises(ValueError):
            cache_options("mlx", 64, 65)

    def test_wide_mlx_requires_verified_automatic_admission(self):
        from diyrl.generation.qwen35_serving import verify_serving_profile

        for width in (48, 64):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, "auto admission"):
                    MacSGLang(CheckpointCache(Path(tmp)), Path("python"), width, 4096, 10,
                              qwen35_prefill_block=512, max_total_tokens=8192)
            receipt = dict(slots=width, decode_width=width, qwen35_prefill_block=512)
            with self.assertRaisesRegex(RuntimeError, "automatic admission"):
                verify_serving_profile("mlx", "studio", receipt)
            receipt.update(active_token_budget=100000, reclaim_snapshots=True)
            verify_serving_profile("mlx", "studio", receipt)
            with self.assertRaisesRegex(RuntimeError, "cache|width"):
                verify_serving_profile("mlx", "studio", dict(receipt, decode_width=32))

    def test_cuda_uses_one_capture_for_heterogeneous_request_widths(self):
        flags, _ = cache_options("cuda", 256, 16)
        self.assertEqual(flags[flags.index("--cuda-graph-bs") + 1], "16")
        self.assertIn("--no-enable-multimodal", flags)
        with self.assertRaises(ValueError):
            cache_options("cuda", 256, 4)

    def test_each_backend_selects_its_own_padded_width(self):
        for slots, width in [(1, 16), (16, 16), (17, 32), (32, 32), (33, 48), (48, 48), (49, 64), (64, 64)]:
            _, env = cache_options("mlx", 512, slots)
            self.assertEqual(env["SGLANG_MLX_QWEN35_DECODE_WIDTH"], str(width))
        for width in (16, 32):
            flags, env = cache_options("cuda", 512, width, cuda_kernels="standard")
            self.assertEqual(flags[flags.index("--cuda-graph-bs") + 1], str(width))
            self.assertIn("SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS", env)
        with self.assertRaises(ValueError):
            cache_options("cuda", 512, 24)

    def test_standard_compute_limits_only_prefill_admission(self):
        flags, env = cache_options("cuda", 256, 16, cuda_kernels="standard")
        self.assertEqual(flags[flags.index("--attention-backend") + 1], "triton")
        self.assertEqual(flags[flags.index("--prefill-max-requests") + 1], "1")
        self.assertEqual(flags[flags.index("--cuda-graph-bs") + 1], "16")
        self.assertNotIn("--enable-deterministic-inference", flags)
        self.assertEqual(env["SGLANG_DIYRL_CANONICAL_PREFILL"], "1")
        self.assertEqual(env["SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS"], "true")
        self.assertEqual(flags[flags.index("--triton-attention-num-kv-splits") + 1], "8")
        with self.assertRaises(ValueError):
            cache_options("mlx", 256, 16, cuda_kernels="standard")

    def test_cuda_launcher_refuses_an_old_guard_even_with_a_fixed_graph(self):
        manager = SimpleNamespace(DIYRL_RETRACTION_GUARD_VERSION=1)
        cache = SimpleNamespace(DIYRL_PREFILL_GRID_VERSION=1, DIYRL_FIXED_GRAPH_VERSION=1)
        modules = {
            "sglang.srt.managers.tokenizer_manager": SimpleNamespace(TokenizerManager=manager),
            "sglang.srt.mem_cache.mamba_radix_cache": SimpleNamespace(MambaRadixCache=cache),
        }
        args = ["serve", "--backend", "cuda", "--cuda-kernels", "standard", "--prefill-block", "256",
                "--weight-version", "test", "--model-path", "."]
        with (patch.dict(sys.modules, modules), patch.dict(os.environ), patch.object(sys, "argv", args),
              patch("diyrl.generation.qwen35_serving.check_model"),
              patch("diyrl.generation.qwen35_serving.version", return_value="0.5.9"),
              patch("diyrl.generation.qwen35_serving._launch_standard") as launch):
            error = StringIO()
            with redirect_stderr(error), self.assertRaises(SystemExit) as failed:
                main()
            self.assertEqual(failed.exception.code, 2)
            self.assertIn("retraction guard v2", error.getvalue())
            launch.assert_not_called()
            manager.DIYRL_RETRACTION_GUARD_VERSION = 2
            main()
            launch.assert_called_once()

    def test_auto_profiles_both_cuda_pools_without_changing_kernel_guards(self):
        modules = {
            "sglang.srt.managers.tokenizer_manager": SimpleNamespace(
                TokenizerManager=SimpleNamespace(DIYRL_RETRACTION_GUARD_VERSION=2)),
            "sglang.srt.mem_cache.mamba_radix_cache": SimpleNamespace(
                MambaRadixCache=SimpleNamespace(DIYRL_PREFILL_GRID_VERSION=1, DIYRL_FIXED_GRAPH_VERSION=1)),
        }

        def command(budget):
            args = ["serve", "--backend", "cuda", "--cuda-kernels", "standard", "--prefill-block", "512",
                    "--weight-version", "test", "--model-path", ".", "--max-total-tokens", budget]
            with (patch.dict(sys.modules, modules), patch.dict(os.environ), patch.object(sys, "argv", args),
                  patch("diyrl.generation.qwen35_serving.check_model"),
                  patch("diyrl.generation.qwen35_serving.version", return_value="0.5.9"),
                  patch("diyrl.generation.qwen35_serving._launch_standard") as launch):
                main()
                return launch.call_args.args[0]

        explicit = command("80000")
        self.assertEqual(explicit[explicit.index("--max-total-tokens") + 1], "80000")
        self.assertEqual(explicit[explicit.index("--max-mamba-cache-size") + 1], "64")
        auto = command("auto")
        self.assertNotIn("--max-total-tokens", auto)
        self.assertNotIn("--max-mamba-cache-size", auto)
        for flag, value in (("--mem-fraction-static", "0.7"), ("--mamba-full-memory-ratio", "0.9"),
                            ("--cuda-graph-bs", "16"), ("--chunked-prefill-size", "512"),
                            ("--prefill-max-requests", "1"), ("--max-running-requests", "16")):
            self.assertEqual(auto[auto.index(flag) + 1], value)

    def test_mlx_does_not_accept_cuda_pool_profiling(self):
        args = ["serve", "--backend", "mlx", "--prefill-block", "512", "--max-total-tokens", "auto",
                "--weight-version", "test", "--model-path", "."]
        with (patch.object(sys, "argv", args), patch("diyrl.generation.qwen35_serving.check_model"),
              redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit)):
            main()
        self.assertIn("requires CUDA", error.getvalue())

    def test_incompatible_assets_fail_before_cold_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            config = {"model_type": "qwen3_5_text", "hidden_size": 2560, "dtype": "bfloat16"}
            for delta in ({"dtype": "float16"}, {"quantization_config": {}}, {"model_type": "qwen3"}):
                (path / "config.json").write_text(json.dumps({"text_config": dict(config, **delta)}))
                with self.assertRaises(ValueError):
                    check_model(path)
            (path / "config.json").write_text(json.dumps({"text_config": config}))
            check_model(path)
            (path / "hf_quant_config.json").touch()
            with self.assertRaises(ValueError):
                check_model(path)


class RunnerReadbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_wrong_cache_profile_fails_even_with_reload_plugin(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = MacSGLang(CheckpointCache(Path(tmp)), Path("python"), 16, 2048, 10, qwen35_prefill_block=64, max_total_tokens=8192)
            worker.url = "http://native"
            await worker.http.aclose()
            plugin = {"pid": 7, "reload": True, "reclaim": True, "prefill_block": 64, "decode_width": 1}
            worker.http = httpx.AsyncClient(transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={"internal_states": [{"diyrl_mlx": plugin}]})
            ))
            try:
                with self.assertRaisesRegex(RuntimeError, "cache profile"):
                    await worker._plugin_pid()
                plugin["decode_width"] = 16
                for bad in ({}, {"capacity": 64, "installed": False, "enabled": True},
                            {"capacity": 64, "installed": True, "enabled": False},
                            {"capacity": 128, "installed": True, "enabled": True}):
                    plugin["snapshots"] = bad
                    with self.assertRaisesRegex(RuntimeError, "snapshot pool"):
                        await worker._plugin_pid()
                plugin["snapshots"] = {"capacity": 64, "installed": True, "enabled": True}
                with self.assertRaisesRegex(RuntimeError, "admission limits"):
                    await worker._plugin_pid()
                plugin.update(max_input_tokens=2041, max_context_tokens=2046)
                plugin.update(max_total_tokens=8192, slots=8)
                with self.assertRaisesRegex(RuntimeError, "cache capacity"):
                    await worker._plugin_pid()
                plugin.update(slots=16)
                self.assertEqual(await worker._plugin_pid(), 7)
                self.assertEqual(worker.native_profile, {"qwen35_prefill_block": 64, "decode_width": 16,
                                                        "max_input_tokens": 2041, "max_context_tokens": 2046,
                                                        "max_total_tokens": 8192, "recurrent_slots": 64,
                                                        "reclaim_snapshots": True})
            finally:
                await worker.close()
