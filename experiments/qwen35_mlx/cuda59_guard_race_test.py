"""Offline tokenizer-manager regression for cancellation after a disk update was dispatched.

Run inside the guarded CUDA SGLang image. No scheduler or model is started.
"""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi import HTTPException
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.utils.aio_rwlock import RWLock


class CancelledPublication(unittest.IsolatedAsyncioTestCase):
    async def test_late_scheduler_reply_leaves_server_quarantined(self):
        for dp_size in (1, 2):
            with self.subTest(dp_size=dp_size):
                manager = object.__new__(TokenizerManager)
                self.assertEqual(manager.DIYRL_RETRACTION_GUARD_VERSION, 2)
                manager.server_args = SimpleNamespace(weight_version="A", dp_size=dp_size)
                manager.model_update_lock = RWLock()
                manager.is_pause_cond = asyncio.Condition()
                manager.is_pause = False
                manager._guard_hybrid_turns = True
                manager._hybrid_weights_verified = True
                manager._hybrid_publishing = False
                manager._published_hybrid_versions = {"A"}
                manager.auto_create_handle_loop = Mock()
                manager.abort_request = Mock()
                dispatched = asyncio.Event()
                manager.send_to_scheduler = Mock()
                manager.send_to_scheduler.send_pyobj.side_effect = lambda obj, event=dispatched: event.set()
                policy = SimpleNamespace(
                    weight_version="B",
                    load_format="auto",
                    model_path="/fixture",
                    is_async=False,
                    flush_cache=True,
                    abort_all_requests=False,
                )
                update = asyncio.create_task(manager.update_weights_from_disk(policy))
                await asyncio.wait_for(dispatched.wait(), 1)
                receipt = manager.model_update_result
                self.assertTrue(manager._hybrid_publishing)
                self.assertTrue(await manager.model_update_lock.is_locked())
                with self.assertRaises(HTTPException) as pause_error:
                    await asyncio.wait_for(manager.pause_generation(SimpleNamespace(mode="retract")), 1)
                self.assertEqual(pause_error.exception.status_code, 409)
                self.assertFalse(manager.is_pause)
                update.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await update
                self.assertFalse(receipt.done())
                self.assertFalse(await manager.model_update_lock.is_locked())
                self.assertFalse(manager._hybrid_publishing)
                for rank in range(dp_size):
                    manager._handle_update_weights_from_disk_req_output(
                        SimpleNamespace(success=True, message="", num_paused_requests=0)
                    )
                    self.assertEqual(receipt.done(), rank == dp_size - 1)
                self.assertFalse(manager._hybrid_weights_verified)
                self.assertEqual(manager._published_hybrid_versions, {"A"})
                self.assertEqual(manager.server_args.weight_version, "A")
                with self.assertRaises(HTTPException) as retry_error:
                    await manager.update_weights_from_disk(policy)
                self.assertEqual(retry_error.exception.status_code, 503)
                with self.assertRaisesRegex(ValueError, "discard the entire turn"):
                    await anext(manager._guarded_generate(SimpleNamespace(stream=True), None, 0))
                with self.assertRaises(HTTPException) as generate_error:
                    await anext(manager._guarded_generate(SimpleNamespace(stream=False), None, 0))
                self.assertEqual(generate_error.exception.status_code, 503)
                manager.abort_request.assert_not_called()
                manager.send_to_scheduler.send_pyobj.assert_called_once_with(policy)


if __name__ == "__main__":
    unittest.main()
