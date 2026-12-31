"""Run the real hybrid routing client against a loopback HTTP/1.1 Spark stand-in."""

import asyncio
from collections import Counter
import json
import socket
import struct
import unittest

from fastapi import HTTPException
import httpx

from diyrl.generation.hybrid_pool import HybridRouterClient, WorkerReady, DrainRequest
from diyrl.generation.protocol import turn_key
from diyrl.generation.scheduler import RolloutTarget


RUN = "e" * 32
VERSION = f"{RUN}-000164"


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.connections = []
        self.received = Counter()
        self.completed = Counter()
        self.aborts = []
        self.reset_after_sample = False
        self.server = await asyncio.start_server(self.controller, "127.0.0.1", 0)
        self.addAsyncCleanup(self.shutdown)
        origin = f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"
        self.pool = HybridRouterClient(
            "http://studio.test",
            "fixture",
            individual_admission=True,
            cohort_origins={"studio": "http://studio.test", "spark": origin},
            release_after_turn=True,
        )
        self.addAsyncCleanup(self.pool.close)
        self.pool.open_worker(
            "spark",
            WorkerReady(
                backend="cuda",
                url=origin,
                slots=2,
                version=VERSION,
                native_version=VERSION,
                max_input_tokens=65535,
                max_context_tokens=65536,
            ),
        )
        self.pool.register("actor", RolloutTarget(run=RUN, rollout_id=164))

    async def shutdown(self):
        self.server.close()
        await self.server.wait_closed()

    async def controller(self, reader, writer):
        """Drop the second POST on an idle connection, or drop a completed answer."""
        peer = writer.get_extra_info("peername")
        reused = False
        try:
            while line := await reader.readline():
                headers = {}
                while (field := await reader.readline()) not in (b"", b"\r\n"):
                    k, v = field.decode().split(":", 1)
                    headers[k.lower()] = v.strip()
                body = json.loads(await reader.readexactly(int(headers["content-length"])))
                rid = body["rid"]
                if line.split()[1].endswith(b"/abort_request"):
                    self.aborts.append(rid)
                    writer.write(b"HTTP/1.1 409 Conflict\r\nContent-Length: 0\r\n\r\n")
                    await writer.drain()
                    continue
                self.connections.append(peer)
                self.received[rid] += 1
                if not reused:
                    self.completed[rid] += 1
                if reused or self.reset_after_sample:
                    writer.get_extra_info("socket").setsockopt(
                        socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                    )
                    writer.transport.abort()
                    return
                data = json.dumps(
                    {
                        "output_ids": [12],
                        "text": "x",
                        "meta_info": {
                            "id": rid,
                            "weight_version": VERSION,
                            "prompt_tokens": len(body["input_ids"]),
                            "output_token_logprobs": [[-0.125, 12]],
                            "finish_reason": {"type": "stop"},
                        },
                    }
                ).encode()
                writer.write(f"HTTP/1.1 200 OK\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
                await writer.drain()
                reused = True
        finally:
            writer.close()

    async def turn(self, rid):
        return await self.pool.generate(
            [11] * 62488, {"max_new_tokens": 1024}, routing_key="actor", request_id=rid, logprob_start_len=-1
        )

    async def test_spark_generation_never_reuses_an_idle_socket(self):
        for rid in ("one", "two"):
            self.assertEqual((await self.turn(rid)).output_ids, [12])
        self.assertEqual(self.received, {"one": 1, "two": 1})
        self.assertEqual(self.completed, self.received)
        self.assertEqual(len(set(self.connections)), 2)
        self.assertFalse(self.aborts)
        await self.pool.drain(DrainRequest(backend="cuda", timeout=2))

    async def test_loss_after_sample_is_not_a_retry_or_a_safe_drain(self):
        self.reset_after_sample = True
        with self.assertLogs("diyrl.generation.hybrid_pool", "WARNING") as logs:
            with self.assertRaises(httpx.TransportError):
                await self.turn("unique-rid")
        self.assertEqual(self.received, {"unique-rid": 1})
        self.assertEqual(self.completed, self.received)
        self.assertEqual(self.aborts, ["unique-rid"])
        with self.assertRaises(HTTPException) as replay:
            await self.turn("unique-rid")
        self.assertEqual(replay.exception.status_code, 409)
        with self.assertRaises(HTTPException) as drain:
            await self.pool.drain(DrainRequest(backend="cuda", timeout=2))
        self.assertEqual(drain.exception.status_code, 503)
        self.assertEqual(len(self.pool.episodes["actor"].turns), 0)
        events = " ".join(logs.output)
        self.assertIn("uncertain", events)
        self.assertIn("hop=proxy_to_sidecar", events)
        self.assertIn(f"turn={turn_key('unique-rid')}", events)
        self.assertNotIn("unique-rid", events)
