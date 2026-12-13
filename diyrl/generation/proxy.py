"""Serve Dressage TITO against the policy confirmed by the Mac trainer driver."""

import argparse
import asyncio
from contextlib import suppress
import json
from pathlib import Path
import re

import httpx
import uvicorn

from diyrl.gb10.proxy import GB10RouterClient, tito_app
from diyrl.profiles import PROFILES, QWEN35

from .scheduler import SESSION_PATTERN


class MacRouterClient(GB10RouterClient):
    def __init__(
        self, worker_url: str, published: Path, token: str, *, trajectory_leases=False, request_timeout=175, **kwargs,
    ):
        if not token:
            raise ValueError("The generation worker token file is empty")
        self.worker_url = worker_url.rstrip("/")
        self.published = published
        self.trajectory_leases = trajectory_leases
        super().__init__(
            self.worker_url, timeout=httpx.Timeout(request_timeout, connect=5),
            headers={"Authorization": f"Bearer {token}"}, **kwargs,
        )

    def _publication(self) -> dict:
        return json.loads(self.published.read_text())

    def _route(self, routing_key: str | None) -> tuple[str, str | None]:
        if self.trajectory_leases:
            if not routing_key or not re.fullmatch(SESSION_PATTERN, routing_key):
                raise ValueError("Leased generation requires a valid session ID")
            return f"{self.worker_url}/trajectories/{routing_key}", None
        version = self._publication()["version"]
        return f"{self.worker_url}/policies/{version}", version

    async def generate(self, input_ids, sampling_params, *, worker_url=None, routing_key=None, **kwargs):
        target, version = self._route(routing_key)
        try:
            reply = await super().generate(
                input_ids, sampling_params, routing_key=routing_key, worker_url=target, **kwargs,
            )
        except (httpx.TransportError, asyncio.CancelledError):
            if rid := kwargs.get("request_id"):
                with suppress(httpx.HTTPError, TimeoutError):
                    async with asyncio.timeout(5):
                        await self.http.post(f"{target}/abort_request", json={"rid": rid}, timeout=3)
            raise
        expected = version if version is not None else reply.weight_version
        if not reply.output_versions or any(value != expected for value in reply.output_versions):
            raise ValueError("The generated tokens do not belong to the requested policy")
        return reply

    async def abort_request(self, request_id, *, worker_url=None, routing_key=None, **kwargs):
        target, _ = self._route(routing_key)
        return await super().abort_request(request_id, routing_key=routing_key, worker_url=target, **kwargs)

    async def get_weight_versions(self, *, timeout_seconds=5.0):
        expected = self._publication()
        response = await self.http.get(f"{self.worker_url}/status", timeout=timeout_seconds)
        observed = response.raise_for_status().json()
        if any(observed.get(field) != expected[field] for field in ("version", "manifest_sha256")):
            raise ValueError("The generation worker does not serve the published checkpoint")
        return {self.worker_url: expected["version"]}

    async def list_models(self):
        versions = await self.get_weight_versions()
        return {"object": "list", "data": [{"id": "proxy-model", "object": "model", "version": versions[self.worker_url]}]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--published", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--capture-native", type=Path)
    parser.add_argument("--trajectory-leases", action="store_true")
    parser.add_argument("--model", choices=PROFILES, default=QWEN35)
    parser.add_argument("--context-length", type=int)
    parser.add_argument("--request-timeout", type=float, default=175)
    args = parser.parse_args()
    client = MacRouterClient(
        args.worker, args.published, args.token_file.read_text().strip(),
        trajectory_leases=args.trajectory_leases, request_timeout=args.request_timeout, capture=args.capture_native,
    )
    app = tito_app(
        args.worker, client, args.checkpoint, local_parsers=True,
        model=args.model, context_length=args.context_length,
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
