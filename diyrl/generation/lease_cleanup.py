"""Bounded cleanup of a single native generation lease. Never dispatch a turn here."""

import asyncio
from dataclasses import dataclass
import logging
from time import monotonic

import httpx


logger = logging.getLogger(__name__)
# Shorter than the trajectory finish RPC. The first request uses the normal
# worker connection pool. Retries must not inherit another expired socket.
_ATTEMPT_TIMEOUTS = (5.0, 2.0, 2.0)
_DEADLINE = 12.0
_RETRY_STATUS = {202, 408, 429, 500, 502, 503, 504}


@dataclass
class ReleaseMetrics:
    retries: int = 0
    recovered: int = 0
    unresolved: int = 0
    pending: int = 0
    peak_pending: int = 0
    loop_lag_max_seconds: float = 0.0
    inline_confirmed: int = 0
    inline_fallbacks: int = 0
    reconciled: int = 0


async def _reconcile(http, endpoint, acquisition, policy, remaining):
    """Read the worker's exact retired ID. Neither a missing lease nor an idle count suffices."""
    if remaining <= 0:
        return "DeadlineExceeded"
    try:
        async with asyncio.timeout(remaining):
            reply = await http.get(f"{endpoint}/release", timeout=remaining)
        if reply.status_code != 200:
            return f"HTTP-{reply.status_code}"
        if reply.json() == {"acquisition": acquisition, "policy": policy, "state": "retired"}:
            return "confirmed"
        return "ReceiptMismatch"
    except (httpx.HTTPError, TimeoutError, ValueError) as exc:
        return type(exc).__name__


async def release_lease(
    http: httpx.AsyncClient, retry_http: httpx.AsyncClient, metrics: ReleaseMetrics, *,
    origin: str, worker: str, session: str, acquisition: str, policy: str, scheduled: float,
) -> str | None:
    """Return a sanitized terminal cause, or None only after verified retirement."""
    endpoint = f"{origin}/trajectories/{acquisition}"
    identity = f"worker={worker} session={session} acquisition={acquisition} policy={policy}"
    loop = asyncio.get_running_loop()
    # Measure scheduling delay only while cleanup is outstanding, including
    # time lost before the task got its first turn on the proxy event loop.
    due = scheduled

    def sample_lag():
        nonlocal due, timer
        now = monotonic()
        metrics.loop_lag_max_seconds = max(metrics.loop_lag_max_seconds, now - due)
        due = now + 0.1
        timer = loop.call_later(0.1, sample_lag)

    timer = None
    sample_lag()
    first_error = None
    try:
        for attempt, timeout in enumerate(_ATTEMPT_TIMEOUTS, 1):
            remaining = scheduled + _DEADLINE - monotonic()
            if remaining <= 0:
                result, transient = "DeadlineExceeded", False
            else:
                if attempt > 1:
                    metrics.retries += 1
                client = http if attempt == 1 else retry_http
                try:
                    async with asyncio.timeout(min(timeout, remaining)):
                        response = await client.delete(endpoint, timeout=timeout)
                    result = f"HTTP-{response.status_code}"
                    transient = response.status_code in _RETRY_STATUS
                except (httpx.TransportError, TimeoutError) as exc:
                    result = type(exc).__name__
                    transient = not isinstance(exc, (httpx.LocalProtocolError, httpx.UnsupportedProtocol))
            elapsed = monotonic() - scheduled
            if result == "HTTP-204":
                if first_error:
                    metrics.recovered += 1
                logger.log(logging.WARNING if first_error else logging.DEBUG,
                           "Lease release %s attempt=%d elapsed_s=%.3f result=%s disposition=%s",
                           identity, attempt, elapsed, result, "recovered" if first_error else "confirmed")
                return None
            first_error = first_error or result
            detail = (f"Lease release {identity} attempt={attempt} elapsed_s={elapsed:.3f} "
                      f"result={result} first={first_error}")
            backoff = 0.05 * attempt
            if not transient or attempt == len(_ATTEMPT_TIMEOUTS) or elapsed + backoff >= _DEADLINE:
                if transient:
                    # Reconcile a lost acknowledgement within the same deadline.
                    proof = await _reconcile(retry_http, endpoint, acquisition, policy,
                                             scheduled + _DEADLINE - monotonic())
                    if proof == "confirmed":
                        metrics.recovered += 1
                        metrics.reconciled += 1
                        logger.warning("%s disposition=reconciled", detail)
                        return None
                    detail += f" reconciliation={proof}"
                return f"{detail} disposition=unresolved"
            logger.warning("%s disposition=retry", detail)
            await asyncio.sleep(backoff)
    finally:
        timer.cancel()
        metrics.loop_lag_max_seconds = max(metrics.loop_lag_max_seconds, monotonic() - due)


def drain_receipt(response: httpx.Response) -> dict:
    """Carry the router's first failure into the trainer's HTTP exception."""
    try:
        return response.raise_for_status().json()
    except httpx.HTTPStatusError as exc:
        if response.status_code == 503:
            try:
                detail = response.json()["detail"]
            except (KeyError, TypeError, ValueError):
                detail = None
            if isinstance(detail, str) and detail.startswith("Drain blocked by "):
                exc.add_note(detail)
        raise
