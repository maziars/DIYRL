"""Prove a lost Spark request cannot enter native generation. Never replay it."""

import asyncio
from dataclasses import dataclass
import logging
from uuid import uuid4

from fastapi import HTTPException


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Turn:
    worker: str
    policy: str
    epoch: str
    key: str

    @property
    def path(self):
        return f"turns/{self.epoch}/{self.key}"

    def proof(self):
        return {"worker": self.worker, "policy": self.policy, "epoch": self.epoch, "turn": self.key,
                "stage": "before_native_dispatch", "state": "fenced"}


class DispatchLedger:
    """One event loop, one activation. A claim and a fence are mutually exclusive.

    Keep only digests until retirement. Never expire the evidence for a live
    epoch. A completed, aborted or failed native call stays claimed.
    """

    def __init__(self):
        self.epoch = uuid4().hex
        self.claimed: set[str] = set()
        self.fenced: set[str] = set()

    def claim(self, key):
        if key in self.claimed or key in self.fenced:
            raise HTTPException(409, "Spark turn already dispatched or fenced")
        self.claimed.add(key)

    def fence(self, turn: Turn):
        if turn.epoch != self.epoch or turn.key in self.claimed:
            raise HTTPException(409, "Cannot exclude native dispatch for this turn")
        self.fenced.add(turn.key)
        return turn.proof()


async def confirm_no_dispatch(client, endpoint, turn: Turn, remaining: float):
    """An absent ID, HTTP error, idle worker or abort reply is never a proof."""
    if remaining <= 0:
        return False
    timeout = min(2., remaining)
    try:
        async with asyncio.timeout(timeout):
            response = await client.put(f"{endpoint}/fence", timeout=timeout)
            confirmed = response.status_code == 200 and response.json() == turn.proof()
            if not confirmed:
                logger.warning("Spark fence unconfirmed worker=%s policy=%s turn=%s status=%d",
                               turn.worker, turn.policy, turn.key, response.status_code)
            return confirmed
    except Exception as error:
        # Even a broken transport or closed client must fall back to faulting
        # the owner for the original error. Task cancellation still propagates.
        logger.warning("Spark fence unavailable worker=%s policy=%s turn=%s error=%s",
                       turn.worker, turn.policy, turn.key, type(error).__name__)
        return False
