"""Use the real optimizer masters for the actor and a frozen disk snapshot for KL."""

import json
import logging
import os
from pathlib import Path

import torch
from slime.utils.tensor_backper import TensorBackuper

from .reference_snapshot import FrozenReference

logger = logging.getLogger(__name__)


class ActorBackup:
    def __init__(self, source_getter, restore_masters):
        self._source_getter = source_getter
        self._restore_masters = restore_masters
        # Upstream's single-tag backend fingerprints the live tensors without
        # allocating a second BF16 model. Restore validates the fingerprint.
        self._actor = TensorBackuper.create(source_getter, single_tag="actor")
        self._reference = None
        self._staged_actor = None
        self._regular = TensorBackuper.create(source_getter, single_tag=None)

    @property
    def backup_tags(self):
        return ["actor", *self._regular.backup_tags] + (["ref"] if self._reference else [])

    def backup(self, tag):
        if tag == "actor":
            return self._actor.backup(tag)
        if tag != "ref" or os.environ.get("USE_VIRTUAL_REF", "1").lower() in ("0", "false", "no", "off"):
            return self._regular.backup(tag)
        weights = dict(self._source_getter())
        if self._reference is not None:
            self._reference.verify_live(weights)
            return
        rank = torch.distributed.get_rank()
        scratch = Path(os.environ["LOG_DIR"]) / "phase-swap" / f"rank-{rank}"
        self._reference = FrozenReference(weights, scratch)
        receipt = {"bytes": self._reference.size, "tensors": self._reference.tensors}
        path = scratch / "frozen-reference.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt, sort_keys=True) + "\n")
        tmp.replace(path)
        logger.info("[virtual-ref] Captured %d frozen reference tensors on rank %d", len(weights), rank)

    def stage_actor(self, directory):
        if self._staged_actor is not None:
            raise RuntimeError("A temporary actor is already staged")
        self._staged_actor = FrozenReference(dict(self._source_getter()), directory)

    def discard_staged_actor(self):
        if self._staged_actor is not None:
            self._staged_actor.close()
            self._staged_actor = None

    def restore(self, tag):
        if tag == "actor":
            if self._staged_actor is not None:
                self._staged_actor.restore(dict(self._source_getter()))
            else:
                self._restore_masters()
            return self._actor.restore(tag)
        if tag == "ref" and self._reference is not None:
            self._reference.restore(dict(self._source_getter()))
            logger.info("[virtual-ref] Verified restored reference tensors")
            return
        return self._regular.restore(tag)

    def get(self, tag):
        if tag != "actor":
            raise RuntimeError("Only the trainable actor may be published")
        return self._actor.get(tag)

    def copy(self, *, src_tag, dst_tag):
        raise RuntimeError("Copying virtual actor or frozen reference weights is unsupported")
