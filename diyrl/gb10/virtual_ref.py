"""Store the GB10 learner's frozen KL reference on local disk between forwards.

Slime loads the reference checkpoint once. This adapter keeps its logical tensor
bytes in a private rank-local scratch file so reference scoring needs neither a
second resident model nor another distributed checkpoint load. The trainable
actor still restores from Slime's existing FP32 optimizer masters.
"""

import json
import logging
import os
from pathlib import Path


def install() -> None:
    if os.environ.get("USE_VIRTUAL_REF", "0").lower() not in ("1", "true", "yes", "on"):
        return
    import torch
    import slime.utils.tensor_backper as TB
    from .reference_snapshot import FrozenReference

    log = logging.getLogger(__name__)
    if getattr(TB.TensorBackuper.create, "_virtual_ref_patched", False):
        return
    base = getattr(TB, "_TensorBackuperMasterActor", None)
    if base is None:
        log.warning("[virtual-ref] The installed Slime backuper has no master-parameter adapter")
        return

    class _MasterActorVirtualRef(base):
        _reference = None

        @property
        def backup_tags(self):
            tags = list(super().backup_tags)
            if self._reference is not None:
                tags.append("ref")
            return tags

        def backup(self, tag: str) -> None:
            if tag != "ref":
                return super().backup(tag)
            weights = dict(self._source_getter())
            if self._reference is not None:
                self._reference.verify_live(weights)
                return
            rank = torch.distributed.get_rank()
            output = os.environ.get("LOG_DIR")
            scratch = Path(output) / "phase-swap" / f"rank-{rank}" if output else None
            self._reference = FrozenReference(weights, scratch)
            if scratch is not None:
                receipt = {"bytes": self._reference.size, "tensors": self._reference.tensors}
                path = scratch / "frozen-reference.json"
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(receipt, sort_keys=True) + "\n")
                tmp.replace(path)
            log.info("[virtual-ref] Captured %d frozen reference tensors on rank %d (%d bytes)",
                     len(weights), rank, self._reference.size)

        def restore(self, tag: str) -> None:
            if tag != "ref":
                return super().restore(tag)
            if self._reference is None:
                raise RuntimeError("The frozen reference has not been loaded")
            weights = dict(self._source_getter())
            self._reference.restore(weights)
            log.info("[virtual-ref] Verified %d restored reference tensors", len(weights))

        def get(self, tag: str):
            if tag == "ref":
                raise RuntimeError("The frozen reference cannot be published as an actor policy")
            return super().get(tag)

        def copy(self, *, src_tag: str, dst_tag: str):
            if "ref" in (src_tag, dst_tag):
                raise RuntimeError("Cannot copy to or from the frozen reference")
            return super().copy(src_tag=src_tag, dst_tag=dst_tag)

    original = TB.TensorBackuper.create

    def create(source_getter, single_tag=None, master_tag=None, restore_master_fn=None):
        if master_tag is not None:
            return _MasterActorVirtualRef(
                source_getter=source_getter, master_tag=master_tag, restore_master_fn=restore_master_fn,
            )
        return original(source_getter, single_tag=single_tag, master_tag=master_tag, restore_master_fn=restore_master_fn)

    create._virtual_ref_patched = True
    TB.TensorBackuper.create = staticmethod(create)
