"""Restore the ALFWorld dataset cursor from a fixed-batch training iteration."""

import hashlib
import json
import logging
import os
from pathlib import Path

from dressage.rollout.data_source import DressageDataSource


logger = logging.getLogger(__name__)


class ResumedALFWorldDataSource(DressageDataSource):
    def load(self, rollout_id=None):
        if not isinstance(rollout_id, int) or rollout_id < 1:
            raise ValueError("Prompt cursor replay requires a completed training iteration")
        with Path(self.args.prompt_data).open("rb") as stream:
            prompt_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if prompt_hash != os.environ["DIYRL_RESUME_PROMPT_SHA256"]:
            raise ValueError("The prompt file differs from the original run")
        if self.sample_group_index or self.sample_index or self.buffer:
            raise RuntimeError("Restore the prompt cursor before sampling")
        for _ in range(rollout_id):
            if len(self.get_samples(self.args.rollout_batch_size)) != self.args.rollout_batch_size:
                raise RuntimeError("Could not restore a complete prompt batch")
        logger.info(
            "Restored ALFWorld prompt cursor at iteration %s. Groups %s, samples %s.",
            rollout_id, self.sample_group_index, self.sample_index,
        )


class CheckpointedALFWorldDataSource(ResumedALFWorldDataSource):
    """Pair a completed rollout batch's actual cursor with its native optimizer iteration."""

    def __init__(self, args):
        super().__init__(args)
        if self._mixture_samples is not None or not self._use_text_first or not self._samples:
            raise ValueError("Checkpointed ALFWorld needs one nonempty text prompt dataset")
        with Path(args.prompt_data).open("rb") as stream:
            prompt_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        self._source = {
            "prompt_sha256": prompt_hash, "dataset_size": len(self._samples),
            "shuffle": bool(args.rollout_shuffle), "seed": args.rollout_seed,
            "samples_per_prompt": args.n_samples_per_prompt, "prompts_per_update": args.rollout_batch_size,
        }

    def save(self, rollout_id):
        if self.buffer:
            raise RuntimeError("Cannot checkpoint before prompt retries have settled")
        path = Path(self.args.save) / "diyrl-cursors" / f"rollout-{rollout_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"rollout_id": rollout_id, "source": self._source, "epoch": self.epoch_id,
                  "offset": self.sample_offset, "group_index": self.sample_group_index, "sample_index": self.sample_index}
        pending = path.with_suffix(".pending")
        pending.write_text(json.dumps(record, sort_keys=True) + "\n")
        pending.replace(path)

    def load(self, rollout_id=None):
        if os.environ.get("DIYRL_RESUMING") != "1":
            return
        folder = Path(self.args.load) / "diyrl-cursors"
        if os.environ.get("DIYRL_REPLAY_LEGACY_CURSOR") == "1" and not folder.exists():
            return super().load(rollout_id)
        path = folder / f"rollout-{rollout_id}.json"
        record = json.loads(path.read_text())
        if self.buffer or self.sample_group_index or self.sample_index:
            raise RuntimeError("Restore the cursor before requesting prompt groups")
        if record["rollout_id"] != rollout_id or record["source"] != self._source:
            raise ValueError("Checkpoint cursor belongs to another iteration, dataset or sampling setup")
        epoch, offset, groups, samples = (record[k] for k in ("epoch", "offset", "group_index", "sample_index"))
        size = self._source["dataset_size"]
        if (not all(type(v) is int and v >= 0 for v in (epoch, offset, groups, samples))
                or offset > size or groups != epoch * size + offset or samples != groups * self._source["samples_per_prompt"]):
            raise ValueError("Checkpoint contains an inconsistent ALFWorld prompt cursor")
        if self._source["shuffle"]:
            # Dressage reshuffles the previous permutation; initialization already applied epoch 0.
            for idx in range(1, epoch + 1):
                self._shuffle(idx)
        self.epoch_id, self.sample_offset, self.sample_group_index, self.sample_index = epoch, offset, groups, samples
