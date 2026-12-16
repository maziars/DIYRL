"""Check a complete Megatron training tree on a single node before loading."""

import hashlib
import json
from pathlib import Path


def preflight(load, save, *, resume):
    root = Path(load)
    if not root.is_dir():
        raise ValueError(f"Training checkpoint directory is missing on this Spark: {root}")
    if resume:
        from torch.distributed.checkpoint import FileSystemReader

        iteration = int((root / "latest_checkpointed_iteration.txt").read_text().strip())
        checkpoint = root / f"iter_{iteration:07d}"
        common_state = checkpoint / "common.pt"
        if not common_state.is_file() or not common_state.stat().st_size:
            raise ValueError(f"Missing Megatron common state in {checkpoint}")
        format_marker = checkpoint / "metadata.json"
        try:
            marker = format_marker.read_bytes()
            checkpoint_format = json.loads(marker)
        except (OSError, ValueError) as error:
            raise ValueError(f"Missing or unreadable Megatron format marker in {checkpoint}") from error
        if (
            not isinstance(checkpoint_format, dict)
            or checkpoint_format.get("sharded_backend") != "torch_dist"
        ):
            raise ValueError(f"Expected a native Megatron torch_dist checkpoint in {checkpoint}")
        metadata = FileSystemReader(checkpoint).read_metadata()
        if not any(key.startswith("optimizer") for key in metadata.state_dict_metadata):
            raise ValueError(f"No native optimizer state in {checkpoint}")
        minimum_sizes = {}
        for info in metadata.storage_data.values():
            size = info.offset + info.length
            name = info.relative_path
            minimum_sizes[name] = max(size, minimum_sizes.get(name, 0))
        if not minimum_sizes:
            raise ValueError(f"No native optimizer shard files in {checkpoint}")
        for name, size in minimum_sizes.items():
            shard = checkpoint / name
            if Path(name).name != name or not shard.is_file() or shard.stat().st_size < size:
                raise ValueError(f"Incomplete Megatron shard on this Spark: {shard}")
        checkpoint_identity = (
            iteration,
            hashlib.sha256((checkpoint / ".metadata").read_bytes()).hexdigest(),
            hashlib.sha256(common_state.read_bytes()).hexdigest(),
            hashlib.sha256(marker).hexdigest(),
        )
    else:
        checkpoint_identity = None
    output = Path(save)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Choose a fresh checkpoint output directory on both Sparks: {output}")
    return checkpoint_identity
