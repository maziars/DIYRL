"""Retire verified files from completed policies in a disposable serving cache."""

from collections import Counter
from contextlib import contextmanager
import logging
from pathlib import Path

from .protocol import Manifest


logger = logging.getLogger(__name__)


class ActivatedPolicyRetention:
    def __init__(self, root: Path, keep: int | None):
        if keep is not None and keep < 2:
            raise ValueError("Retain at least the active policy and its predecessor")
        self.root = root
        self.keep = keep
        self.busy = Counter()

    def stage(self, directory: Path, *, created: bool) -> None:
        if self.keep is None or directory.is_symlink():
            return
        order = directory / ".diyrl-activation-order"
        if created:
            order.write_text("0")
        if order.is_file():
            (directory / ".diyrl-staging").touch()

    @contextmanager
    def in_use(self, version: str):
        self.busy[version] += 1
        try:
            yield
        finally:
            self.busy[version] -= 1
            if not self.busy[version]:
                del self.busy[version]

    def activated(self, version: str) -> None:
        directory = self.root / version
        marker = directory / ".diyrl-activation-order"
        if self.keep is None or not marker.is_file() or directory.is_symlink():
            return
        try:
            published = sorted(
                (int(entry.read_text()), entry.parent) for entry in self.root.glob("*/.diyrl-activation-order")
                if not entry.parent.is_symlink() and not entry.is_symlink()
            )
            order = published[-1][0] + 1
            temp = marker.with_suffix(".pending")
            temp.write_text(str(order))
            temp.replace(marker)
            (directory / ".diyrl-staging").unlink(missing_ok=True)
            # A successful rollback or restage also becomes the most recent activation.
            history = [path for rank, path in published if rank > 0 and path != directory] + [directory]
            for old in history[:-self.keep]:
                if old.name in self.busy or (old / ".diyrl-staging").exists():
                    continue
                manifest = Manifest.model_validate_json((old / ".manifest.json").read_text())
                if manifest.version != old.name:
                    raise ValueError(f"Stored manifest differs from directory {old.name}")
                # Preserve the immutable manifest, native child log and any unrelated files.
                for name in manifest.files:
                    (old / name).unlink(missing_ok=True)
                (old / ".diyrl-activation-order").write_text("0")
        except (OSError, ValueError):
            # The native process already acknowledged this policy. Cleanup can retry on activation.
            logger.exception("Could not finish serving checkpoint retention after activating %s", version)
