"""GB10 compatibility hooks for the pinned learner."""

import logging
import os
from pathlib import Path

from diyrl.generation.config import uses_spark_disk_workers


def install() -> None:
    """Run once when a Slime Ray worker starts."""
    import dressage
    import slime

    from . import chunked_logprob, resume_weight_fix, virtual_ref

    upstream = Path(__file__).resolve().parents[2] / "upstream"
    for module in (dressage, slime):
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(upstream / module.__name__):
            raise RuntimeError(f"Unexpected {module.__name__} import at {path}")
        logging.getLogger(__name__).info("Loaded %s from %s", module.__name__, path)

    chunked_logprob.install()
    virtual_ref.install()
    resume_weight_fix.install()
    if int(os.environ.get("DIYRL_SPARK_GENERATION_SLOTS", "0")) and not uses_spark_disk_workers():
        from .cuda_phaseswap import install_launcher

        install_launcher()
