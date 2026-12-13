"""ALFWorld model and batch settings for the pinned trainer and TITO proxy."""

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from diyrl.generation.qwen35_serving import (
    verify_serving_profile as verify_qwen35_serving,
)

QWEN3 = "qwen3-4B-Instruct-2507"
QWEN35 = "qwen3.5-0.8B"
QWEN35_4B = "qwen3.5-4B"


def slime_model_arguments(slime_root: Path, model: str) -> list[str]:
    """Read the same Slime architecture arguments for HF conversion and training."""
    script = slime_root / "scripts/models" / f"{model}.sh"
    if not script.is_file():
        raise ValueError(f"Missing model script in the pinned Slime checkout: {script}")
    arguments = subprocess.check_output(
        ["bash", "-ec", 'source "$1"; printf "%s\\0" "${MODEL_ARGS[@]}"', "bash", str(script)],
        text=True,
    )
    return arguments.rstrip("\0").split("\0")


@dataclass(frozen=True)
class Profile:
    context_length: int
    prompts_per_update: int
    samples_per_prompt: int
    env_steps: int
    rollout_response_tokens: int
    max_tokens_per_gpu: int
    save_interval: int
    tito_model: str
    reasoning_type: str
    tool_call_type: str | None = None
    compact_alfworld: bool = False
    spark_adapters: tuple[str, ...] = ()
    serving_check: Callable[[str, str, dict], None] | None = None
    use_sglang_parser_implementation: bool = False


PROFILES = {
    # The upstream qwen3_6 entry renders the checkpoint's own chat template.
    QWEN3: Profile(262144, 16, 8, 30, 4096, 24576, 10, "qwen3_6", "", "hermes", compact_alfworld=True,
                   spark_adapters=("slime-ipc",)),
    QWEN35: Profile(4096, 1, 2, 4, 224, 8192, 4, "qwen3_5", "qwen3"),
    QWEN35_4B: Profile(262144, 16, 8, 30, 4096, 24576, 10, "qwen3_5", "qwen3", compact_alfworld=True,
                       spark_adapters=("disk-sidecar",), serving_check=verify_qwen35_serving,
                       use_sglang_parser_implementation=True),
}


def uses_compact_alfworld(model: str | None) -> bool:
    return model in PROFILES and PROFILES[model].compact_alfworld
