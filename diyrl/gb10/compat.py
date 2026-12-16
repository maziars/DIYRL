"""Fail closed if a reviewed Slime binding has moved or changed underneath DIYRL."""

from hashlib import sha256
from pathlib import Path

SLIME = Path(__file__).resolve().parents[2] / "upstream/slime"
ACTOR = "slime/backends/megatron_utils/actor.py"
MODEL = "slime/backends/megatron_utils/model.py"
LOSS = "slime/backends/megatron_utils/loss.py"
QWEN = "slime_plugins/models/qwen3_5.py"
SOURCE = {
    "slime/backends/megatron_utils/cp_utils.py": "42ee59a946f15d1321e2cfc22721769216e5c5967046b498ed34c1b5a8e5c7d9",
    "slime/backends/megatron_utils/data.py": "f405d656f490edb479c09195c4aaf7789d957b926c17d2f793f3fb9482e97c36",
    ACTOR: "a405229c56cb7dc5eb6870fe089ef7986c5111ebd0a4e7d10d8bebbd0f951de1",
    MODEL: "693cdb2d59e25419b5378dd8eb717560ce1ab2307f8a7f0aba9c5e15effe17ee",
    LOSS: "e7564cd6b2aaafafebd5344c3865ce6e609c4bda87552913a9da1c5607978ccc",
    QWEN: "905c78ee17e70f979a23523a0d29cb60f4a55af909d673ab61b8909c6a324b9a",
    "slime/utils/tensor_backper.py": "87997a4f4dea6ca333c4438d4d843a15c1f950815833a0a4c0267fe885d81730",
    "slime/utils/dp_schedule.py": "ed87386712ecc0e296f038354878c9dd6f8ab5561832febe0f5f272caa9cfd02",
}


def check(relative, module=None):
    expected = SLIME / relative
    path = Path(module.__file__).resolve() if module is not None else expected
    if path != expected or sha256(path.read_bytes()).hexdigest() != SOURCE[relative]:
        raise RuntimeError(
            f"Unsupported Slime source at {path}. Check submodule sync and review the DIYRL adapter."
        )


def check_learner():
    """Verify the actual imported call sites before constructing a CP optimizer."""
    from importlib import import_module

    for path in (
        MODEL,
        LOSS,
        "slime/backends/megatron_utils/data.py",
        "slime/backends/megatron_utils/cp_utils.py",
        "slime/utils/dp_schedule.py",
    ):
        check(path, import_module(path.removesuffix(".py").replace("/", ".")))
