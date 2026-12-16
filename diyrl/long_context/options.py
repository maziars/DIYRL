"""Shared options for prepared batches and online rollouts."""

from .packing import Budgets


def add_options(parser):
    parser.add_argument("--resident-tokens-per-gpu", type=int, default=Budgets.resident)
    parser.add_argument("--evicted-tokens-per-gpu", type=int, default=Budgets.evicted)
    parser.add_argument("--optimizer-eviction", choices=("never", "auto", "always"), default="auto")
    parser.add_argument(
        "--pg-reducer", help="Import path to a Slime-compatible policy-gradient reducer factory"
    )
    parser.add_argument("--gdn", choices=("heads", "gather"), default="heads")


def budgets(args):
    return Budgets(args.resident_tokens_per_gpu, args.evicted_tokens_per_gpu, args.optimizer_eviction)


def model_args(flags):
    if flags[:3] != ["--spec", "slime_plugins.models.qwen3_5", "get_qwen3_5_spec"]:
        raise RuntimeError("Pinned Slime Qwen3.5-4B model arguments changed")
    return ["--spec", "diyrl.long_context.spec", "get_spec", *flags[3:]]
