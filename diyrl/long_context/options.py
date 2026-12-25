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


def online_options(parser):
    """Defaults depend on the selected layout. CP=1 keeps its 4B profile budget."""
    add_options(parser)
    parser.set_defaults(resident_tokens_per_gpu=None, evicted_tokens_per_gpu=None, optimizer_eviction=None)
    parser.add_argument("--max-training-sequence-length", type=int, help="Maximum positions in one training segment")
    parser.add_argument("--overlength-policy", choices=("mask", "reject"),
                        help="Mask a clipped ALFWorld segment or reject it intact")
    parser.add_argument("--kl-loss-coef", type=float,
                        help="KL loss coefficient (default 0.001 on CP=1, zero on CP=2). Zero omits the reference.")
    parser.add_argument("--skip-zero-gradient", action="store_true",
                        help="Skip zero policy contributions when the complete objective permits it")
    parser.add_argument("--pg-aggregation", choices=("native", "rollout", "fixed", "token"), default="native")
    parser.add_argument("--pg-divisor", type=float)
    parser.add_argument("--pg-contract", help="Import path of a trusted reduction declaration for an external objective")


def resolve_online(args, profile):
    import math
    from diyrl.gb10.dp_packing import Limits

    args.dp_limits = None
    static = args.context_parallel_size == 2
    if args.kl_loss_coef is None:
        args.kl_loss_coef = 0. if static else 0.001
    if not math.isfinite(args.kl_loss_coef) or args.kl_loss_coef < 0 or static and args.kl_loss_coef:
        raise ValueError("Expected a nonnegative KL loss coefficient. Static CP requires zero KL.")
    if (args.pg_aggregation == "fixed") != (args.pg_divisor is not None):
        raise ValueError("Only fixed aggregation requires --pg-divisor")
    if args.pg_divisor is not None and (not math.isfinite(args.pg_divisor) or args.pg_divisor <= 0):
        raise ValueError("Expected a finite positive --pg-divisor")
    if args.pg_aggregation != "native" and (args.pg_reducer or args.pg_contract):
        raise ValueError("Select one built-in or custom policy aggregation")
    if static:
        if args.max_training_sequence_length is not None or args.overlength_policy:
            raise ValueError("The separate training segment policy currently applies to CP=1 only")
        if args.resident_tokens_per_gpu is None:
            args.resident_tokens_per_gpu = Budgets.resident
        if args.evicted_tokens_per_gpu is None:
            args.evicted_tokens_per_gpu = Budgets.evicted
        args.optimizer_eviction = args.optimizer_eviction or "auto"
        budgets(args)
        return
    if args.gdn != "heads":
        raise ValueError("Head layout overrides require CP=2")
    frozen = args.pg_aggregation != "native" or args.pg_contract or args.pg_reducer
    if frozen and (args.kl_loss_coef or getattr(args, "entropy_coef", 0)):
        raise ValueError("Custom policy reductions require zero KL and entropy coefficients")
    if not (args.skip_zero_gradient or frozen) and all(value is None for value in (
        args.resident_tokens_per_gpu, args.evicted_tokens_per_gpu, args.optimizer_eviction,
        args.max_training_sequence_length, args.overlength_policy,
    )):
        return
    if not profile.compact_alfworld or getattr(args, "fixed_batches", None):
        raise ValueError("Custom CP=1 budgets currently require an online 4B ALFWorld recipe")
    resident = args.resident_tokens_per_gpu if args.resident_tokens_per_gpu is not None else profile.max_tokens_per_gpu
    evicted = args.evicted_tokens_per_gpu if args.evicted_tokens_per_gpu is not None else resident
    args.dp_limits = Limits(resident, evicted, args.optimizer_eviction or "auto")
    if args.max_training_sequence_length is None:
        args.max_training_sequence_length = profile.max_tokens_per_gpu
        args.overlength_policy = args.overlength_policy or "mask"
    elif args.max_training_sequence_length < 2:
        raise ValueError("A training segment requires at least two positions")
    else:
        args.overlength_policy = args.overlength_policy or "reject"
