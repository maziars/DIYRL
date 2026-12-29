"""CLI shared by the recipe, trainer and hybrid generation proxy."""

DEFAULT_PORT = 30000


def add_options(parser):
    group = parser.add_argument_group("Hybrid generation routing")
    group.add_argument("--generation-admission", choices=("immediate", "joint"), default="immediate",
                       help="Admit async disk workers as ready or open the planned set together after verification")
    group.add_argument("--hybrid-router", choices=("local", "smg"), default="local",
                       help="Use DIYRL's local selector (default) or one SGLang Router for disk sidecars")
    group.add_argument("--smg-mac-addresses", type=int, choices=range(1, 5), default=1,
                       help="SMG addresses sharing a single physical Mac controller, cache and slot budget")
    group.add_argument("--router-cache-threshold", type=float,
                       help="SMG prefix match fraction required to prefer locality (default 0.75)")
    group.add_argument("--router-balance-abs-threshold", type=int,
                       help="SMG request-count gap for overriding locality (default 8)")
    group.add_argument("--router-balance-rel-threshold", type=float,
                       help="SMG load ratio for overriding locality. Both thresholds must be exceeded (default 1.25)")
    group.add_argument("--release-after-turn", action="store_true",
                       help="Free each hybrid generation slot between calls while keeping the TITO session (automatic for SMG)")


def resolve_options(args, *, disk_sidecar, hybrid=True, asynchronous=False, mac=False):
    if args.generation_admission == "joint" and not (asynchronous and hybrid and disk_sidecar and mac):
        raise ValueError("--generation-admission joint needs async disk-sidecar generation with a Mac")
    if args.smg_mac_addresses != 1 and (args.hybrid_router != "smg" or not mac):
        raise ValueError("--smg-mac-addresses requires --hybrid-router smg and participating Mac generation")
    if args.release_after_turn and not hybrid:
        raise ValueError("--release-after-turn requires colocated Spark generation")
    if args.hybrid_router == "local":
        if any(v is not None for v in (
            args.router_cache_threshold, args.router_balance_abs_threshold, args.router_balance_rel_threshold
        )):
            raise ValueError("Router thresholds require --hybrid-router smg")
        return

    if not (hybrid and disk_sidecar):
        raise ValueError("--hybrid-router smg requires Spark generation with the disk-sidecar adapter")
    if not 1 <= args.router_port <= 65535:
        raise ValueError("--router-port must be in the range 1–65535")
    if args.router_port == getattr(args, "port", getattr(args, "proxy_port", None)):
        raise ValueError("The proxy and router require distinct ports")
    args.release_after_turn = True
    if args.router_cache_threshold is None:
        args.router_cache_threshold = 0.75
    if args.router_balance_abs_threshold is None:
        args.router_balance_abs_threshold = 8
    if args.router_balance_rel_threshold is None:
        args.router_balance_rel_threshold = 1.25

    # The pinned router accepts usize for the absolute threshold and f32 for ratios.
    if not 0 <= args.router_cache_threshold <= 1:
        raise ValueError("--router-cache-threshold must be between 0 and 1 inclusive")
    if not 0 <= args.router_balance_abs_threshold < 2**64:
        raise ValueError("--router-balance-abs-threshold must be a nonnegative 64-bit integer")
    if not 1 <= args.router_balance_rel_threshold <= 3.4028234663852886e38:
        raise ValueError("--router-balance-rel-threshold must be finite, fit float32 and be at least 1")


def validate_options(parser, args, **placement):
    try:
        resolve_options(args, **placement)
    except ValueError as exc:
        parser.error(str(exc))


def proxy_arguments(args):
    flags = ["--release-after-turn"] if args.release_after_turn else []
    if args.generation_admission == "joint":
        flags.extend(["--generation-admission", "joint"])
    if args.smg_mac_addresses != 1:
        flags.extend(["--smg-mac-addresses", str(args.smg_mac_addresses)])
    if args.hybrid_router == "smg":
        flags.extend([
            "--hybrid-router", "smg", "--router-port", str(args.router_port),
            "--router-cache-threshold", str(args.router_cache_threshold),
            "--router-balance-abs-threshold", str(args.router_balance_abs_threshold),
            "--router-balance-rel-threshold", str(args.router_balance_rel_threshold),
        ])
    return flags
