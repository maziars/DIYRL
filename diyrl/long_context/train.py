"""Run a fixed program of complete SFT or RL updates from JSONL."""

import argparse
import json
from pathlib import Path

from .options import add_options, budgets


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-checkpoint", type=Path, required=True)
    parser.add_argument("--megatron-checkpoint", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--updates", type=Path, required=True, help="JSONL, one complete optimizer update per line"
    )
    parser.add_argument("--save-interval", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--memory-gib", type=float, default=94)
    add_options(parser)
    args = parser.parse_args()
    if args.save_interval < 1:
        parser.error("Expected a positive save interval")
    return args


def main():
    args = arguments()
    import torch.distributed as dist
    from slime.utils.distributed_utils import get_gloo_group

    from .program import program, save_cursor, verify
    from .step import validated
    from .trainer import initialize

    limits = budgets(args)
    with args.updates.open() as source:
        total = sum(bool(line.strip()) for line in source)
    actor = initialize(
        args.hf_checkpoint,
        args.megatron_checkpoint,
        args.output,
        updates=total,
        resume=args.resume_from,
        gdn=args.gdn,
        lr=args.lr,
        reducer=args.pg_reducer,
        memory_gib=args.memory_gib,
    )
    try:
        group = get_gloo_group()
        total = validated(lambda: verify(args.updates, actor.iteration, args.resume_from), group)

        def report(event, **fields):
            print(json.dumps(dict(rank=dist.get_rank(), event=event, **fields)), flush=True)

        report("loaded", iteration=actor.iteration, world_size=dist.get_world_size())
        for index, (digest, line) in enumerate(program(args.updates), 1):
            if index <= actor.iteration:
                continue
            item = json.loads(line)
            result = actor.update(item["rows"], item["objective"], limits, notify=report)
            report("update", **result)
            if index % args.save_interval == 0 or index == total:

                def write_cursor():
                    if dist.get_rank() == 0:
                        save_cursor(args.output / "train", index, digest)
                    return None, (index, digest)

                validated(write_cursor, group)
                actor.save()
                report("checkpoint", iteration=index)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
