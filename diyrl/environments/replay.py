"""Compare a fixed ALFWorld action trace on the Spark and an environment worker."""

import argparse
import asyncio
import json
from pathlib import Path

from .client import open_episode


async def run(args: argparse.Namespace, actions: list[str]) -> dict:
    local_metrics, remote_metrics = {}, {}

    async def trace(metrics, **worker):
        async with open_episode(
            args.dataset_root, args.game, args.max_steps, args.dataset_revision, metrics, **worker,
        ) as episode:
            events = [await episode.reset()]
            for action in actions:
                previous = events[-1]
                if previous.get("done"):
                    raise ValueError(f"Episode ended before action {len(events)}")
                if action not in previous["infos"]["admissible_commands"]:
                    raise ValueError(f"Action {len(events)} is inadmissible: {action!r}")
                events.append(await episode.step(action))
            return [{key: value for key, value in event.items() if key != "seconds"} for event in events]

    local = await trace(local_metrics)
    remote = await trace(remote_metrics, worker_url=args.worker, token=args.token_file.read_text().strip())
    for index, (left, right) in enumerate(zip(local, remote, strict=True)):
        if left != right:
            raise ValueError(f"Local and remote ALFWorld traces differ at transition {index}")
    final = local[-1]
    if args.expect_win and not (final["done"] and final["infos"]["won"] and final["reward"] == 1.0):
        raise ValueError("The fixed actions did not complete the task with reward 1.0")
    return {
        "game": args.game, "dataset_revision": args.dataset_revision, "fixture_digest": local_metrics["fixture_digest"],
        "command_names": "demangled", "max_steps": args.max_steps, "actions": actions,
        "trace": local, "local": local_metrics, "remote": remote_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-revision", default="alfworld-2.1.1")
    parser.add_argument("--game", required=True)
    parser.add_argument("--actions", type=Path, required=True, help="JSON array of ALFWorld commands")
    parser.add_argument("--worker", required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--expect-win", action="store_true", help="Require a terminal task win at reward 1.0")
    args = parser.parse_args()
    actions = json.loads(args.actions.read_text())
    if not isinstance(actions, list) or not actions or not all(isinstance(action, str) and action for action in actions):
        parser.error("Provide a nonempty JSON array of commands")
    print(json.dumps(asyncio.run(run(args, actions)), indent=2))


if __name__ == "__main__":
    main()
