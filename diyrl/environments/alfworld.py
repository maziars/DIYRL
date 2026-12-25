"""Dressage ALFWorld rollout with an explicitly placed environment.

Adapted from dressage/recipes/alfworld/agent_whitebox.py at 3e3142f to await episode leases.
"""

from __future__ import annotations

from copy import copy
from functools import lru_cache
import os
import uuid
from pathlib import Path
from typing import Any

import dressage
from dressage.config import proxy_url
from dressage.proxy.proxy_client import ProxyClient
from dressage.rollout.generate.whitebox_agent import (
    WhiteboxAgent,
    extract_assistant_content,
    extract_finish_reason,
    make_generate,
)

from dressage.recipes.alfworld.tools import (
    ALFWORLD_INITIAL_USER_TEMPLATE,
    ALFWORLD_SYSTEM_PROMPT,
    ALFWORLD_TOOL_SCHEMAS,
    extract_assistant_message,
    extract_prompt_fallback,
    extract_structured_tool_calls,
    extract_task_text,
    first_command,
    format_admissible,
    format_invalid_response,
    format_tool_response,
    load_config,
)

from diyrl.profiles import uses_compact_alfworld

from .client import open_episode


_LEGACY_DATA_ROOT = Path("examples/data/alfworld/alfworld_data")


@lru_cache(maxsize=1)
def _proxy_with_timeout(timeout: float) -> ProxyClient:
    return ProxyClient(proxy_url(), timeout=timeout)


def action_from_turn(response, content, *, strict: bool):
    calls = extract_structured_tool_calls(response)
    if strict and (len(calls) != 1 or "<tool_call>" in content or "</tool_call>" in content):
        return None, None, "expected exactly one complete <tool_call> JSON block"
    return first_command(content, calls)


class ALFWorldEpisodeAgent(WhiteboxAgent):
    name = "alfworld_whitebox_agent"
    session_prefix = "alf"

    @property
    def proxy(self) -> ProxyClient:
        timeout = os.environ.get("DIYRL_PROXY_TIMEOUT")
        return _proxy_with_timeout(float(timeout)) if timeout else super().proxy

    async def rollout(self, sample: Any, sampling_params: dict[str, Any]) -> str:
        metadata = getattr(sample, "metadata", None)
        if not isinstance(metadata, dict):
            metadata = {}
            sample.metadata = metadata

        environment_metrics = metadata["diyrl_environment"] = {}
        metadata.update(task_success=False, num_steps=0, invalid_action_count=0)
        metadata.pop("alfworld_error", None)

        config = load_config()
        game_file = metadata.get("game_file")
        if not game_file:
            raise ValueError("alfworld sample.metadata missing game_file")
        root = Path(os.environ["DIYRL_ENVIRONMENT_ROOT"])
        worker_url = os.environ.get("DIYRL_ENVIRONMENT_WORKER")
        strict = uses_compact_alfworld(os.environ.get("DIYRL_MODEL"))
        seed = int(self.args.rollout_seed) + 1024 * sample.index if strict else None

        temperature = sampling_params.get("temperature", 1.0)
        max_tokens = int(
            sampling_params.get("max_new_tokens")
            or getattr(self.args, "rollout_max_response_len", 1024)
        )

        full_response_parts: list[str] = []
        task_success = False
        invalid_action_count = 0
        executed_steps = 0

        try:
            token = Path(os.environ["DIYRL_ENVIRONMENT_TOKEN_FILE"]).read_text().strip() if worker_url else None
            game = Path(game_file)
            if game.is_relative_to(_LEGACY_DATA_ROOT):
                game = game.relative_to(_LEGACY_DATA_ROOT)
            if not game.is_absolute() and not (root / game).is_file():
                # The pinned Dressage data preparer can emit paths relative to its checkout.
                upstream_game = (Path(dressage.__file__).resolve().parents[1] / game).resolve()
                if upstream_game.is_relative_to(root):
                    game = upstream_game
            async with open_episode(
                root, str(game), config["max_episode_steps"],
                os.environ["DIYRL_ENVIRONMENT_REVISION"], environment_metrics,
                worker_url=worker_url, token=token,
            ) as env:
                reset = await env.reset()
                obs, infos = reset["observation"], reset["infos"]
                task_text = extract_task_text(obs, extract_prompt_fallback(sample.prompt))
                admissible = list(infos.get("admissible_commands", []) or [])

                messages: list[dict[str, Any]] = [
                    {"role": "system", "content": ALFWORLD_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": ALFWORLD_INITIAL_USER_TEMPLATE.format(
                            task_text=task_text,
                            observation=(obs or "").strip()[:2000],
                            admissible_commands=format_admissible(admissible),
                        ),
                    },
                ]

                for step_idx in range(config["max_steps"]):
                    body = {
                        "model": "proxy-model",
                        "messages": messages,
                        "tools": ALFWORLD_TOOL_SCHEMAS,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                        "stream": False,
                    }
                    if seed is not None:
                        body["seed"] = (seed + step_idx) % 2**31
                    response = await self.chat(body, turn_id=f"alf-step{step_idx}")

                    assistant_msg = extract_assistant_message(response)
                    assistant_content = extract_assistant_content(response)
                    full_response_parts.append(assistant_content)
                    messages.append(assistant_msg)

                    finish = extract_finish_reason(response)
                    tc_id, command, reason = action_from_turn(response, assistant_content, strict=strict)
                    tool_call_id = tc_id or f"call_{uuid.uuid4().hex[:12]}"

                    if command is None:
                        invalid_action_count += 1
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": format_invalid_response(
                                    obs, admissible, reason or "unknown"
                                ),
                            }
                        )
                        if finish == "length":
                            break
                        continue

                    if command not in admissible:
                        invalid_action_count += 1
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": format_invalid_response(
                                    obs,
                                    admissible,
                                    f"command {command!r} is not in admissible commands",
                                ),
                            }
                        )
                        if finish == "length":
                            break
                        continue

                    result = await env.step(command)
                    obs, done, infos = result["observation"], result["done"], result["infos"]
                    executed_steps += 1
                    admissible = list(infos.get("admissible_commands", []) or [])
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call_id,
                            "content": format_tool_response(obs, admissible),
                        }
                    )

                    if infos.get("won", False):
                        task_success = True
                        break
                    if done:
                        break
                    if finish == "length":
                        break
        except Exception as exc:
            metadata["alfworld_error"] = str(exc)
            raise

        metadata["task_success"] = task_success
        metadata["num_steps"] = executed_steps
        metadata["invalid_action_count"] = invalid_action_count
        return "".join(full_response_parts)


_generate = make_generate(ALFWorldEpisodeAgent)


async def generate(args, sample, sampling_params, evaluation=False):
    if getattr(args, "diyrl_static_context", False):
        # Dressage normally trims a segment to the packing budget. A long
        # singleton may instead spill Adam, or be rejected intact by align().
        args = copy(args)
        args.max_tokens_per_gpu = None
    elif getattr(args, "diyrl_dp_limits", None):
        args = copy(args)
        args.max_tokens_per_gpu = args.diyrl_segment_limit if args.diyrl_overlength == "mask" else None
    return await _generate(args, sample, sampling_params, evaluation=evaluation)
