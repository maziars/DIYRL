"""ALFWorld fixture identity and isolated TextWorld execution."""

import asyncio
from contextlib import suppress
from functools import lru_cache
import hashlib
import multiprocessing
from pathlib import Path
from time import monotonic

from pydantic import BaseModel, Field


class EnvironmentSpec(BaseModel):
    revision: str = Field(min_length=1)
    game: str
    digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    max_steps: int = Field(gt=0)


class EnvironmentStep(BaseModel):
    sequence: int = Field(gt=0)
    command: str = Field(min_length=1)


def resolve_game(root: Path, game: str) -> Path:
    path = (root / game).resolve()
    if Path(game).is_absolute() or not path.is_relative_to(root.resolve()) or path.suffix != ".tw-pddl":
        raise ValueError("Expected a .tw-pddl path relative to the dataset root")
    return path


@lru_cache(maxsize=8192)
def fixture_digest(game: Path) -> str:
    digest = hashlib.sha256()
    for path in (game, *(game.parent / name for name in ("initial_state.pddl", "receps.json", "traj_data.json"))):
        if path == game or path.is_file():
            digest.update(path.name.encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _make_env(game: str, spec: EnvironmentSpec):
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
    from textworld.gym.envs import TextworldGymEnv

    return TextworldGymEnv(
        gamefiles=[game],
        request_infos=textworld.EnvInfos(won=True, admissible_commands=True, description=True, inventory=True),
        batch_size=1, asynchronous=True, auto_reset=False, max_episode_steps=spec.max_steps,
        wrappers=[AlfredDemangler],
    )


def _serve(connection, game: str, spec: EnvironmentSpec) -> None:
    env = None
    try:
        env = _make_env(game, spec)
        connection.send((True, None))
        while True:
            action = connection.recv()
            start = monotonic()
            if action is None:
                observation, infos = env.reset()
                result = {"observation": observation}
            else:
                observation, reward, done, infos = env.step(action)
                result = {"observation": observation, "reward": float(reward), "done": bool(done)}
            result["infos"] = {
                "admissible_commands": list(infos.get("admissible_commands") or ()),
                "won": bool(infos.get("won")),
            }
            connection.send((True, {**result, "seconds": monotonic() - start}))
    except EOFError:
        pass
    except Exception as error:
        with suppress(BrokenPipeError):
            connection.send((False, str(error)))
    finally:
        if env is not None:
            env.close()
        connection.close()


class NativeEnvironment:
    """Own the process-global PDDL state for one episode."""

    def __init__(self, game: Path, spec: EnvironmentSpec):
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_serve, args=(child, str(game), spec), daemon=True)
        try:
            self.process.start()
        except BaseException:
            self.connection.close()
            raise
        finally:
            child.close()

    def receive(self) -> dict | None:
        if not self.connection.poll(120):
            raise TimeoutError("TextWorld child did not respond")
        ok, result = self.connection.recv()
        if not ok:
            raise RuntimeError(result)
        return result

    def request(self, command: str | None) -> dict:
        self.connection.send(command)
        return self.receive()

    def close(self) -> None:
        self.connection.close()
        self.process.join(timeout=1)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.process.close()


async def native_call(function, *args):
    """Wait for the native operation to finish before releasing its lease lock."""
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        with suppress(Exception):
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
            if not task.cancelled():
                task.exception()
        raise
