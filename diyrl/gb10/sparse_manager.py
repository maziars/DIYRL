"""Private copy of the pinned Ray manager with a single DP planning seam.

The upstream manager is already @ray.remote. Keep its exact packaging code,
including Ray's tensor transport. Do not mutate the shared Slime module.
"""

import ast
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from . import compat


def _manager_source(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != "fe56c717cdcecc7395b1dfe0ae8b9dd96b07c02ed628412e03c131ee03b4f9fc":
        raise RuntimeError("Review the sparse DP dispatch adapter against the new Slime rollout manager")
    text = raw.decode()
    node, = [n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "RolloutManager"]
    code = ast.get_source_segment(text, node)
    start = code.index("        partitions, micro_batch_indices, num_microbatches, global_batch_sizes = build_dp_schedule(")
    end = code.index("        # Package per-rank rollout_data", start)
    code = code[:start] + """        from diyrl.long_context.dp_schedule import dispatch
        schedule, tickets = dispatch(self.args, self.train_parallel_config, data, self.rollout_id)
        partitions, micro_batch_indices, num_microbatches, global_batch_sizes = schedule

""" + code[end:]
    if code.count('rollout_data = {"partition": partition}') != 1:
        raise RuntimeError("Unexpected Slime partition packaging")
    return code.replace('rollout_data = {"partition": partition}',
                        'rollout_data = {"partition": partition, "diyrl_dispatch": tickets[r]}')


@lru_cache(maxsize=1)
def manager():
    import ray
    from slime.ray import rollout

    path = compat.SLIME / "slime/ray/rollout.py"
    if Path(rollout.__file__).resolve() != path.resolve():
        raise RuntimeError("Unexpected Slime rollout manager path")
    # The copy is serialized by value like any function-local Ray actor.
    namespace = dict(vars(rollout), __name__="diyrl.gb10._sparse_collector")
    exec(compile(_manager_source(path), str(path), "exec"), namespace)
    return ray.remote(namespace["RolloutManager"])
