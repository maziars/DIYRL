"""Optional non-draining timeline reads for the pinned Dressage proxy only."""

import asyncio
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

_SOURCE = {
    "server.py": "642a3de0057f4d21a107a6f63508c42b8bc86b474743798b09a58aa3687fd23f",
    "trajectory_store.py": "df23383a88fd7a809e8a3bccb2eea30f956621f775c2081e5655f185cbefec78",
}


def _patched(text):
    # Keep the upstream authentication, validation and all consuming reads.
    edits = [
        ('    @app.post("/trajectory/read")',
         '    from diyrl.gb10.timeline import TimelineReader\n'
         '    timeline_reader = TimelineReader(trajectory_store)\n\n'
         '    @app.post("/trajectory/read")'),
        ('        if trajectory_id:\n            data = (',
         '        if trajectory_id and segment_view == "timeline" and not drain:\n'
         '            return await timeline_reader.read(trajectory_id, instance_id)\n\n'
         '        if trajectory_id:\n            data = ('),
    ]
    for old, new in edits:
        if text.count(old) != 1:
            raise RuntimeError("Dressage trajectory read hook moved")
        text = text.replace(old, new)
    return text


@contextmanager
def patched_dressage(source):
    """Keep the disposable copy alive for the entire proxy process."""
    with TemporaryDirectory(prefix="diyrl-proxy-") as tmp:
        root = Path(tmp)
        shutil.copytree(Path(source) / "dressage", root / "dressage", ignore=shutil.ignore_patterns("__pycache__"))
        proxy = root / "dressage/proxy"
        for name, digest in _SOURCE.items():
            if sha256((proxy / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Unsupported Dressage source for timeline offload: {name}")
        server = proxy / "server.py"
        server.write_text(_patched(server.read_text()))
        yield root


@contextmanager
def proxy_env(env, source, enabled):
    if not enabled:
        yield env
        return
    with patched_dressage(source) as root:
        server = root / "dressage/proxy/server.py"
        yield {**env, "PYTHONPATH": str(root) + os.pathsep + env["PYTHONPATH"],
               "DIYRL_TIMELINE_SERVER": str(server), "DIYRL_TIMELINE_SHA256": sha256(server.read_bytes()).hexdigest()}


def verify_import():
    if target := os.environ.get("DIYRL_TIMELINE_SERVER"):
        from dressage.proxy import server, trajectory_store

        path = Path(server.__file__).resolve()
        store = Path(trajectory_store.__file__).resolve()
        if (path != Path(target).resolve() or store != path.with_name("trajectory_store.py")
                or sha256(path.read_bytes()).hexdigest() != os.environ["DIYRL_TIMELINE_SHA256"]
                or sha256(store.read_bytes()).hexdigest() != _SOURCE[store.name]):
            raise RuntimeError("The proxy did not import the verified Dressage timeline patch")


# Only flat JSON primitives in these four large fields can bypass conversion.
# TransferQueue references, non-standard scalars and arbitrary metadata use FastAPI.
_TIMELINE_ARRAY_TYPES = {
    "tokens": (int,),
    "full_loss_mask": (int,),
    "full_logprobs": (float, int),
    "full_versions": (str,),
}


def _encode_row(row: dict) -> dict:
    """Avoid a second recursive copy of long, already JSON-compatible token arrays."""
    from fastapi.encoders import jsonable_encoder

    # Placeholders preserve wire order. Only the read-only snapshot's lists
    # are shared until JSONResponse renders the bytes on this worker thread.
    metadata = row.copy()
    arrays = {}
    for key, types in _TIMELINE_ARRAY_TYPES.items():
        values = row.get(key)
        if type(values) is list and all(type(x) in types for x in values):
            arrays[key] = values
            metadata[key] = None
    encoded = jsonable_encoder(metadata)
    encoded.update(arrays)
    return encoded


class TimelineReader:
    """Read finalized records only. A drain can detach them while they are encoded."""

    def __init__(self, store):
        self.store = store
        self.capacity = asyncio.Semaphore(1)

    def _render(self, trajectory_id, instance_id):
        from fastapi.responses import JSONResponse

        store = self.store
        # The proxy transfers ownership at write_many. Subsequent operations
        # only change index membership. Hold strong references, never expose
        # these objects to clients or modify their nested data.
        with store._lock:
            selected = tuple(item for item in store._by_trajectory.get(trajectory_id, ())
                             if (instance_id is None or item.instance_id == instance_id)
                             and store._item_segment_view(item) == "timeline")
            stats = dict(total_items=sum(map(len, store._by_instance.values())),
                         total_instances=len(store._by_instance), ready_instances=len(store._ready_instances_locked()))
        ordered = sorted(selected, key=lambda item: (item.segment_index, item.timestamp))
        # Only immutable response bytes cross back to the event loop.
        return JSONResponse({
            "success": bool(ordered),
            "mode": "trajectory",
            "data": [_encode_row(item.to_dict()) for item in ordered],
            "meta_info": stats,
            "drained": False,
        })

    async def read(self, trajectory_id, instance_id):
        await self.capacity.acquire()
        try:
            work = asyncio.get_running_loop().run_in_executor(None, self._render, trajectory_id, instance_id)
        except BaseException:
            self.capacity.release()
            raise

        def completed(future):
            self.capacity.release()
            if not future.cancelled():
                future.exception()  # Retrieve errors even when the client has disconnected.

        work.add_done_callback(completed)
        return await asyncio.shield(work)
