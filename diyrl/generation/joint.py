"""Publish to verified Spark and Studio workers and reclaim Spark memory for training."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
from threading import Event
from time import monotonic, time

import httpx

from .admission import Publication
from .lease_cleanup import drain_receipt
from .protocol import checkpoint_manifest, manifest_digest, validate_generation
from .publish import publish, remaining, verified_mac_status, worker_client


class JointPhaseSwap:
    def __init__(self, spark_pool, routing, mac_id, mac_origin, mac_slots, spark_slots, *, verify_serving_profile,
                 joint_admission=False, smg_mac_addresses=None):
        if not 1 <= len(spark_pool.origins) <= 2 or mac_id in spark_pool.origins:
            raise ValueError("Expected one or two distinct Spark workers")
        if bool(mac_origin) != bool(mac_id) or bool(mac_origin) != (mac_slots > 0):
            raise ValueError("A configured Studio needs an origin, worker identity and generation slots")
        self.sparks = spark_pool
        self.routing = routing
        self.mac_id = mac_id
        self.mac_origin = mac_origin.rstrip("/") if mac_origin else None
        self.mac_slots = mac_slots
        self.spark_slots = spark_slots
        self.verify_serving_profile = verify_serving_profile
        self.pids = None
        self.spark_width = None
        self.weight_files = None
        self.admitted_backends = set()
        self.joint_admission = joint_admission
        self.proxy_epoch = None
        self.smg_mac_addresses = smg_mac_addresses
        self.mac_epoch = None
        self.publication_id = None

    @classmethod
    def from_env(cls, *, verify_serving_profile):
        from .spark_disk_pool import SparkDiskPool

        routing = worker_client(os.environ["DRESSAGE_PROXY_URL"], Path(os.environ["DIYRL_GENERATION_TOKEN_FILE"]))
        return cls(SparkDiskPool.from_env(), routing, os.environ.get("DIYRL_MAC_WORKER_ID"),
                   os.environ.get("DIYRL_GENERATION_WORKER"), int(os.environ.get("DIYRL_MAC_GENERATION_SLOTS", "0")),
                   int(os.environ["DIYRL_SPARK_GENERATION_SLOTS"]), verify_serving_profile=verify_serving_profile,
                   joint_admission=os.environ.get("DIYRL_GENERATION_ADMISSION", "immediate") == "joint",
                   smg_mac_addresses=int(os.environ.get("DIYRL_SMG_MAC_ADDRESSES", "0")))

    def require_idle(self, rollout_id, record):
        started = monotonic()
        state = self.routing.get("/hybrid/status").raise_for_status().json()
        if state["trajectories"] or any(w["accepting"] or w["in_flight"] or w["active_trajectories"]
                                       for w in state["workers"].values()):
            raise RuntimeError("The rollout proxy is already serving a generation cohort")
        if bool(state.get("proxy_epoch")) != self.joint_admission:
            raise RuntimeError("Trainer and proxy disagree on asynchronous generation admission")
        if self.joint_admission:
            if (state.get("publication") or state.get("configured_workers") != {
                    **self.sparks.origins, self.mac_id: self.mac_origin}
                    or state.get("routing_slots") != {"cuda": self.spark_slots, "mac": self.mac_slots}):
                raise RuntimeError("Joint admission requires a fresh proxy with the planned workers and slots")
            router = state.get("router")
            addresses = router["mac_addresses"] if router else 0
            if self.smg_mac_addresses is not None and self.smg_mac_addresses != addresses:
                raise RuntimeError("Trainer and proxy disagree on the SMG address count")
            if router and (not router["running"] or router["registry_failed"] or router["members"]):
                raise RuntimeError("Joint admission requires a healthy empty router")
            self.proxy_epoch = state["proxy_epoch"]
            self.smg_mac_addresses = addresses
        workers = self.sparks.require_idle()
        widths = {worker.get("slots") for worker in workers.values()}
        if len(widths) != 1 or None in widths or min(widths) < self.spark_slots:
            raise RuntimeError("Use equal native widths on the Sparks and enough slots for the requested traffic")
        self.spark_width = widths.pop()
        record("cohort_idle", started, rollout_id, workers=workers)

    def _drain_cohort(self):
        drained = drain_receipt(self.routing.post("/hybrid/cohort/drain", timeout=1260))
        if drained["trajectories"] or any(w["accepting"] or w["in_flight"] or w["active_trajectories"]
                                          for w in drained["workers"].values()):
            raise RuntimeError("The generation cohort has outstanding admissions")
        return drained

    def _release_sparks(self):
        released = self.sparks.release()
        if set(released) != set(self.sparks.origins) or any(
            receipt.get("worker_id") != name or receipt.get("state") != "released"
            or receipt.get("child_pid") is not None or receipt.get("after", {}).get("serving_process_count") != 0
            for name, receipt in released.items()
        ):
            raise RuntimeError("All configured Spark sidecars must confirm native process exit before training")
        return released

    def _yield_sparks(self, rollout_id, record):
        started = monotonic()
        if getattr(self.sparks, "keep_alive", False) is True:
            workers = self.sparks.park()
            record("spark_cache_release", started, rollout_id, workers=workers)
        else:
            workers = self._release_sparks()
            record("spark_process_release", started, rollout_id, workers=workers)

    def release(self, rollout_id, record):
        started = monotonic()
        drained = self._drain_cohort()
        record("cohort_drain", started, rollout_id, lease_cleanup=drained.get("lease_cleanup", {}),
               spark_dispatch=drained.get("spark_dispatch", {}),
               **({"router": drained["router"]} if "router" in drained else {}))
        self._yield_sparks(rollout_id, record)

    def enter_training(self, actor, rollout_id, record):
        self.release(rollout_id, record)
        self._restore_optimizer(actor, rollout_id, record)

    def _restore_optimizer(self, actor, rollout_id, record, *, terminal=False):
        started = monotonic()
        if not terminal and getattr(actor, "defer_optimizer_reload", False) is True:
            record("spark_optimizer_reload_deferred", started, rollout_id)
            return
        ranks = actor.phaseswap_reload()
        if len(ranks) != len(self.sparks.origins):
            raise RuntimeError("Every configured Spark learner rank must acknowledge optimizer restore")
        record("spark_optimizer_reload", started, rollout_id, ranks=ranks)

    def _request_drain(self, backend, publication_id, timeout=1200):
        body = {"backend": backend, "timeout": min(timeout, 1200)}
        if self.joint_admission:
            body["publication_id"] = publication_id
        result = drain_receipt(self.routing.post("/hybrid/drain", json=body,
                                                 timeout=timeout if self.joint_admission else timeout + 60))
        if result.get("backend") != backend or (
                self.joint_admission and result.get("publication_id") != publication_id):
            raise RuntimeError(f"Unexpected drain receipt for {backend}")
        return result

    def _drain_backend(self, backend):
        if backend not in self.admitted_backends:
            return None
        result = self._request_drain(backend, self.publication_id)
        self.admitted_backends.discard(backend)
        return result

    def drain_sparks(self, rollout_id, record):
        started = monotonic()
        result = self._drain_backend("cuda")
        if result is not None:
            record("spark_drain", started, rollout_id, result=result)

    def enter_training_after_drain(self, actor, rollout_id, record):
        if "cuda" in self.admitted_backends:
            raise RuntimeError("Drain Spark admission before restoring optimizer memory")
        if self.sparks.target is not None:
            self._yield_sparks(rollout_id, record)
            self._restore_optimizer(actor, rollout_id, record)

    def _admit(self, workers):
        for name, worker in workers.items():
            # A lost HTTP response can follow successful registration. Drain on every attempted PUT.
            self.admitted_backends.add(worker["backend"])
            self.routing.put(f"/hybrid/workers/{name}", json=worker).raise_for_status()

    def _mac_worker(self, http, mac, version, digest, context, *, deadline=None):
        mac_status = verified_mac_status(http, mac, self.verify_serving_profile, deadline=deadline)
        if self.joint_admission and (
            not mac.get("activation_epoch") or mac["activation_epoch"] != mac_status.get("activation_epoch")
            or any(mac_status.get(key) for key in ("activating", "in_flight", "active_trajectories", "unconfirmed_requests"))
        ):
            raise RuntimeError("The Studio did not confirm a clean, verified activation")
        if (mac_status["worker_id"] != self.mac_id or mac_status.get("slots", 0) < self.mac_slots
                or mac_status.get("context_length", 0) < context
                or min(mac_status.get("max_input_tokens") or 0, mac_status.get("max_context_tokens") or 0) <= 0):
            raise RuntimeError("Mac worker identity, serving layout or capacity changed")
        pids = (mac.get("child_pid"), mac.get("scheduler_pid"))
        if ((self.pids is not None and self.pids != pids)
                or mac.get("version") != version or mac.get("manifest_sha256") != digest):
            raise RuntimeError("The Studio did not confirm this manifest with its resident MLX process")
        if deadline is None:
            self.pids = pids
        mac.update({k: mac_status[k] for k in ("decode_width", "max_total_tokens", "active_token_budget")
                    if mac_status.get(k) is not None})
        return {self.mac_id: {"backend": "mac", "url": self.mac_origin, "slots": self.mac_slots,
                              "native_version": version, "version": version,
                              "max_context_tokens": min(context, mac_status["max_context_tokens"]),
                              "max_input_tokens": mac_status["max_input_tokens"]}}

    def _spark_workers(self, sparks, version, digest):
        if set(sparks) != set(self.sparks.origins):
            raise RuntimeError("Missing or duplicate physical workers in the publication cohort")
        workers = {}
        for name, receipt in sparks.items():
            if (receipt.get("worker_id") != name or receipt.get("url") != self.sparks.origins[name]
                    or receipt.get("version") != version or receipt.get("native_version") != version
                    or receipt.get("manifest_sha256") != digest or receipt.get("slots", 0) < self.spark_slots
                    or min(receipt.get("max_context_tokens", 0), receipt.get("max_input_tokens", 0)) <= 0):
                raise RuntimeError(f"Spark {name} failed to confirm the expected policy, identity or capacity")
            self.verify_serving_profile("cuda", name, receipt)
            width = receipt["slots"]
            if self.spark_width is not None and width != self.spark_width:
                raise RuntimeError("All Spark workers must keep the same native width throughout a run")
            self.spark_width = width
            workers[name] = {"backend": "cuda", "slots": self.spark_slots, **{k: receipt[k] for k in
                             ("url", "version", "native_version", "max_context_tokens", "max_input_tokens")}}
            if receipt.get("dispatch_epoch") is not None:
                workers[name]["dispatch_epoch"] = receipt["dispatch_epoch"]
        return workers

    @staticmethod
    def _probe(http, workers, version, timeout):
        # Check selected IDs, scores and the native version on each authenticated data-plane endpoint.
        probe = {"input_ids": [17, 18], "return_logprob": True, "logprob_start_len": -1,
                 "sampling_params": {"temperature": 0, "max_new_tokens": 1}}
        samples = {}
        for name, worker in workers.items():
            request = {**probe, "rid": f"diyrl-publish-{version}-{name}"}
            result = http.post(f"{worker['url']}/policies/{version}/generate", json=request, timeout=timeout)
            body = result.raise_for_status().json()
            validate_generation(body, 2, version)
            if len(body["output_ids"]) != 1:
                raise RuntimeError(f"Worker {name} returned an unexpected publication probe length")
            samples[name] = {"token": body["output_ids"][0], "logprob": body["meta_info"]["output_token_logprobs"][0][0]}
        return samples

    def _commit(self, plan, deadline):
        """Retry only an identical control message. Never repeat a probe or generation."""
        key = plan.publication_id
        roles = {w.backend for w in plan.workers.values()}
        # Own cleanup even if the server committed but the response was lost.
        self.publication_id = key
        self.admitted_backends.update(roles)
        try:
            for attempt in range(2):
                try:
                    result = self.routing.put("/hybrid/publication", json=plan.model_dump(),
                                              timeout=min(30., remaining(deadline))).raise_for_status().json()
                    break
                except httpx.TransportError:
                    if not attempt:
                        continue
                    status = self.routing.get("/hybrid/status", timeout=min(5., remaining(deadline)))
                    state = status.raise_for_status().json()
                    result = state.get("publication") or {}
                    members = state.get("workers", {})
                    router = state.get("router")
                    if (state.get("proxy_epoch") != self.proxy_epoch or set(members) != set(plan.workers)
                            or bool(self.smg_mac_addresses) != (router is not None)):
                        raise
                    if router is not None and (router.get("running") is not True
                                               or router.get("registry_failed") is not False
                                               or router.get("members") != result.get("endpoints")):
                        raise
                    for name, worker in plan.workers.items():
                        deployed = members[name]
                        if (deployed.get("failed") is not False or deployed.get("accepting") is not True
                                or not worker.model_dump().items() <= deployed.items()):
                            raise
            if (result.get("publication_id") != key or result.get("version") != plan.version
                    or result.get("manifest_sha256") != plan.manifest_sha256
                    or result.get("workers") != sorted(plan.workers)
                    or result.get("endpoints") != len(plan.workers) - 1 + max(1, plan.smg_mac_addresses)):
                raise RuntimeError("The proxy failed to confirm the exact physical generation plan")
            return result
        except BaseException as original:
            # DELETE can overtake PUT. If commit won, retain cleanup ownership.
            try:
                committed = self.routing.delete(f"/hybrid/publication/{key}", timeout=5).raise_for_status().json()
                if committed is None:
                    self.admitted_backends.difference_update(roles)
            except Exception as cleanup:
                original.add_note(f"Could not confirm publication cancellation: {type(cleanup).__name__}")
            raise

    def _publish_together(self, workers, receipts, use_sparks, version, digest, deadline, ready_at,
                          rollout_id, record):
        evidence = {name: {**worker, **{k: receipts[name].get(k) for k in (
            "manifest_sha256", "child_pid", "scheduler_pid")}} for name, worker in workers.items()}
        plan = Publication(version=version, manifest_sha256=digest, workers=evidence,
                           proxy_epoch=self.proxy_epoch, previous_id=self.publication_id,
                           use_sparks=use_sparks, smg_mac_addresses=self.smg_mac_addresses,
                           expires_at=time()+remaining(deadline))
        started = monotonic()
        result = self._commit(plan, deadline)
        holds = {name: max(0., result["opened_at"] - ready) for name, ready in ready_at.items()}
        record("joint_admission", started, rollout_id, **result, ready_at=ready_at, hold_seconds=holds,
               max_hold_seconds=max(holds.values()), physical_workers=len(workers))

    def _activate_joint(self, http, path, manifest, digest, timeout, rollout_id, record, *, use_sparks, admit):
        """Run parallel readiness checks. Only the coordinator can expose workers."""
        started = monotonic()
        deadline = started + timeout
        version = manifest.version
        context = manifest.context_length
        cancelled = Event()
        previous = self.publication_id if "mac" in self.admitted_backends else None
        expected = {self.mac_id}
        if use_sparks:
            expected.update(self.sparks.origins)
            # Establish ownership before submitting any background work. Even
            # a failed Studio upload can then fence every pending Spark start.
            self.sparks.begin_activation(manifest)

        def check():
            if cancelled.is_set():
                raise RuntimeError("Generation phase cancelled")
            return remaining(deadline)

        def prepare(name):
            drain = None
            if name == self.mac_id:
                def drain_old():
                    nonlocal drain
                    if previous is not None:
                        start = monotonic()
                        result = self._request_drain("mac", previous, check())
                        drain = (start, result, monotonic() - start, time())
                    check()

                epoch = self.mac_epoch
                if epoch is None:
                    state = http.get("/status", timeout=min(5., check())).raise_for_status().json()
                    epoch = state.get("activation_epoch")
                    if (not epoch or state.get("worker_id") != name or state.get("activating")
                            or state.get("reload_failed") or state.get("in_flight") or state.get("active_trajectories")):
                        raise RuntimeError("Joint admission requires an idle Studio worker with activation fencing")
                item = publish(http, path, version, context, activation_timeout=check(), expected_epoch=epoch,
                               manifest=manifest, before_activate=drain_old, deadline=deadline)
                worker = self._mac_worker(http, item, version, digest, context, deadline=deadline)[name]
            else:
                item = self.sparks.prepare_worker(name, path, manifest, deadline)
                worker = {"url": self.sparks.origins[name]}
            sample = self._probe(http, {name: worker}, version, check())[name]
            return item, worker, sample, drain, time()

        receipts, probes, ready_at = {}, {}, {}
        executor = ThreadPoolExecutor(max_workers=len(expected))
        try:
            jobs = {executor.submit(prepare, name): name for name in expected}
            for job in as_completed(jobs, timeout=check()):
                name = jobs[job]
                item, worker, probes[name], drained, ready_at[name] = job.result()
                receipts[name] = item
                if name == self.mac_id:
                    workers = {name: worker}
                    if drained:
                        start, result, duration, end = drained
                        self.admitted_backends.discard("mac")
                        record("mac_pool_drain", start, rollout_id, result=result, seconds=duration, unix_seconds=end)
            check()
            studio = receipts.pop(self.mac_id)
            studio["routing_slots"] = self.mac_slots if admit else 0
            self.pids = studio["child_pid"], studio["scheduler_pid"]
            self.mac_epoch = studio["activation_epoch"]
            if use_sparks:
                workers.update(self._spark_workers(receipts, version, digest))
                self.sparks.confirm_activation(version, receipts)
            if admit:
                self._publish_together(workers, {**receipts, self.mac_id: studio}, use_sparks, version, digest,
                                       deadline, ready_at, rollout_id, record)
            return receipts, studio, workers, probes
        except BaseException as exc:
            cancelled.set()
            record("admission_failed", started, rollout_id, version=version,
                   missing=sorted(expected - ready_at.keys()), error=type(exc).__name__)
            raise
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def activate(self, actor, http, path, version, context, timeout, rollout_id, record, *,
                 asynchronous=False, use_sparks=True, admit=True):
        if self.joint_admission and not (asynchronous and self.mac_origin and self.proxy_epoch):
            raise RuntimeError("Joint admission requires a verified asynchronous proxy")
        if self.joint_admission and "cuda" in self.admitted_backends:
            raise RuntimeError("Drain the previous Spark publication before refreshing weights")
        if asynchronous and not self.mac_origin:
            raise ValueError("Async lookahead requires a generator available during training")
        if not asynchronous and not (use_sparks and admit):
            raise ValueError("Synchronous publication requires the complete cohort")
        started = monotonic()
        manifest = checkpoint_manifest(path, version, context)
        digest = manifest_digest(manifest)
        current = {n: f.sha256 for n, f in manifest.files.items() if n.endswith(".safetensors")}
        changed = self.weight_files is not None and current != self.weight_files
        record("cohort_manifest", started, rollout_id, manifest_sha256=digest, weight_files=len(current),
               policy_weights_changed=changed, previous_policy_available=self.weight_files is not None)

        if use_sparks:
            started = monotonic()
            ranks = actor.phaseswap_evict()
            if len(ranks) != len(self.sparks.origins):
                raise RuntimeError("Every configured Spark learner must release optimizer memory before CUDA startup")
            record("spark_optimizer_evict", started, rollout_id, ranks=ranks)

        def prepare_sparks():
            receipts = self.sparks.activate(path, manifest)
            workers = self._spark_workers(receipts, version, digest)
            probes = self._probe(http, workers, version, timeout)
            if asynchronous and admit:
                self._admit(workers)
            return receipts, workers, probes

        def drain_mac():
            started = monotonic()
            result = self._drain_backend("mac")
            if result is not None:
                record("mac_pool_drain", started, rollout_id, result=result)

        started = monotonic()
        studio = {}
        if self.joint_admission:
            sparks, studio, workers, probes = self._activate_joint(
                http, path, manifest, digest, timeout, rollout_id, record, use_sparks=use_sparks, admit=admit,
            )
        elif self.mac_origin:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(prepare_sparks) if use_sparks else None
                staging = {"before_activate": drain_mac} if asynchronous else {}
                mac = publish(http, path, version, context, activation_timeout=timeout, manifest=manifest, **staging)
                workers = self._mac_worker(http, mac, version, digest, context)
                probes = self._probe(http, workers, version, timeout)
                if asynchronous and admit:
                    self._admit(workers)
                sparks, spark_workers, spark_probes = future.result() if future is not None else ({}, {}, {})
            workers.update(spark_workers)
            probes.update(spark_probes)
            studio = {**mac, "routing_slots": self.mac_slots if admit else 0}
        else:
            sparks, workers, probes = prepare_sparks()
        if not asynchronous:
            self.routing.put("/hybrid/cohort", json={"version": version, "manifest_sha256": digest,
                                                     "workers": workers}).raise_for_status()
        self.weight_files = current
        spark_receipts = {name: {**receipt, "routing_slots": self.spark_slots if admit else 0}
                          for name, receipt in sparks.items()}
        record("cohort_publish", started, rollout_id, manifest_sha256=digest, version=version,
               workers=spark_receipts, studio=studio, data_plane_probes=probes)
        return {"version": version, "manifest_sha256": digest, **studio, "workers": workers, "data_plane_probes": probes}

    def close(self, *, completed_actor=None, rollout_id=None, record=None, asynchronous=False):
        try:
            if not asynchronous and self.sparks.target is None:
                return
            released = None
            try:
                if asynchronous:
                    try:
                        self._drain_backend("mac")
                    finally:
                        self._drain_backend("cuda")
                else:
                    self._drain_cohort()
            finally:
                # Close any sidecars even when the router drain or a partial admission failed.
                if self.sparks.target is not None:
                    started = monotonic()
                    released = self._release_sparks()
            if completed_actor is not None and released is not None:
                record("spark_process_release", started, rollout_id, workers=released, terminal=True)
                self._restore_optimizer(completed_actor, rollout_id, record, terminal=True)
        finally:
            try:
                if getattr(self.sparks, "keep_alive", False) is True and self.sparks.parked is not None:
                    started = monotonic()
                    workers = self._release_sparks()
                    if record is not None:
                        record("spark_process_release", started, rollout_id, workers=workers, terminal=True)
            finally:
                self.routing.close()
